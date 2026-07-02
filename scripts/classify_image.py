"""识别单张图片 — 使用量化后的 ResNet18 模型。

ResNet18 在 ImageNet-1k 上预训练，输出 1000 个类别。
本脚本加载 PTQ 量化后的 ONNX 模型，对输入图片做前处理 + 推理 + softmax，
打印 top-5 类别名称和概率。

用法:
    # 在 Docker 内运行，识别默认校准图片
    python3 classify_image.py

    # 识别指定图片
    python3 classify_image.py /workspace/resnet18/ptq_demo/calibration_data/calib_00.jpg

    # 识别多张图片
    python3 classify_image.py img1.jpg img2.jpg img3.jpg

模型输入 (量化后 ONNX, 与 YAML 配置一致):
  - input_type_train : rgb       (训练时 RGB)
  - input_layout_train: NCHW     (训练时排布)
  - input_shape      : 1x3x224x224
  - norm_type        : data_mean_and_scale (mean/scale 已融合进模型)
  实际喂给量化 ONNX 的输入是中间类型 RGB_128 = (uint8 - 128), NCHW, int8
"""
import os
import sys
import glob
import numpy as np
import skimage
import skimage.io

from horizon_tc_ui import HB_ONNXRuntime


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_QUANT = "/workspace/resnet18/ptq_demo/model_output/resnet18_224x224_rgb_quantized_model.onnx"
LABELS_FILE = os.path.join(HERE, "imagenet_classes.txt")
DEFAULT_IMG_DIR = "/workspace/resnet18/ptq_demo/calibration_data"


def load_labels():
    """加载 ImageNet 1000 类名称，返回 list[str], 下标即类别 id。"""
    with open(LABELS_FILE, "r") as f:
        labels = [line.strip() for line in f if line.strip()]
    assert len(labels) == 1000, f"expected 1000 labels, got {len(labels)}"
    return labels


def preprocess(img_path):
    """图片前处理，对齐 torchvision ResNet 验证流程 (不含 mean/scale，已融合)。

    skimage 读取 (RGB, 0-1) -> ShortSideResize(256) -> CenterCrop(224)
    -> HWC2CHW -> Scale(255) -> (uint8-128) -> int8  -> NCHW
    """
    img = skimage.img_as_float(skimage.io.imread(img_path)).astype(np.float32)
    if img.ndim == 2:  # 灰度图转三通道
        img = np.stack([img, img, img], axis=-1)
    if img.shape[2] == 4:  # RGBA 转 RGB
        img = img[:, :, :3]

    # ShortSideResize: 短边等比缩放到 256
    h, w = img.shape[:2]
    if h < w:
        new_h, new_w = 256, max(1, int(round(w * 256.0 / h)))
    else:
        new_w, new_h = 256, max(1, int(round(h * 256.0 / w)))
    img = skimage.transform.resize(img, (new_h, new_w), preserve_range=True).astype(np.float32)

    # CenterCrop 224x224
    top = (new_h - 224) // 2
    left = (new_w - 224) // 2
    img = img[top:top + 224, left:left + 224, :]

    # HWC -> CHW, 0-1 -> 0-255
    img = np.transpose(img, (2, 0, 1)) * 255.0
    # RGB_128 中间类型: uint8 - 128 -> int8
    img = (img.astype(np.uint8).astype(np.int32) - 128).astype(np.int8)
    # 加 batch 维 -> NCHW
    return img[np.newaxis, ...]


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def classify(model_file, img_path, labels):
    """对单张图片做推理，返回 top-5 (label_id, name, prob)。"""
    sess = HB_ONNXRuntime(model_file=model_file)
    sess.set_dim_param(0, 0, '?')

    x = preprocess(img_path)
    out = sess.run(sess.output_names, {sess.input_names[0]: x})[0][0]  # (1000,)
    probs = softmax(out)

    top5 = np.argsort(probs)[::-1][:5]
    return [(int(i), labels[i], float(probs[i])) for i in top5]


def main():
    labels = load_labels()

    # 解析输入图片
    if len(sys.argv) > 1:
        imgs = sys.argv[1:]
    else:
        imgs = sorted(glob.glob(os.path.join(DEFAULT_IMG_DIR, "*.jpg")))[:5]
    print(f"ImageNet-1k 共 {len(labels)} 个类别")
    print(f"将识别 {len(imgs)} 张图片，模型: {os.path.basename(MODEL_QUANT)}\n")

    for img_path in imgs:
        print("=" * 64)
        print(f"图片: {img_path}")
        try:
            top5 = classify(MODEL_QUANT, img_path, labels)
        except Exception as e:
            print(f"  识别失败: {e}\n")
            continue
        print(f"  Top-5 识别结果:")
        for rank, (cid, name, prob) in enumerate(top5, 1):
            bar = "█" * int(prob * 40)
            print(f"    #{rank}  [{cid:4d}] {name:25s} {prob*100:6.2f}%  {bar}")
        print()


if __name__ == "__main__":
    main()
