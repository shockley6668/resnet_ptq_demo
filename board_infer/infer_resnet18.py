"""ResNet18 featuremap .bin 板端推理 — hbm_runtime (RDK X5)

输入格式 (input_type_rt=featuremap, input_layout_rt=NCHW, norm_type=no_preprocess):
  dtype  : float32
  layout : NCHW  (1, 3, 224, 224)
  值范围 : ImageNet 归一化后的值 (~-2.1 ~ 2.6)
  公式   : (pixel/255 - mean) / std，mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]

用法:
  python3 infer_resnet18.py resnet18_224x224_featuremap.bin coffee.jpg
"""
import sys
import time
import numpy as np
import cv2

try:
    from hbm_runtime import HB_HBMRuntime
except ImportError:
    sys.exit("hbm_runtime not found. Run on RDK X5 board.")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess(img_path: str) -> np.ndarray:
    """ShortSide256 -> CenterCrop224 -> RGB -> normalize -> float32 NCHW (1,3,224,224)"""
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h, w = img.shape[:2]
    if h <= w:
        nh, nw = 256, max(1, int(round(w * 256.0 / h)))
    else:
        nw, nh = 256, max(1, int(round(h * 256.0 / w)))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    top  = (nh - 224) // 2
    left = (nw - 224) // 2
    img = img[top:top+224, left:left+224]

    chw = img.transpose(2, 0, 1).astype(np.float32) / 255.0   # (3,224,224) 0~1
    chw = (chw - MEAN) / STD                                   # normalized
    return np.ascontiguousarray(chw[np.newaxis, ...])          # (1,3,224,224)


def load_classes(path: str):
    try:
        with open(path) as f:
            return [l.strip() for l in f]
    except FileNotFoundError:
        return None


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def main():
    if len(sys.argv) < 3:
        sys.exit(f"Usage: {sys.argv[0]} <model.bin> <image.jpg>")

    bin_path = sys.argv[1]
    img_path = sys.argv[2]
    cls_path = "imagenet_classes.txt"

    model = HB_HBMRuntime(bin_path)
    model_name  = model.model_names[0]
    input_name  = model.input_names[model_name][0]
    output_name = model.output_names[model_name][0]
    print(f"model  : {model_name}")
    print(f"input  : {input_name}  shape={model.input_shapes[model_name][input_name]}"
          f"  dtype={model.input_dtypes[model_name][input_name]}")

    feed = preprocess(img_path)
    print(f"feed   : shape={feed.shape}  dtype={feed.dtype}"
          f"  min={feed.min():.3f}  max={feed.max():.3f}")

    t0 = time.perf_counter()
    # outputs: {model_name: {output_name: ndarray}}
    outputs = model.run({input_name: feed})
    ms = (time.perf_counter() - t0) * 1000

    logits = outputs[model_name][output_name].reshape(-1)
    probs  = softmax(logits)
    top5   = probs.argsort()[::-1][:5]

    classes = load_classes(cls_path)

    print(f"\nlatency: {ms:.2f} ms")
    print("Top-5:")
    bar_max = 40
    for rank, idx in enumerate(top5, 1):
        p    = probs[idx] * 100
        name = classes[idx] if classes else str(idx)
        bar  = "█" * int(p / 100 * bar_max)
        print(f"  #{rank}  [{idx:4d}] {name:<30s} {p:5.2f}%  {bar}")


if __name__ == "__main__":
    main()
