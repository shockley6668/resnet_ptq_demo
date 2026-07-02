"""Single-image inference check for the quantized ResNet18 model.

Verifies that the PTQ-quantized model produces sensible ImageNet predictions
on a sample image, using the official `horizon_tc_ui.HB_ONNXRuntime` API.

Input pipeline mirrors the YAML config:
  input_type_rt    : rgb
  input_layout_rt  : NHWC
  input_type_train : rgb
  input_layout_train: NCHW
  norm_type        : data_mean_and_scale (fused into the model)

So the quantized ONNX model's actual input is the intermediate type:
  RGB_128, NCHW (since input_layout_train=NCHW), int8.
  i.e. (data_uint8 - 128) in NCHW layout.
"""
import os
import sys
import glob
import numpy as np
import skimage
import skimage.io

from horizon_tc_ui import HB_ONNXRuntime


# ImageNet 1k label names (subset, by index) for readability of the top-5.
# Full list is large; we only need to print the predicted indices + probs here.
# The official class index file can be loaded if available.

MODEL_QUANT = "/workspace/resnet18/ptq_demo/model_output/resnet18_224x224_rgb_quantized_model.onnx"
MODEL_FLOAT = "/workspace/resnet18/ptq_demo/model_output/resnet18_224x224_rgb_original_float_model.onnx"
IMG_DIR = "/workspace/resnet18/ptq_demo/calibration_data"  # the raw jpgs


def preprocess_for_quant_model(img_path):
    """Preprocess one image to match the quantized model input (RGB_128, NCHW).

    torchvision ResNet val preprocess (minus normalization, which is fused):
      resize short side -> 256, center crop 224, RGB, 0-255
    Then convert to the intermediate type RGB_128 = data - 128, NCHW.
    """
    img = skimage.img_as_float(skimage.io.imread(img_path)).astype(np.float32)
    # img: HWC, RGB, 0-1

    # ShortSideResize to 256
    h, w = img.shape[:2]
    if h < w:
        new_h = 256
        new_w = int(round(w * 256.0 / h))
    else:
        new_w = 256
        new_h = int(round(h * 256.0 / w))
    # use simple resize via skimage
    img = skimage.transform.resize(img, (new_h, new_w), preserve_range=True).astype(np.float32)

    # CenterCrop 224
    top = (new_h - 224) // 2
    left = (new_w - 224) // 2
    img = img[top:top + 224, left:left + 224, :]

    # HWC -> CHW
    img = np.transpose(img, (2, 0, 1))  # CHW, RGB, 0-1
    # scale to 0-255
    img = img * 255.0
    # to uint8 then minus 128 -> RGB_128 (int8 range), cast to int8
    img = img.astype(np.uint8).astype(np.int32) - 128
    img = img.astype(np.int8)  # quantized model expects INT8

    # add batch dim -> NCHW
    img = img[np.newaxis, ...]  # 1x3x224x224
    return img


def preprocess_for_float_model(img_path):
    """Preprocess for the original_float_model.onnx (RGB, NCHW, float32 0-255).

    The original float model has the preprocess node (mean/scale) inserted,
    so its input is RGB_128 as well (same intermediate type).
    """
    return preprocess_for_quant_model(img_path)


def run_inference(model_file, input_data, tag):
    sess = HB_ONNXRuntime(model_file=model_file)
    sess.set_dim_param(0, 0, '?')
    input_names = sess.input_names
    output_names = sess.output_names
    print(f"[{tag}] input_names={input_names} output_names={output_names}")
    output = sess.run(output_names, {input_names[0]: input_data})
    out = output[0]  # (1, 1000)
    # softmax for prob
    out = out[0]
    e = np.exp(out - out.max())
    probs = e / e.sum()
    top5 = np.argsort(probs)[::-1][:5]
    print(f"[{tag}] top-5 (idx: prob):")
    for idx in top5:
        print(f"    {idx:4d}: {probs[idx]:.4f}")
    return probs


def main():
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
    if not imgs:
        raise SystemExit(f"No images in {IMG_DIR}")
    # pick a few images
    samples = [imgs[0], imgs[10], imgs[25]]
    print(f"Will run inference on: {samples}\n")

    for img_path in samples:
        print("=" * 70)
        print(f"Image: {os.path.basename(img_path)}")
        in_q = preprocess_for_quant_model(img_path)
        run_inference(MODEL_QUANT, in_q, "quantized")
        in_f = preprocess_for_float_model(img_path)
        run_inference(MODEL_FLOAT, in_f, "float_origin")
        print()


if __name__ == "__main__":
    main()
