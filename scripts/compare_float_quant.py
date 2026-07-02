"""Compute cosine similarity between float and quantized ResNet18 outputs.

Runs the original_float_model.onnx and quantized_model.onnx on a few sample
images and reports per-image cosine similarity, confirming the PTQ quality
seen in the makertbin log (output cosine ~0.998).
"""
import os
import glob
import numpy as np
import skimage
import skimage.io

from horizon_tc_ui import HB_ONNXRuntime


MODEL_QUANT = "/workspace/resnet18/ptq_demo/model_output/resnet18_224x224_rgb_quantized_model.onnx"
MODEL_FLOAT = "/workspace/resnet18/ptq_demo/model_output/resnet18_224x224_rgb_original_float_model.onnx"
IMG_DIR = "/workspace/resnet18/ptq_demo/calibration_data"


def preprocess(img_path):
    """Return int8 input for quantized model (RGB_128, NCHW)."""
    img = skimage.img_as_float(skimage.io.imread(img_path)).astype(np.float32)
    h, w = img.shape[:2]
    if h < w:
        new_h, new_w = 256, int(round(w * 256.0 / h))
    else:
        new_w, new_h = 256, int(round(h * 256.0 / w))
    img = skimage.transform.resize(img, (new_h, new_w), preserve_range=True).astype(np.float32)
    top, left = (new_h - 224) // 2, (new_w - 224) // 2
    img = img[top:top + 224, left:left + 224, :]
    img = np.transpose(img, (2, 0, 1)) * 255.0
    # RGB_128: uint8 - 128 -> int8 range
    img_i8 = (img.astype(np.uint8).astype(np.int32) - 128).astype(np.int8)[np.newaxis, ...]
    # float version keeps the same numeric values but as float32
    img_f32 = (img.astype(np.uint8).astype(np.float32) - 128.0)[np.newaxis, ...]
    return img_i8, img_f32


def cosine(a, b):
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))[:10]
    print(f"Comparing float vs quant on {len(imgs)} images\n")

    sess_f = HB_ONNXRuntime(model_file=MODEL_FLOAT)
    sess_f.set_dim_param(0, 0, '?')
    sess_q = HB_ONNXRuntime(model_file=MODEL_QUANT)
    sess_q.set_dim_param(0, 0, '?')

    in_f_name, out_f_names = sess_f.input_names[0], sess_f.output_names
    in_q_name, out_q_names = sess_q.input_names[0], sess_q.output_names

    sims = []
    for i, p in enumerate(imgs):
        x_i8, x_f32 = preprocess(p)
        of = sess_f.run(out_f_names, {in_f_name: x_f32})[0][0]
        oq = sess_q.run(out_q_names, {in_q_name: x_i8})[0][0]
        s = cosine(of, oq)
        sims.append(s)
        print(f"[{i+1:2d}] {os.path.basename(p):20s} cosine={s:.6f}")

    print(f"\nMean cosine similarity: {np.mean(sims):.6f}")
    print(f"Min  cosine similarity: {np.min(sims):.6f}")
    print(f"Max  cosine similarity: {np.max(sims):.6f}")


if __name__ == "__main__":
    main()
