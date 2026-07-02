"""Prepare featuremap calibration data for ResNet18 PTQ.

Pipeline (matches torchvision val preprocess):
  jpg -> ShortSideResize(256) -> CenterCrop(224) -> /255 -> (x-mean)/std
  -> float32 NCHW (3,224,224) -> .fm.bin
"""
import os
import glob
import numpy as np
import skimage
import skimage.io

from horizon_tc_ui.data.transformer import (
    CenterCropTransformer,
    HWC2CHWTransformer,
    ScaleTransformer,
    ShortSideResizeTransformer,
)

SRC_DIR = "/workspace/resnet18/ptq_demo/calibration_data"
DST_DIR = "/workspace/resnet18/ptq_demo/calibration_data_featuremap"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def main():
    os.makedirs(DST_DIR, exist_ok=True)
    src_images = sorted(
        glob.glob(os.path.join(SRC_DIR, "*.jpg"))
        + glob.glob(os.path.join(SRC_DIR, "*.jpeg"))
        + glob.glob(os.path.join(SRC_DIR, "*.JPEG"))
    )
    if not src_images:
        raise SystemExit(f"No jpg images found in {SRC_DIR}")

    transformers = [
        ShortSideResizeTransformer(short_size=256),
        CenterCropTransformer(crop_size=224),
        HWC2CHWTransformer(),
        ScaleTransformer(scale_value=255),   # 0~1 -> 0~255
    ]

    print(f"Found {len(src_images)} source images")
    for i, src in enumerate(src_images):
        image = [skimage.img_as_float(skimage.io.imread(src)).astype(np.float32)]
        for t in transformers:
            image = t(image)
        arr = image[0].astype(np.float32)          # (3,224,224) 0~255
        arr = (arr / 255.0 - MEAN) / STD           # normalized
        dst = os.path.join(DST_DIR, f"calib_{i:03d}.fm.bin")
        arr.tofile(dst)
        print(f"[{i+1:3d}/{len(src_images)}] {os.path.basename(src)} -> {os.path.basename(dst)}"
              f"  min={arr.min():.3f} max={arr.max():.3f}")

    print(f"\nDone. {DST_DIR}")
    sample = np.fromfile(os.path.join(DST_DIR, "calib_000.fm.bin"), dtype=np.float32)
    print(f"Verify size={sample.size} (expected {3*224*224}={3*224*224})")


if __name__ == "__main__":
    main()
