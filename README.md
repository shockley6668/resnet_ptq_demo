# ResNet18 PTQ Quantization Tutorial

This directory demonstrates how to use the Horizon OpenExplorer (OE) toolchain to perform
**Post-Training Quantization (PTQ)** on a torchvision ResNet18 model, converting a
floating-point ONNX model into a `.bin` model that runs on the X5 development board.

- Toolchain image: `registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`
- Target platform: X5 (`march=bayes-e`)
- Tool versions: `hb_mapper 1.24.3`, `hbdk 3.49.15`, `horizon_nn 1.1.0`

## Directory Structure

```
ptq_demo/
├── README.md                          # This document
├── model/
│   └── resnet18_opset11.onnx          # Step 1: exported float ONNX model
├── calibration_data/                  # Step 2: raw calibration images (~33 jpgs)
├── calibration_data_featuremap/       # Step 3: preprocessed calibration data (binary)
│   └── calib_000.fm.bin ...           #   each (3,224,224) float32, NCHW, normalized
├── config/
│   └── resnet18_config.yaml           # Step 4: quantization & compilation YAML config
├── model_output/                      # Step 5: conversion artifacts
│   ├── resnet18_224x224_featuremap.bin              # ★ deployable model for the board
│   ├── resnet18_224x224_featuremap_original_float_model.onnx
│   ├── resnet18_224x224_featuremap_optimized_float_model.onnx
│   ├── resnet18_224x224_featuremap_calibrated_model.onnx
│   ├── resnet18_224x224_featuremap_quantized_model.onnx  # for accuracy verification
│   ├── torch_jit_subgraph_0.html                    # static performance report
│   └── hb_perf_result/                                # hb_perf performance report
├── test_images/                       # sample images for inference checks
├── board_infer/                       # on-board inference examples (C++ / Python)
└── scripts/
    ├── export_resnet18_onnx.py        # export ONNX
    ├── download_calib_images.py       # download calibration images
    ├── prepare_calibration_data_featuremap.py  # calibration data preprocessing
    └── inference_check.py             # single-image inference verification
```

## PTQ Five-Step Workflow

### Step 0: Prepare the Docker Environment

```bash
# Image is pre-downloaded; start a container and mount the working directory
docker run --rm -v $(pwd):/workspace/resnet18/ptq_demo \
  -w /workspace/resnet18/ptq_demo \
  registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 bash
```

### Step 1: Export the Float ONNX Model

```bash
python3 scripts/export_resnet18_onnx.py
```

- Uses torchvision pretrained ResNet18 (ImageNet)
- Exports opset=11, ir_version=6 (toolchain requires opset=10/11, ir_version<=7)
- Input: `input` 1x3x224x224 float32; output: `output` 1x1000

### Step 2: Download Calibration Images

```bash
python3 scripts/download_calib_images.py
# Downloads ~33 JPEG images into calibration_data/
```

Calibration data should contain 20–100 images from the training/validation set.
Avoid abnormal samples such as solid-color images.

### Step 3: Preprocess Calibration Data

```bash
# Run inside Docker (depends on horizon_tc_ui transformers)
python3 scripts/prepare_calibration_data_featuremap.py
```

Preprocessing pipeline (matches torchvision ResNet18 validation, **with** mean/std normalization):

```
skimage read (RGB, 0-1) -> ShortSideResize(256) -> CenterCrop(224)
-> HWC2CHW -> Scale(255) -> (x - mean) / std -> tofile float32
```

Output: `calibration_data_featuremap/*.fm.bin`, each shape=(3,224,224), normalized range ~[-2.1, 2.6].

### Step 4: Model Check (Optional but Recommended)

```bash
hb_mapper checker --model-type onnx \
  --model model/resnet18_opset11.onnx \
  --march bayes-e
```

Result: all operators run on the BPU (only the final Reshape on CPU, which has no impact).

### Step 5: Quantization & Compilation (Core Step)

```bash
hb_mapper makertbin --config config/resnet18_config.yaml --model-type onnx
```

Key YAML configuration:

| Group | Parameter | Value | Description |
|-------|-----------|-------|-------------|
| model_parameters | onnx_model | resnet18_opset11.onnx | Float model |
| | march | bayes-e | X5 platform |
| input_parameters | input_type_train | featuremap | Training-time input type |
| | input_layout_train | NCHW | Training-time layout |
| | input_shape | 1x3x224x224 | Input size |
| | norm_type | no_preprocess | Normalization done externally |
| | input_type_rt | featuremap | On-board input type |
| | input_layout_rt | NCHW | On-board layout |
| calibration_parameters | cal_data_dir | calibration_data_featuremap | Calibration data directory |
| | cal_data_type | float32 | Calibration data storage type |
| | preprocess_on | False | Preprocessed manually |
| | calibration_type | default | Auto-search calibration strategy |
| | per_channel | True | Per-channel calibration |
| compiler_parameters | compile_mode | latency | Latency-first |
| | optimize_level | O2 | Optimization level |

## Conversion Results

```
✓ Conversion succeeded: Convert to runtime bin file successfully!

Output node cosine similarity: 0.998058  (closer to 1 is better; >0.99 is excellent)
BPU latency: 2305.7 us (~2.3 ms)
FPS: 433.71
DDR bandwidth: 11.09 MB/frame
```

All Conv/Gemm/MaxPool/GlobalAvgPool nodes execute on BPU id(0) in a single subgraph for optimal performance.

## Performance Verification

```bash
# Static performance (host machine)
hb_perf model_output/resnet18_224x224_featuremap.bin
# Report: model_output/hb_perf_result/resnet18_224x224_featuremap/resnet18_224x224_featuremap.html

# Dynamic performance (development board; copy .bin to the board first)
scp model_output/resnet18_224x224_featuremap.bin root@<board_ip>:/userdata
ssh root@<board_ip>
hrt_model_exec perf --model_file resnet18_224x224_featuremap.bin --thread_num 1 --frame_count 1000
```

## Accuracy Verification (Single-Image Inference)

```bash
python3 scripts/inference_check.py
```

Runs a single image through the quantized model `resnet18_224x224_featuremap_quantized_model.onnx`
and prints top-5 class probabilities. Quantized and float model predictions should match.

## Artifact Reference

| File | Purpose |
|------|---------|
| `*.bin` | ★ Final deployable model for the board |
| `*_quantized_model.onnx` | Quantized int8 model for host-side accuracy checks |
| `*_calibrated_model.onnx` | Intermediate calibrated model (contains quantization params) |
| `*_optimized_float_model.onnx` | Optimized float model (BN fusion, etc.) |
| `*_original_float_model.onnx` | Original float model with preprocessing nodes inserted |
| `*.html` / `*.json` | Static performance evaluation reports |

## Key Concepts

1. **Model format**: The toolchain accepts Caffe or ONNX (opset 10/11, ir_version<=7).
2. **input_type_train vs input_type_rt**: Training-time data type vs on-board actual type;
   the toolchain inserts preprocessing nodes automatically when needed.
3. **featuremap mode**: Normalization is performed in application code; calibration data
   must already be normalized and saved as float32 NCHW binaries via `numpy.tofile`.
4. **Calibration data**: Must match `input_type_train` / `input_layout_train` / `input_shape`.
5. **Cosine similarity**: The Cosine Similarity in conversion logs reflects quantization
   stability; output node >0.99 is excellent.
6. **march**: X5=bayes-e, J5=bayes, X3/J3=bernoulli2.
