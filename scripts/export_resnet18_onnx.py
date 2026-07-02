"""Export torchvision ResNet18 to ONNX (opset 11) for Horizon PTQ.

ResNet18 input convention (torchvision pretrained):
  - input layout: NCHW
  - input type:   RGB
  - input shape:  1x3x224x224
  - normalization (applied outside the model here, fused by toolchain):
      data = (data/255 - [0.485,0.456,0.406]) / [0.229,0.224,0.225]
    => mean_value  = [0.485*255, 0.456*255, 0.406*255]
                   = [123.675, 116.28, 103.53]
    => scale_value = [1/(0.229*255), 1/(0.224*255), 1/(0.225*255)]
                   = [0.017125, 0.017507, 0.017429]
"""
import torch
import torchvision

OPSET = 11
OUT_ONNX = "/workspace/resnet18/ptq_demo/model/resnet18_opset11.onnx"

def main():
    # pretrained ResNet18, float32, eval mode
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        OUT_ONNX,
        input_names=["input"],
        output_names=["output"],
        opset_version=OPSET,
        do_constant_folding=True,
    )
    print(f"Exported ResNet18 to ONNX (opset {OPSET}): {OUT_ONNX}")

    # quick sanity check
    import onnx
    m = onnx.load(OUT_ONNX)
    print(f"ir_version={m.ir_version} opset={[o.version for o in m.opset_import]}")
    for inp in m.graph.input:
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
        print(f"input  {inp.name}: {dims} dtype={inp.type.tensor_type.elem_type}")
    for out in m.graph.output:
        dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
        print(f"output {out.name}: {dims} dtype={out.type.tensor_type.elem_type}")

if __name__ == "__main__":
    main()
