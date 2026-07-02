"""直接用 PyTorch + torchvision 跑 ResNet18 识别图片 (不含量化, conda 环境)。

ResNet18 在 ImageNet-1k 上预训练, 输出 1000 个类别。
首次运行自动下载预训练权重 (~45MB) 到 ~/.cache/torch/hub。

用法:
    # 识别默认 test_images 目录所有图
    python3 run_resnet.py

    # 识别指定图片
    python3 run_resnet.py img1.jpg img2.jpg

    # 筛选模式: 只显示 top-1 置信度 > 阈值的图 (用于从一批图里挑好样本)
    python3 run_resnet.py --filter 0.7
"""
import os
import sys
import glob
import torch
import torchvision
from torchvision import transforms
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS_FILE = os.path.join(HERE, "imagenet_classes.txt")
DEFAULT_IMG_DIR = os.path.join(os.path.dirname(HERE), "test_images")


def load_labels():
    with open(LABELS_FILE) as f:
        labels = [l.strip() for l in f if l.strip()]
    assert len(labels) == 1000
    return labels


def get_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def main():
    labels = load_labels()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    ).to(device).eval()
    tfm = get_transform()
    print(f"ResNet18 (ImageNet-1k, 1000 类) on {device}\n")

    # --filter 模式: 筛选高置信度图片
    filter_mode = "--filter" in sys.argv
    threshold = 0.7
    if filter_mode:
        idx = sys.argv.index("--filter")
        if idx + 1 < len(sys.argv):
            try:
                threshold = float(sys.argv[idx + 1])
            except ValueError:
                pass
        sys.argv = [a for a in sys.argv if not a.startswith("--")]
        print(f"筛选模式: 仅显示 top-1 置信度 > {threshold} 的图片\n")

    # 收集图片
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        imgs = args
    else:
        imgs = sorted(glob.glob(os.path.join(DEFAULT_IMG_DIR, "*.jpg")))
    print(f"共 {len(imgs)} 张图片\n")

    high_conf = []
    for img_path in imgs:
        try:
            img = Image.open(img_path).convert("RGB")
            x = tfm(img).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x)[0], 0)
            top5 = torch.topk(probs, 5)
            cid, name, prob = int(top5.indices[0]), labels[top5.indices[0]], float(top5.values[0])
        except Exception as e:
            print(f"[skip] {img_path}: {e}")
            continue

        if filter_mode and prob < threshold:
            continue

        print(f"{'='*60}")
        print(f"{os.path.basename(img_path)}")
        print(f"  Top-5:")
        for r, (i, p) in enumerate(zip(top5.indices, top5.values), 1):
            bar = "█" * int(float(p) * 40)
            print(f"    #{r} [{int(i):4d}] {labels[int(i)]:25s} {float(p)*100:6.2f}% {bar}")
        print()
        if prob >= threshold:
            high_conf.append((img_path, name, prob))

    if filter_mode:
        print(f"\n高置信度 (>{threshold}) 图片共 {len(high_conf)} 张:")
        for p, n, pr in high_conf:
            print(f"  {pr*100:6.2f}%  {n:20s}  {p}")


if __name__ == "__main__":
    main()
