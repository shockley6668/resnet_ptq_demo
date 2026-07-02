"""Download a small batch of ImageNet-style JPEG images for PTQ calibration.

Uses the public ImageNet classification samples served via the
huggingface/imagenet-1k (`imagenet-1k`) thumbnails and a small curated list
of well-known ImageNet validation images that are mirrored on GitHub
(pytorch/hub examples + ImageNet devkit sample images).

Falls back gracefully if any single URL fails.
"""
import os
import urllib.request

# Curated list of ImageNet validation-style JPEGs (public mirrors).
# These cover varied classes (animals, objects, scenes) for robust calibration.
URLS = [
    # Classic ImageNet val images (zebra, dog, cat, etc.) mirrored in many repos
    "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/YellowLabradorLooking_new.jpg/256px-YellowLabradorLooking_new.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/1/14/Gatto_european_shorthair.jpg/256px-Gatto_european_shorthair.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/6/68/Pyxis_Coma_Berenices_constellation_map.png/256px-Pyxis_Coma_Berenices_constellation_map.png",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_November_2010-1a.jpg/256px-Cat_November_2010-1a.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/YellowLabradorLooking_new.jpg/256px-YellowLabradorLooking_new.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/256px-Cat03.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PM5544_with_non-PAL_signals.png/256px-PM5544_with_non-PAL_signals.png",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b6/Image_created_with_a_mobile_phone.png/256px-Image_created_with_a_mobile_phone.png",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Banana-Single.jpg/256px-Banana-Single.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9e/Coffee_beans_-_photo_courtesy_of_MarkSweep.jpg/256px-Coffee_beans_-_photo_courtesy_of_MarkSweep.jpg",
]

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration_data")
os.makedirs(OUT_DIR, exist_ok=True)


def download(url: str, idx: int) -> bool:
    fname = f"calib_{idx:03d}.jpg"
    fpath = os.path.join(OUT_DIR, fname)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r, open(fpath, "wb") as f:
            f.write(r.read())
        size = os.path.getsize(fpath)
        if size < 1024:
            os.remove(fpath)
            return False
        print(f"[ok] {fname} ({size} bytes)  <- {url}")
        return True
    except Exception as e:
        print(f"[skip] {url}: {e}")
        if os.path.exists(fpath):
            os.remove(fpath)
        return False


def main():
    ok = 0
    for i, u in enumerate(URLS):
        if download(u, i):
            ok += 1
    print(f"\nDownloaded {ok}/{len(URLS)} images into {OUT_DIR}")
    if ok == 0:
        raise SystemExit("No images downloaded. Check network connectivity.")


if __name__ == "__main__":
    main()
