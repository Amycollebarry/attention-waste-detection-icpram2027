#!/usr/bin/env python3
"""Converts ZeroWaste-f (COCO annotations) into YOLO box labels for Ultralytics.

Minimal usage:
    python data/prepare_zerowaste.py --src /path/to/zerowaste-f-final --dst /path/to/zw_yolo

What the script does:
  1. Finds, for train / val / test, a COCO labels.json file and the image folder.
  2. Prints the categories found and maps them to 4 classes in a FIXED order
     (cardboard, soft_plastic, rigid_plastic, metal). If a name does not match, it stops
     and prints what it found (extend CLASS_ALIASES below).
  3. Writes the images (symbolic links or copies), the YOLO labels and data.yaml.
  4. Prints the number of images and of instances per class and per split.
  5. Option --viz N: draws the boxes on N random training images (visual check).
"""
import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

CLASS_ORDER = ["cardboard", "soft_plastic", "rigid_plastic", "metal"]

# Possible names in the annotation file -> canonical name (extend if needed)
CLASS_ALIASES = {
    "cardboard": "cardboard",
    "soft_plastic": "soft_plastic",
    "softplastic": "soft_plastic",
    "rigid_plastic": "rigid_plastic",
    "rigidplastic": "rigid_plastic",
    "metal": "metal",
}
IGNORED = {"background", "__background__", "bg"}
SPLITS = ["train", "val", "test"]


def norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def find_split(src: Path, split: str):
    """Returns (labels_json, images_dir) for a split, or (None, None)."""
    candidates = [src / split, src / "splits_final_deduped" / split, src / "splits_final" / split]
    for base in candidates:
        lj = base / "labels.json"
        if lj.exists():
            img_dir = base / "data" if (base / "data").is_dir() else base
            return lj, img_dir
    # broad search as a last resort
    for lj in src.rglob("labels.json"):
        if lj.parent.name == split:
            img_dir = lj.parent / "data" if (lj.parent / "data").is_dir() else lj.parent
            return lj, img_dir
    return None, None


def build_class_map(categories):
    """COCO id -> class index (0..3). Stops with a clear message if a name is unknown."""
    found, mapping = [], {}
    for c in categories:
        found.append((c["id"], c["name"]))
        n = norm(c["name"])
        if n in IGNORED:
            continue
        if n not in CLASS_ALIASES:
            sys.exit(f"[ERROR] Unknown category: {c['name']!r}. Found: {found}\n"
                     f"-> add it to CLASS_ALIASES or IGNORED.")
        mapping[c["id"]] = CLASS_ORDER.index(CLASS_ALIASES[n])
    missing = set(range(len(CLASS_ORDER))) - set(mapping.values())
    if missing:
        sys.exit(f"[ERROR] Classes missing from the file: {[CLASS_ORDER[i] for i in missing]}. "
                 f"Found: {found}")
    return mapping, found


def bbox_from_ann(ann):
    """COCO [x, y, w, h]; otherwise the bounding box of the polygon."""
    b = ann.get("bbox")
    if b and len(b) == 4 and b[2] > 0 and b[3] > 0:
        return b
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg:
        xs, ys = [], []
        for poly in seg:
            xs += poly[0::2]
            ys += poly[1::2]
        if xs and ys:
            return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    return None


def convert_split(src, dst, split, copy):
    lj, img_dir = find_split(src, split)
    if lj is None:
        print(f"[WARNING] split '{split}' not found, skipped.")
        return None
    coco = json.load(open(lj))
    cmap, found = build_class_map(coco["categories"])
    print(f"[{split}] labels: {lj}")
    print(f"[{split}] categories in the file: {found}")

    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    out_img = dst / "images" / split
    out_lbl = dst / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    counts, n_imgs, n_missing, n_bad = Counter(), 0, 0, 0
    for im in coco["images"]:
        fname = Path(im["file_name"]).name
        src_img = img_dir / fname
        if not src_img.exists():
            n_missing += 1
            continue
        W, H = im["width"], im["height"]
        lines = []
        for a in anns_by_img.get(im["id"], []):
            if a["category_id"] not in cmap:
                continue
            b = bbox_from_ann(a)
            if b is None:
                n_bad += 1
                continue
            x, y, w, h = b
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(W), x + w), min(float(H), y + h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                n_bad += 1
                continue
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            c = cmap[a["category_id"]]
            lines.append(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            counts[c] += 1
        dst_img = out_img / fname
        if not dst_img.exists():
            if copy:
                shutil.copy2(src_img, dst_img)
            else:
                os.symlink(src_img.resolve(), dst_img)
        (out_lbl / (Path(fname).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_imgs += 1

    print(f"[{split}] images: {n_imgs} | missing images: {n_missing} | invalid boxes skipped: {n_bad}")
    print(f"[{split}] instances per class: " + ", ".join(f"{CLASS_ORDER[i]}={counts[i]}" for i in range(len(CLASS_ORDER))))
    return {"images": n_imgs, "counts": {CLASS_ORDER[i]: counts[i] for i in range(len(CLASS_ORDER))}}


def write_yaml(dst, splits_done):
    lines = [f"path: {dst.resolve()}", "train: images/train", "val: images/val"]
    if "test" in splits_done:
        lines.append("test: images/test")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(CLASS_ORDER)]
    (dst / "data.yaml").write_text("\n".join(lines) + "\n")


def viz(dst, split, n, seed=0):
    from PIL import Image, ImageDraw
    random.seed(seed)
    imgs = sorted((dst / "images" / split).glob("*"))
    out = dst / "viz_check"
    out.mkdir(exist_ok=True)
    colors = ["red", "lime", "cyan", "yellow"]
    for p in random.sample(imgs, min(n, len(imgs))):
        im = Image.open(p).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        lbl = dst / "labels" / split / (p.stem + ".txt")
        for line in lbl.read_text().splitlines():
            c, cx, cy, bw, bh = line.split()
            c, cx, cy, bw, bh = int(c), float(cx) * W, float(cy) * H, float(bw) * W, float(bh) * H
            d.rectangle([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], outline=colors[c], width=4)
            d.text((cx - bw / 2 + 4, cy - bh / 2 + 4), CLASS_ORDER[c], fill=colors[c])
        im.save(out / f"{split}_{p.stem}.jpg", quality=85)
    print(f"[viz] {min(n, len(imgs))} check images in {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="unzipped zerowaste-f folder")
    ap.add_argument("--dst", required=True, type=Path, help="YOLO output folder")
    ap.add_argument("--copy", action="store_true", help="copy the images instead of creating symbolic links")
    ap.add_argument("--viz", type=int, default=0, help="number of check images to draw (train split)")
    a = ap.parse_args()

    done = {}
    for s in SPLITS:
        r = convert_split(a.src, a.dst, s, a.copy)
        if r:
            done[s] = r
    if "train" not in done or "val" not in done:
        sys.exit("[ERROR] train and val are required.")
    write_yaml(a.dst, done)
    json.dump(done, open(a.dst / "stats.json", "w"), indent=2)
    print(f"\n[OK] data.yaml and stats.json written to {a.dst}")
    if a.viz:
        viz(a.dst, "train", a.viz)


if __name__ == "__main__":
    main()
