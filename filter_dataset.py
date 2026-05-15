"""
filter_dataset.py
=================
Filters the original 23-class Traffic Violation Detection dataset down to
exactly 4 classes, remaps class IDs, removes images with no kept annotations,
and writes a clean YOLO-format dataset ready for local training.

Original class IDs kept:
    2  → truck          (remapped to 0)
    6  → green light    (remapped to 1)
    7  → stop sign      (remapped to 2)
   13  → speed limit 50 (remapped to 3)

Usage:
    python filter_dataset.py --raw_dir ./raw_dataset --out_dir ./yolo_dataset_4class
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# ── Config ─────────────────────────────────────────────────────────────────────
RANDOM_SEED  = 42
IMAGE_EXTS   = {'.jpg', '.jpeg', '.png'}
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
# TEST_RATIO = 0.15 (remainder)

# Map original class IDs → new sequential IDs
KEEP_CLASSES = {
    2:  0,   # truck          → 0
    6:  1,   # green light    → 1
    7:  2,   # stop sign      → 2
    13: 3,   # speed limit 50 → 3
}

NEW_CLASS_NAMES = {
    0: 'truck',
    1: 'green light',
    2: 'stop sign',
    3: 'speed limit 50',
}

random.seed(RANDOM_SEED)


# ── Helpers ─────────────────────────────────────────────────────────────────────
def find_label_for_image(img_path: Path) -> Path | None:
    """Try several conventions to locate the .txt label for an image."""
    # 1. Same folder, same stem
    lbl = img_path.with_suffix('.txt')
    if lbl.exists():
        return lbl
    # 2. Sibling 'labels/' folder (images/ → labels/)
    lbl = Path(str(img_path.parent).replace('images', 'labels')) / (img_path.stem + '.txt')
    if lbl.exists():
        return lbl
    # 3. Parent folder
    lbl = img_path.parent.parent / 'labels' / (img_path.stem + '.txt')
    if lbl.exists():
        return lbl
    return None


def filter_label(lbl_path: Path) -> list[str]:
    """
    Read a YOLO label file and return only the lines whose class ID is in
    KEEP_CLASSES, with the class ID remapped to the new sequential ID.
    Returns an empty list if the file contains no kept classes.
    """
    kept_lines = []
    try:
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                orig_cls = int(parts[0])
                if orig_cls in KEEP_CLASSES:
                    new_cls = KEEP_CLASSES[orig_cls]
                    kept_lines.append(f"{new_cls} {' '.join(parts[1:])}")
    except Exception as e:
        print(f"  WARNING: could not read {lbl_path}: {e}")
    return kept_lines


def collect_valid_pairs(raw_dir: Path) -> list[tuple[Path, Path, list[str]]]:
    """
    Walk raw_dir recursively, find all image→label pairs that contain at
    least one annotation from KEEP_CLASSES, and return
    (img_path, lbl_path, filtered_lines) tuples.
    """
    all_images = [p for p in raw_dir.rglob('*') if p.suffix.lower() in IMAGE_EXTS]
    valid = []

    for img_path in tqdm(all_images, desc='Scanning images'):
        lbl_path = find_label_for_image(img_path)
        if lbl_path is None:
            continue  # no annotation file → skip
        kept = filter_label(lbl_path)
        if kept:
            valid.append((img_path, lbl_path, kept))

    return valid


def split(pairs: list, train_r: float, val_r: float):
    random.shuffle(pairs)
    n     = len(pairs)
    n_tr  = int(n * train_r)
    n_val = int(n * val_r)
    return pairs[:n_tr], pairs[n_tr:n_tr+n_val], pairs[n_tr+n_val:]


def copy_split(pairs, split_name: str, out_dir: Path):
    img_out = out_dir / 'images' / split_name
    lbl_out = out_dir / 'labels' / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for idx, (img_path, _lbl_path, kept_lines) in enumerate(
            tqdm(pairs, desc=f'  Copying {split_name}')):

        # Unique stem to avoid collisions from different sub-folders
        stem = f"{split_name}_{idx:05d}"
        ext  = img_path.suffix.lower()

        # Copy image (convert to jpg to keep things uniform)
        dst_img = img_out / f"{stem}.jpg"
        try:
            img = Image.open(img_path).convert('RGB')
            img.save(dst_img, 'JPEG', quality=95)
        except Exception as e:
            print(f"  WARNING: skipping {img_path}: {e}")
            continue

        # Write filtered label
        dst_lbl = lbl_out / f"{stem}.txt"
        with open(dst_lbl, 'w') as f:
            f.write('\n'.join(kept_lines) + '\n')

    return len(pairs)


def write_yaml(out_dir: Path):
    yaml_content = f"""\
# 4-Class Traffic Detection Dataset
# Filtered from: Traffic Violation Detection Dataset (23 classes)
# Source: https://www.kaggle.com/datasets/guisahanes/traffic-violation-detection-dataset

path: {out_dir.resolve()}
train: images/train
val:   images/val
test:  images/test

nc: 4

names:
  0: truck
  1: green light
  2: stop sign
  3: speed limit 50
"""
    yaml_path = out_dir / 'data.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"\n  data.yaml written → {yaml_path}")


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Filter dataset to 4 classes')
    parser.add_argument('--raw_dir', type=str, default='./raw_dataset',
                        help='Path to the raw/original dataset folder')
    parser.add_argument('--out_dir', type=str, default='./yolo_dataset_4class',
                        help='Output directory for the filtered dataset')
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    print("=" * 60)
    print("  4-Class Dataset Filter")
    print("=" * 60)
    print(f"  Source : {raw_dir.resolve()}")
    print(f"  Output : {out_dir.resolve()}")
    print(f"  Keeping: {list(NEW_CLASS_NAMES.values())}")
    print()

    if not raw_dir.exists():
        print(f"ERROR: raw_dir '{raw_dir}' does not exist.")
        print("  Download the dataset first with Step 1 of NoteBook.ipynb")
        return

    # 1. Collect all valid image-label pairs
    print("Step 1 — Collecting valid image-label pairs...")
    valid_pairs = collect_valid_pairs(raw_dir)
    print(f"  Found {len(valid_pairs)} images containing at least one kept class.\n")

    if len(valid_pairs) == 0:
        print("ERROR: No valid pairs found. Check --raw_dir path.")
        return

    # 2. Print class distribution in filtered set
    print("Step 2 — Class distribution in filtered dataset:")
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for _, _, lines in valid_pairs:
        for line in lines:
            cls = int(line.split()[0])
            counts[cls] += 1
    for new_id, name in NEW_CLASS_NAMES.items():
        bar = '█' * (counts[new_id] // 10)
        print(f"  [{new_id}] {name:20s}: {counts[new_id]:5d}  {bar}")
    print()

    # 3. Split
    print("Step 3 — Splitting into train / val / test (70/15/15)...")
    train_pairs, val_pairs, test_pairs = split(valid_pairs, TRAIN_RATIO, VAL_RATIO)
    print(f"  Train : {len(train_pairs)}")
    print(f"  Val   : {len(val_pairs)}")
    print(f"  Test  : {len(test_pairs)}")
    print()

    # 4. Copy
    if out_dir.exists():
        print(f"  WARNING: output dir exists — clearing it...")
        shutil.rmtree(out_dir)

    print("Step 4 — Copying filtered images & labels...")
    copy_split(train_pairs, 'train', out_dir)
    copy_split(val_pairs,   'val',   out_dir)
    copy_split(test_pairs,  'test',  out_dir)

    # 5. Write YAML
    print("\nStep 5 — Writing data.yaml...")
    write_yaml(out_dir)

    # 6. Summary
    print("\n" + "=" * 60)
    print("  DONE — Filtered dataset ready!")
    print("=" * 60)
    n_imgs = sum(1 for _ in (out_dir / 'images').rglob('*.jpg'))
    n_lbls = sum(1 for _ in (out_dir / 'labels').rglob('*.txt'))
    print(f"  Total images : {n_imgs}")
    print(f"  Total labels : {n_lbls}")
    print(f"  Output dir   : {out_dir.resolve()}")
    print("\n  Next step: open NoteBook.ipynb and run from Step 4 onward.")


if __name__ == '__main__':
    main()
