"""
YOLO dataset augmentation using Albumentations
Folder structure:
  dataset/
    images/
      train/   <- images .jpg/.png
      val/
    labels/
      train/   <- labels .txt (YOLO format)
      val/

Usage:
  python augment_yolo.py

Result: each image → ~10 augmented versions
"""

import os
import cv2
import random
import numpy as np
import albumentations as A
from pathlib import Path


# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATASET_ROOT = r"C:\Users\X\OneDrive\Pulpit\screeny\dataset"        # root dataset folder
AUGMENTATIONS_PER_IMAGE = 10      # number of variants per image
SEED = 42
# ─────────────────────────────────────────────────────────────────────────────

random.seed(SEED)
np.random.seed(SEED)
# Augmentation pipeline – diverse transformations
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.RandomRotate90(p=0.3),
    A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_CONSTANT),

    # Brightness / contrast / color
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
    A.CLAHE(p=0.3),

    # Noise / blur
    A.GaussNoise(p=0.3),
    A.MotionBlur(blur_limit=5, p=0.2),
    A.ImageCompression(quality=(75, 100), p=0.3),

    # Crop / scale
    A.RandomResizedCrop(size=(640, 640), scale=(0.7, 1.0), p=0.4),
    A.PadIfNeeded(min_height=640, min_width=640,
                  border_mode=cv2.BORDER_CONSTANT, p=0.3),

    # Weather / lighting
    A.RandomShadow(p=0.2),
    A.RandomFog(p=0.1),

], bbox_params=A.BboxParams(
    format='yolo',
    label_fields=['class_labels'],
    min_visibility=0.3,   # drop bbox if <30% visible after transformation
    clip=True
))


def read_yolo_labels(label_path):
    """Reads a YOLO .txt file → list of (class_id, cx, cy, w, h)"""
    bboxes, class_labels = [], []
    if not label_path.exists():
        return bboxes, class_labels
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                # Albumentations requires all values in range (0, 1]
                cx = max(0.0001, min(cx, 0.9999))
                cy = max(0.0001, min(cy, 0.9999))
                w = max(0.0001, min(w, 0.9999))
                h = max(0.0001, min(h, 0.9999))
                bboxes.append((cx, cy, w, h))
                class_labels.append(cls)
    return bboxes, class_labels


def write_yolo_labels(label_path, bboxes, class_labels):
    """Saves augmented bboxes to a YOLO .txt file"""
    with open(label_path, 'w') as f:
        for cls, bbox in zip(class_labels, bboxes):
            cx, cy, w, h = bbox
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def augment_split(split):
    img_dir = Path(DATASET_ROOT) / "images" / split
    lbl_dir = Path(DATASET_ROOT) / "labels" / split

    if not img_dir.exists():
        print(f"  [SKIP] Folder not found: {img_dir}")
        return

    all_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + \
                list(img_dir.glob("*.jpeg"))
    # Skip already augmented files (avoid re-augmentation on subsequent runs)
    img_files = [f for f in all_files if "_aug" not in f.stem]

    if not img_files:
        print(f"  [SKIP] No images found in: {img_dir}")
        return

    print(f"\n{'='*55}")
    print(f"  Split: {split.upper()}  |  Original images: {len(img_files)}")
    print(f"  Augmentations per image: {AUGMENTATIONS_PER_IMAGE}")
    print(f"  Estimated total after augmentation: {len(img_files) * (1 + AUGMENTATIONS_PER_IMAGE)}")
    print(f"{'='*55}")

    total_new = 0
    for img_path in img_files:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [ERROR] Cannot read: {img_path.name}")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        label_path = lbl_dir / (img_path.stem + ".txt")
        bboxes, class_labels = read_yolo_labels(label_path)

        for i in range(AUGMENTATIONS_PER_IMAGE):
            try:
                augmented = transform(
                    image=img_rgb,
                    bboxes=bboxes,
                    class_labels=class_labels
                )
            except Exception as e:
                print(f"  [WARN] {img_path.name} augmentation {i}: {e}")
                continue

            aug_img = cv2.cvtColor(augmented['image'], cv2.COLOR_RGB2BGR)
            aug_bboxes = augmented['bboxes']
            aug_labels = augmented['class_labels']

            # Output filename
            new_stem = f"{img_path.stem}_aug{i:03d}"
            new_img_path = img_dir / f"{new_stem}{img_path.suffix}"
            new_lbl_path = lbl_dir / f"{new_stem}.txt"

            if not cv2.imwrite(str(new_img_path), aug_img):
                print(f"  [ERROR] Cannot save: {new_img_path.name}")
                continue
            write_yolo_labels(new_lbl_path, aug_bboxes, aug_labels)
            total_new += 1

        print(f"  ✔ {img_path.name} → +{AUGMENTATIONS_PER_IMAGE} variants")

    print(f"\n  Done! Added {total_new} new images in split '{split}'.")


def main():
    print("\n🔧 YOLO DATASET AUGMENTATION")
    print(f"   Dataset: {DATASET_ROOT}/")
    print(f"   Augmentations per image: {AUGMENTATIONS_PER_IMAGE}")

    for split in ["train", "val"]:
        augment_split(split)

    print("\n✅ argument finished!")
    print("   You can now run YOLO training.")


if __name__ == "__main__":
    main()
