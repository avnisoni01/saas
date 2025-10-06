# organize_dataset.py
# Moves images and their label files into images/{train,val,test} and labels/{train,val,test}
# Usage: activate your venv, cd E:\yolov8_project, then: python organize_dataset.py

import os
import shutil

base_dir = r"E:\yolov8_project\dataset\SKU110K_fixed"
images_src = os.path.join(base_dir, "images")
labels_src = os.path.join(base_dir, "labels")
ann_dir = os.path.join(base_dir, "annotations")

# target folders
for split in ("train", "val", "test"):
    os.makedirs(os.path.join(base_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "labels", split), exist_ok=True)

def get_unique_images_from_csv(csv_path):
    imgs = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 1 and parts[0].strip():
                imgs.add(parts[0].strip())
    return imgs

splits = {
    "train": os.path.join(ann_dir, "annotations_train.csv"),
    "val":   os.path.join(ann_dir, "annotations_val.csv"),
    "test":  os.path.join(ann_dir, "annotations_test.csv"),
}

for split, csv_path in splits.items():
    print(f"\n[INFO] Processing split: {split}")
    if not os.path.exists(csv_path):
        print(f"  [WARN] CSV not found: {csv_path}  — skipping")
        continue

    images_list = sorted(get_unique_images_from_csv(csv_path))
    total = len(images_list)
    print(f"  Found {total} unique images for {split}")

    moved = 0
    for i, img_name in enumerate(images_list, 1):
        src_img = os.path.join(images_src, img_name)
        dst_img = os.path.join(base_dir, "images", split, img_name)

        # move image if exists and not already moved
        if os.path.exists(src_img) and not os.path.exists(dst_img):
            try:
                shutil.move(src_img, dst_img)
            except Exception as e:
                print(f"   [ERR] moving image {img_name}: {e}")

        # corresponding label file (may be in labels_src root)
        label_name = img_name.rsplit(".", 1)[0] + ".txt"
        src_label = os.path.join(labels_src, label_name)
        dst_label = os.path.join(base_dir, "labels", split, label_name)

        if os.path.exists(src_label) and not os.path.exists(dst_label):
            try:
                shutil.move(src_label, dst_label)
            except Exception as e:
                print(f"   [ERR] moving label {label_name}: {e}")

        moved += 1
        if i % 1000 == 0 or i == total:
            print(f"   {i}/{total} images processed for {split}")

print("\n[DONE] Organizing complete. Check images/<split> and labels/<split> folders.")
