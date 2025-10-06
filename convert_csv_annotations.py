import os
import pandas as pd

# Paths
base_dir = r"E:\yolov8_project\dataset\SKU110K_fixed"
ann_dir = os.path.join(base_dir, "annotations")
img_dir = os.path.join(base_dir, "images")

# Output directory for YOLO labels
labels_dir = os.path.join(base_dir, "labels")
os.makedirs(labels_dir, exist_ok=True)

def convert_csv_to_yolo(csv_file, split):
    df = pd.read_csv(csv_file, header=None)  # No headers in CSV

    for idx, row in df.iterrows():
        img_name = row[0]   # first column = filename
        x1, y1, x2, y2 = row[1], row[2], row[3], row[4]
        w_img, h_img = row[6], row[7]

        # Convert to YOLO format (class cx cy bw bh)
        cx = ((x1 + x2) / 2) / w_img
        cy = ((y1 + y2) / 2) / h_img
        bw = (x2 - x1) / w_img
        bh = (y2 - y1) / h_img

        label_path = os.path.join(labels_dir, img_name.replace(".jpg", ".txt"))
        with open(label_path, "a") as f:
            f.write(f"0 {cx} {cy} {bw} {bh}\n")

    print(f"[OK] {split} annotations converted to YOLO format.")

# Convert train, val, test
convert_csv_to_yolo(os.path.join(ann_dir, "annotations_train.csv"), "train")
convert_csv_to_yolo(os.path.join(ann_dir, "annotations_val.csv"), "val")
convert_csv_to_yolo(os.path.join(ann_dir, "annotations_test.csv"), "test")
