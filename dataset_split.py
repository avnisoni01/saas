import os
import random
import shutil
import yaml

# ==============================
# Paths
# ==============================
project_dir = r"E:\yolov8_project"
dataset_dir = os.path.join(project_dir, "dataset", "SKU110K_fixed")
images_dir = os.path.join(dataset_dir, "images")
labels_dir = os.path.join(dataset_dir, "labels")

# YOLO expected folder structure
train_images = os.path.join(images_dir, "train")
val_images = os.path.join(images_dir, "val")
train_labels = os.path.join(labels_dir, "train")
val_labels = os.path.join(labels_dir, "val")

# Create folders
for d in [train_images, val_images, train_labels, val_labels]:
    os.makedirs(d, exist_ok=True)

# ==============================
# Split dataset (90% train, 10% val)
# ==============================
all_images = [f for f in os.listdir(images_dir) if f.endswith((".jpg", ".png", ".jpeg"))]
random.shuffle(all_images)
split_index = int(0.9 * len(all_images))
train_files = all_images[:split_index]
val_files = all_images[split_index:]

def move_files(files, dest_images, dest_labels):
    for file in files:
        # Image
        src_img = os.path.join(images_dir, file)
        dst_img = os.path.join(dest_images, file)
        shutil.copy(src_img, dst_img)

        # Label (same filename but .txt)
        label_file = file.rsplit(".", 1)[0] + ".txt"
        src_lbl = os.path.join(labels_dir, label_file)
        dst_lbl = os.path.join(dest_labels, label_file)
        if os.path.exists(src_lbl):
            shutil.copy(src_lbl, dst_lbl)

# Move training files
move_files(train_files, train_images, train_labels)
# Move validation files
move_files(val_files, val_images, val_labels)

print(f"✅ Done! {len(train_files)} train images, {len(val_files)} val images created.")

# ==============================
# Update YAML file automatically
# ==============================
yaml_path = os.path.join(project_dir, "sku110k.yaml")

data_yaml = {
    'path': dataset_dir,
    'train': os.path.relpath(train_images, project_dir).replace("\\", "/"),
    'val': os.path.relpath(val_images, project_dir).replace("\\", "/"),
    'nc': 1,  # change to actual number of classes
    'names': ['object']  # replace with actual class names if available
}

with open(yaml_path, 'w') as f:
    yaml.dump(data_yaml, f, default_flow_style=False)

print(f"✅ YAML file updated at: {yaml_path}")
