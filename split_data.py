import os
import shutil
import random

def split_data(source_dir, train_dir, val_dir, split_ratio=0.8):
    # Get all class folders in the source_dir
    classes = [folder for folder in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, folder))]

    for cls in classes:
        cls_folder = os.path.join(source_dir, cls)
        images = os.listdir(cls_folder)
        random.shuffle(images)

        split_point = int(len(images) * split_ratio)
        train_images = images[:split_point]
        val_images = images[split_point:]

        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

        for img in train_images:
            src = os.path.join(cls_folder, img)
            dst = os.path.join(train_dir, cls, img)
            shutil.copy2(src, dst)

        for img in val_images:
            src = os.path.join(cls_folder, img)
            dst = os.path.join(val_dir, cls, img)
            shutil.copy2(src, dst)

    print("✅ Dataset split complete! 🚀")

if __name__ == "__main__":
    SOURCE = "dataset"           # original unzipped folder with class folders
    TRAIN = "data/train"         # your project train path
    VAL = "data/val"             # your project val path

    split_data(SOURCE, TRAIN, VAL, split_ratio=0.8)
