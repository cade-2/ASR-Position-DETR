import os
import json
import shutil
from pathlib import Path
from PIL import Image

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path("/workspace/ASR-Position-DETR")

DATA_ROOT = PROJECT_ROOT / "data"

OUTPUT_ROOT = DATA_ROOT / "coco_visdrone"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# ==========================================================
# VisDrone Categories
# Official VisDrone Detection Categories
# ==========================================================

CATEGORIES = [
    {"id": 1, "name": "pedestrian"},
    {"id": 2, "name": "people"},
    {"id": 3, "name": "bicycle"},
    {"id": 4, "name": "car"},
    {"id": 5, "name": "van"},
    {"id": 6, "name": "truck"},
    {"id": 7, "name": "tricycle"},
    {"id": 8, "name": "awning-tricycle"},
    {"id": 9, "name": "bus"},
    {"id": 10, "name": "motor"},
]

# ==========================================================
# COCO JSON Template
# ==========================================================

def create_coco_dict():

    return {
        "images": [],
        "annotations": [],
        "categories": CATEGORIES,
    }

# ==========================================================
# Read Image Size
# ==========================================================

def read_image_size(image_path):

    with Image.open(image_path) as img:

        width, height = img.size

    return width, height

# ==========================================================
# Read Annotation TXT
# ==========================================================

def read_annotation(txt_path):

    with open(txt_path, "r") as f:

        lines = f.readlines()

    return lines

# ==========================================================
# Create Output Folder
# ==========================================================

def ensure_dir(path):

    os.makedirs(path, exist_ok=True)

# ==========================================================
# Print Helper
# ==========================================================

def print_header(title):

    print("=" * 60)
    print(title)
    print("=" * 60)


    # ==========================================================
# Convert One Dataset Split
# ==========================================================

def convert_split(split_name):

    print_header(f"Converting {split_name}")

    image_dir = DATA_ROOT / f"VisDrone2019-DET-{split_name}_upscaled" / "images"
    ann_dir = DATA_ROOT / f"VisDrone2019-DET-{split_name}_upscaled" / "annotations"

    if not image_dir.exists():
        print(f"[ERROR] Image folder not found:\n{image_dir}")
        return

    if not ann_dir.exists():
        print(f"[ERROR] Annotation folder not found:\n{ann_dir}")
        return

    coco = create_coco_dict()

    image_id = 1
    annotation_id = 1

    image_files = sorted(image_dir.glob("*.jpg"))

    print(f"Images : {len(image_files)}")

    for image_path in image_files:

        width, height = read_image_size(image_path)

        coco["images"].append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )

        txt_path = ann_dir / (image_path.stem + ".txt")

        if txt_path.exists():

            lines = read_annotation(txt_path)

            for line in lines:

                line = line.strip()

                if line == "":
                    continue

                parts = line.split(",")

                if len(parts) < 8:
                    continue

                x = float(parts[0])
                y = float(parts[1])
                w = float(parts[2])
                h = float(parts[3])

                score = int(parts[4])
                category = int(parts[5])
                truncation = int(parts[6])
                occlusion = int(parts[7])

                # Ignore Region
                if score == 0:
                    continue

                coco["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category,
                        "bbox": [x, y, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                    }
                )

                annotation_id += 1

        image_id += 1

    print(f"Annotations : {len(coco['annotations'])}")

    return coco


    # ==========================================================
# Save COCO JSON
# ==========================================================

def save_coco_json(coco_dict, split_name):

    ann_dir = OUTPUT_ROOT / "annotations"

    ensure_dir(ann_dir)

    output_json = ann_dir / f"instances_{split_name}.json"

    with open(output_json, "w") as f:
        json.dump(coco_dict, f, indent=4)

    print(f"[OK] Saved : {output_json}")

    import shutil

# ==========================================================
# Copy Images
# ==========================================================

def copy_images(split_name):

    src_dir = DATA_ROOT / f"VisDrone2019-DET-{split_name}_upscaled" / "images"
    dst_dir = OUTPUT_ROOT / split_name

    ensure_dir(dst_dir)

    image_files = sorted(src_dir.glob("*.jpg"))

    print(f"Copying {len(image_files)} images...")

    for img in image_files:

        dst = dst_dir / img.name

        if not dst.exists():
            shutil.copy2(img, dst)

    print(f"[OK] Images copied -> {dst_dir}")

# ==========================================================
# Process Split
# ==========================================================

def process_split(split_name):

    coco = convert_split(split_name)

    if coco is None:
        return

    copy_images(split_name)

    save_coco_json(coco, split_name)

# ==========================================================
# Main
# ==========================================================

def main():

    splits = [
        "train",
        "val",
        "test-dev",
    ]

    for split in splits:

        process_split(split)

    print("\n===================================")
    print("COCO Conversion Finished")
    print("===================================")

if __name__ == "__main__":
    main()