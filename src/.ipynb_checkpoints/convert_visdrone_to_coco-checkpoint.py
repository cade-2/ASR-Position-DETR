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
# VisDrone Categories (1 to 10)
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

def create_coco_dict():
    return {
        "images": [],
        "annotations": [],
        "categories": CATEGORIES,
    }

def read_image_size(image_path):
    with Image.open(image_path) as img:
        return img.size  # returns (width, height)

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

    if not image_dir.exists() or not ann_dir.exists():
        print(f"[ERROR] Directory missing for {split_name}")
        return None

    coco = create_coco_dict()
    image_id = 1
    annotation_id = 1

    image_files = sorted(image_dir.glob("*.jpg"))
    print(f"Total Images Found: {len(image_files)}")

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

        # 💡 _out Suffix ကို ဖယ်ထုတ်ပြီး TXT File ရှာခြင်း
        raw_stem = image_path.stem
        if raw_stem.endswith("_out"):
            clean_stem = raw_stem[:-4]  # '_out' (4 letters) ကို ဖြုတ်မည်
        else:
            clean_stem = raw_stem

        txt_path = ann_dir / f"{clean_stem}.txt"

        if txt_path.exists():
            with open(txt_path, "r") as f:
                lines = f.readlines()

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(",")
                if len(parts) < 6:
                    continue

                try:
                    x = float(parts[0])
                    y = float(parts[1])
                    w = float(parts[2])
                    h = float(parts[3])
                    category = int(float(parts[5]))
                except ValueError:
                    continue

                # Category 1 မှ 10 အတွင်းသာ ရယူမည် (0=Ignored, 11=Others)
                if category not in range(1, 11):
                    continue

                if w <= 0 or h <= 0:
                    continue

                coco["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category,
                        "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                        "area": round(w * h, 2),
                        "iscrowd": 0,
                    }
                )

                annotation_id += 1

        image_id += 1

    print(f"Total Annotations Converted: {len(coco['annotations'])}")
    return coco

# ==========================================================
# Save COCO JSON & Copy Images
# ==========================================================

def save_coco_json(coco_dict, split_name):
    ann_dir = OUTPUT_ROOT / "annotations"
    os.makedirs(ann_dir, exist_ok=True)

    output_json = ann_dir / f"instances_{split_name}.json"

    with open(output_json, "w") as f:
        json.dump(coco_dict, f, indent=4)

    print(f"[OK] Saved JSON -> {output_json}")

def copy_images(split_name):
    src_dir = DATA_ROOT / f"VisDrone2019-DET-{split_name}_upscaled" / "images"
    dst_dir = OUTPUT_ROOT / split_name

    os.makedirs(dst_dir, exist_ok=True)

    image_files = sorted(src_dir.glob("*.jpg"))
    print(f"Copying {len(image_files)} images...")

    for img in image_files:
        dst = dst_dir / img.name
        if not dst.exists():
            shutil.copy2(img, dst)

    print(f"[OK] Images copied -> {dst_dir}")

def process_split(split_name):
    coco = convert_split(split_name)
    if coco is None:
        return

    copy_images(split_name)
    save_coco_json(coco, split_name)

def main():
    splits = ["train", "val", "test-dev"]
    for split in splits:
        process_split(split)

    print("\n===================================")
    print("COCO Conversion Finished Successfully!")
    print("===================================")

if __name__ == "__main__":
    main()