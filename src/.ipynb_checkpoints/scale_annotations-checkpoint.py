import os

SCALE = 2


def scale_visdrone_annotations(split_name, project_root="/workspace/ASR-Position-DETR"):

    input_dir = os.path.join(
        project_root,
        "data",
        f"VisDrone2019-DET-{split_name}",
        "annotations"
    )

    output_dir = os.path.join(
        project_root,
        "data",
        f"VisDrone2019-DET-{split_name}_upscaled",
        "annotations"
    )

    if not os.path.exists(input_dir):
        print(f"[-] Input folder not found: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    txt_files = sorted(
        f for f in os.listdir(input_dir)
        if f.lower().endswith(".txt")
    )

    print(f"\n===== {split_name.upper()} =====")
    print(f"Total annotation files: {len(txt_files)}")

    processed = 0
    skipped = 0

    for file_name in txt_files:

        in_path = os.path.join(input_dir, file_name)
        out_path = os.path.join(output_dir, file_name)

        # Skip if already processed
        if os.path.exists(out_path):
            skipped += 1
            print(f"[SKIP] {file_name}")
            continue

        with open(in_path, "r") as f:
            lines = f.readlines()

        new_lines = []

        for line in lines:

            line = line.strip()

            if line == "":
                continue

            parts = line.split(",")

            if len(parts) < 8:
                new_lines.append(line + "\n")
                continue

            try:
                x = int(float(parts[0]) * SCALE)
                y = int(float(parts[1]) * SCALE)
                w = int(float(parts[2]) * SCALE)
                h = int(float(parts[3]) * SCALE)

                parts[0] = str(x)
                parts[1] = str(y)
                parts[2] = str(w)
                parts[3] = str(h)

            except ValueError:
                # Keep original line if conversion fails
                new_lines.append(line + "\n")
                continue

            new_lines.append(",".join(parts) + "\n")

        with open(out_path, "w") as f:
            f.writelines(new_lines)

        processed += 1
        print(f"[DONE] {file_name}")

    print(f"\n{split_name.upper()} Completed")
    print(f"Processed : {processed}")
    print(f"Skipped   : {skipped}")


if __name__ == "__main__":

    for split in [
        "train",
        "val",
        "test-dev"
    ]:
        scale_visdrone_annotations(split)