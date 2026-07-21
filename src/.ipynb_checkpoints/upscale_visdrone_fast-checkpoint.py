import os
import cv2
import torch

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


# ==============================
# Project Path
# ==============================

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)


# ==============================
# Create Real-ESRGAN Model
# ==============================

def create_upsampler():

    model_path = os.path.join(
        project_root,
        "src",
        "Real-ESRGAN",
        "weights",
        "RealESRGAN_x4plus.pth"
    )

    print("\nLoading Real-ESRGAN model...")
    print(model_path)


    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4
    )


    upsampler = RealESRGANer(
        scale=4,
        model_path=model_path,
        model=model,
        tile=1024,        # RTX 3090 OK
        tile_pad=10,
        pre_pad=0,
        half=True         # FP16 for faster GPU inference
    )


    print("Model loaded successfully!\n")

    return upsampler



# ==============================
# Upscale Dataset
# ==============================

def upscale_dataset_split(split_name, upsampler):


    input_dir = os.path.join(
        project_root,
        "data",
        f"VisDrone2019-DET-{split_name}",
        "images"
    )


    output_dir = os.path.join(
        project_root,
        "data",
        f"VisDrone2019-DET-{split_name}_upscaled",
        "images"
    )


    if not os.path.exists(input_dir):

        print(
            f"Input not found: {input_dir}"
        )

        return



    os.makedirs(
        output_dir,
        exist_ok=True
    )


    images = sorted(
        [
            f for f in os.listdir(input_dir)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]
    )


    print("==============================")
    print(f"Processing {split_name.upper()}")
    print(f"Total images: {len(images)}")
    print("==============================")



    for idx, image_name in enumerate(images):


        name, ext = os.path.splitext(image_name)


        output_name = (
            f"{name}_out{ext}"
        )


        input_path = os.path.join(
            input_dir,
            image_name
        )


        output_path = os.path.join(
            output_dir,
            output_name
        )



        # Resume support
        if os.path.exists(output_path):

            print(
                f"[SKIP] {idx}: {image_name}"
            )

            continue



        print(
            f"[PROCESS] {idx}: {image_name}"
        )


        img = cv2.imread(input_path)


        if img is None:

            print(
                f"Cannot read {image_name}"
            )

            continue



        try:

            output, _ = upsampler.enhance(
                img,
                outscale=2
            )


            cv2.imwrite(
                output_path,
                output
            )


            print(
                f"[DONE] {image_name}"
            )


        except RuntimeError as e:


            print(
                "CUDA Error:",
                e
            )


            print(
                "Try reducing tile size."
            )


            torch.cuda.empty_cache()

            break



    print(
        f"{split_name.upper()} completed!"
    )




# ==============================
# Main
# ==============================

if __name__ == "__main__":


    print(
        "CUDA Available:",
        torch.cuda.is_available()
    )


    upsampler = create_upsampler()


    upscale_dataset_split(
        "train",
        upsampler
    )


    upscale_dataset_split(
        "val",
        upsampler
    )


    upscale_dataset_split("test-dev", upsampler)
    upscale_dataset_split("test-challenge", upsampler)