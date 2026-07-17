# import os
# import subprocess
# import sys

# # လက်ရှိ script ရှိရာ (src/) ကို အခြေခံပြီး Project Root လမ်းကြောင်းကို အလိုအလျောက် ရှာဖွေခြင်း
# script_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.dirname(script_dir)

# def upscale_dataset_split(split_name):
#     # မူရင်းပုံရိပ်များ ရှိရာ လမ်းကြောင်းကို dynamic ရှာဖွေခြင်း
#     input_dir = os.path.join(project_root, "data", f"VisDrone2019-DET-{split_name}", "images")
#     # ရုပ်ထွက် ၄ ဆ မြှင့်တင်ပြီး သိမ်းဆည်းမည့် လမ်းကြောင်း
#     output_dir = os.path.join(project_root, "data", f"VisDrone2019-DET-{split_name}_upscaled", "images")
#     realesrgan_dir = os.path.join(project_root, "src", "Real-ESRGAN")
    
#     if not os.path.exists(input_dir):
#         print(f"Directory not found: {input_dir}. Skipping this split.")
#         return
        
#     os.makedirs(output_dir, exist_ok=True)
    
#     # ၁။ output folder ထဲတွင် ရှိပြီးသားပုံများကို ဖတ်ယူပြီး Set တည်ဆောက်ခြင်း
#     completed_images = set(os.listdir(output_dir))
#     all_images = [f for f in os.listdir(input_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
#     print(f"\n===== Processing Split: {split_name.upper()} =====")
#     print(f"Total raw images: {len(all_images)}")
#     print(f"Already upscaled (Skip): {len(completed_images)}")
    
#     # ၂။ မပြီးသေးသော ကျန်ရှိနေသည့် ပုံများကိုသာ စစ်ထုတ်ယူခြင်း (Safe-Resume Logic)
#     pending_images = [img for img in all_images if img not in completed_images]
#     print(f"Remaining images to process: {len(pending_images)}")
    
#     # ၃။ တစ်ပုံချင်းစီအတွက် Real-ESRGAN inference ကို run ခြင်း
#     for idx, img_name in enumerate(pending_images):
#         img_path = os.path.join(input_dir, img_name)
        
#         # Real-ESRGAN pre-trained command for 4x scaling using RealESRGAN_x4plus
#         cmd = [
#             "python", "inference_realesrgan.py",
#             "-n", "RealESRGAN_x4plus",
#             "-i", img_path,
#             "--outscale", "2",
#             "--output", output_dir
#         ]
        
#         try:
#             # subprocess သုံးပြီး command-line မှတစ်ဆင့် inference run ခြင်း
#             subprocess.run(cmd, cwd=realesrgan_dir, check=True, stdout=subprocess.DEVNULL)
#             if idx % 100 == 0 or idx == len(pending_images) - 1:
#                 print(f"[{split_name.upper()}] Processed {idx + 1}/{len(pending_images)}: {img_name}")
#         except subprocess.CalledProcessError as e:
#             # Error တက်ပါက Infinite loop မဖြစ်စေရန် ချက်ချင်း exit ခေါ်ပြီး လုပ်ငန်းစဉ်ကို ရပ်တန့်စေခြင်း
#             print(f"\n[FATAL ERROR] Failed to process image: {img_name}!")
#             print("Execution stopped to prevent infinite error loops. Please verify your dependencies.")
#             sys.exit(1)

# if __name__ == "__main__":
#     # Splits သုံးခုစလုံးကို အစဉ်လိုက် resolution မြှင့်တင်မည်
#     upscale_dataset_split("train")
#     upscale_dataset_split("val")
#     upscale_dataset_split("test")


import os
import subprocess
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)


def upscale_dataset_split(split_name):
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

    realesrgan_dir = os.path.join(
        project_root,
        "src",
        "Real-ESRGAN"
    )

    if not os.path.exists(input_dir):
        print(f"Directory not found: {input_dir}. Skipping this split.")
        return

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n===== Processing Split: {split_name.upper()} =====")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")


    images = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    images.sort()

    print(f"Total images: {len(images)}")


    for idx, image_name in enumerate(images):

        name, ext = os.path.splitext(image_name)

        output_name = f"{name}_out{ext}"

        output_path = os.path.join(
            output_dir,
            output_name
        )

        input_path = os.path.join(
            input_dir,
            image_name
        )


        # Already processed
        if os.path.exists(output_path):
            print(f"[SKIP] {idx}: {image_name}")
            continue


        print(f"[PROCESS] {idx}: {image_name}")


        cmd = [
    "python",
    "inference_realesrgan.py",
    "-n",
    "RealESRGAN_x4plus",
    "-i",
    input_path,
    "--outscale",
    "2",
    "--output",
    output_dir,
    "--tile",
    "1024"

        ]


        try:
            subprocess.run(
                cmd,
                cwd=realesrgan_dir,
                check=True
            )

        except subprocess.CalledProcessError:
            print(f"Failed processing {image_name}")
            sys.exit(1)


    print(f"[{split_name.upper()}] Completed!")


if __name__ == "__main__":
    upscale_dataset_split("train")
    upscale_dataset_split("val")
    upscale_dataset_split("test")