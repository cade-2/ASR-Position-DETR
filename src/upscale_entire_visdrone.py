# src/upscale_entire_visdrone.py
import os
import subprocess

def upscale_dataset_split(split_name):
    # မူရင်းပုံရိပ်များ ရှိရာ လမ်းကြောင်း
    input_dir = f"/workspace/projects/ASR-DETR/data/VisDrone2019-DET-{split_name}/images"
    # ရုပ်ထွက် ၄ ဆ မြှင့်တင်ပြီး သိမ်းဆည်းမည့် လမ်းကြောင်း
    output_dir = f"/workspace/projects/ASR-DETR/data/VisDrone2019-DET-{split_name}_upscaled/images"
    realesrgan_dir = "/workspace/projects/ASR-DETR/src/Real-ESRGAN"
    
    if not os.path.exists(input_dir):
        print(f"Directory not found: {input_dir}. Skipping this split.")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    # ၁။ output folder ထဲတွင် ရှိပြီးသားပုံများကို ဖတ်ယူပြီး Set တည်ဆောက်ခြင်း
    completed_images = set(os.listdir(output_dir))
    all_images = [f for f in os.listdir(input_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"\n===== Processing Split: {split_name.upper()} =====")
    print(f"Total raw images: {len(all_images)}")
    print(f"Already upscaled (Skip): {len(completed_images)}")
    
    # ၂။ မပြီးသေးသော ကျန်ရှိနေသည့် ပုံများကိုသာ စစ်ထုတ်ယူခြင်း (Safe-Resume Logic)
    pending_images = [img for img in all_images if img not in completed_images]
    print(f"Remaining images to process: {len(pending_images)}")
    
    # ၃။ တစ်ပုံချင်းစီအတွက် Real-ESRGAN inference ကို run ခြင်း [6]
    for idx, img_name in enumerate(pending_images):
        img_path = os.path.join(input_dir, img_name)
        
        # Real-ESRGAN pre-trained command for 4x scaling using RealESRGAN_x4plus [7]
        cmd = [
            "python", os.path.join(realesrgan_dir, "inference_realesrgan.py"),
            "-n", "RealESRGAN_x4plus",
            "-i", img_path,
            "--outscale", "4",
            "--output", output_dir
        ]
        
        try:
            # subprocess သုံးပြီး command-line မှတစ်ဆင့် inference run ခြင်း
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            if idx % 100 == 0 or idx == len(pending_images) - 1:
                print(f"[{split_name.upper()}] Processed {idx + 1}/{len(pending_images)}: {img_name}")
        except subprocess.CalledProcessError as e:
            print(f"Error processing {img_name}: {e}")

if __name__ == "__main__":
    # Train, Validation နှင့် Test Splits သုံးခုစလုံးကို အစဉ်လိုက် resolution မြှင့်တင်မည် [1]
    upscale_dataset_split("train")
    upscale_dataset_split("val")
    upscale_dataset_split("test")

