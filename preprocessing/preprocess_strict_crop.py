import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.functional as F

def preprocess_dataset(src_root, output_root_crop, output_root_resize, size=512):
    src_path = Path(src_root)
    crop_path = Path(output_root_crop)
    resize_path = Path(output_root_resize)
    
    valid_exts = {'.png', '.jpg', '.jpeg'}
    files = [p for p in src_path.rglob('*') if p.suffix.lower() in valid_exts]
    
    print(f"--- Starting Preprocessing ---")
    print(f"Source: {src_root}")
    print(f"Target Mode A (Strict Crop): {output_root_crop}")
    print(f"Target Mode B (Baseline Resize): {output_root_resize}")
    
    count_crop = 0
    count_resize = 0
    dropped_small = 0
    
    for file_path in tqdm(files):
        try:
            with Image.open(file_path) as img:
                img = img.convert('RGB')
                w, h = img.size
                
                rel_path = file_path.relative_to(src_path)
                
                if min(w, h) >= size:
                    img_crop = F.center_crop(img, output_size=(size, size))
                    
                    target_crop = crop_path / rel_path
                    target_crop.parent.mkdir(parents=True, exist_ok=True)
                    img_crop.save(target_crop)
                    count_crop += 1
                else:
                    dropped_small += 1
                
                img_resize = img.resize((size, size), resample=Image.BICUBIC)
                
                target_resize = resize_path / rel_path
                target_resize.parent.mkdir(parents=True, exist_ok=True)
                img_resize.save(target_resize)
                count_resize += 1
                
        except Exception as e:
            print(f"Error: {file_path} - {e}")

    print(f"\n--- Summary ---")
    print(f"Total processed: {len(files)}")
    print(f"1. Strict Crop dataset saved: {count_crop} images.")
    print(f"   (Dropped {dropped_small} images because size < {size})")
    print(f"2. Baseline Resize dataset saved: {count_resize} images.")
    print(f"   (Note: This contains interpolation artifacts for baseline comparison)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True, help="Path to the PNG dataset from step 1")
    parser.add_argument("--out_crop", type=str, required=True, help="Output path for Strict Crop data")
    parser.add_argument("--out_resize", type=str, required=True, help="Output path for Baseline Resize data")
    parser.add_argument("--size", type=int, default=512)
    
    args = parser.parse_args()
    preprocess_dataset(args.source, args.out_crop, args.out_resize, args.size)
