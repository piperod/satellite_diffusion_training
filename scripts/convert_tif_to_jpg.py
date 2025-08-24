#!/usr/bin/env python3
"""
Script to convert .tif images from SN7_buildings_train dataset to .jpg format
for training purposes.
"""

import os
import glob
from PIL import Image
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm


def convert_tif_to_jpg(input_path, output_path, quality=95):
    """
    Convert a .tif file to .jpg format with proper normalization.
    
    Args:
        input_path (str): Path to input .tif file
        output_path (str): Path to output .jpg file
        quality (int): JPEG quality (1-100)
    """
    try:
        # Open the TIF file
        with Image.open(input_path) as img:
            # Convert to RGB if necessary (some TIF files might be grayscale or have different modes)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Normalize the image data if it's in a different range
            img_array = np.array(img)
            
            # If the image is in float format (0-1), convert to uint8 (0-255)
            if img_array.dtype == np.float32 or img_array.dtype == np.float64:
                if img_array.max() <= 1.0:
                    img_array = (img_array * 255).astype(np.uint8)
                else:
                    img_array = img_array.astype(np.uint8)
            
            # Convert back to PIL Image
            img = Image.fromarray(img_array)
            
            # Save as JPEG
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
            
    except Exception as e:
        print(f"Error converting {input_path}: {e}")
        return False
    
    return True


def process_dataset(input_dir, output_dir, quality=95):
    """
    Process all .tif files in the dataset and convert them to .jpg format.
    
    Args:
        input_dir (str): Path to the input dataset directory
        output_dir (str): Path to the output directory
        quality (int): JPEG quality (1-100)
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all subfolders in the train directory
    train_dir = os.path.join(input_dir, 'train')
    if not os.path.exists(train_dir):
        print(f"Error: {train_dir} does not exist!")
        return
    
    subfolders = [f for f in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, f))]
    
    print(f"Found {len(subfolders)} subfolders to process")
    
    total_converted = 0
    total_errors = 0
    
    # Process each subfolder
    for subfolder in tqdm(subfolders, desc="Processing subfolders"):
        subfolder_path = os.path.join(train_dir, subfolder)
        images_dir = os.path.join(subfolder_path, 'images')
        
        # Check if images directory exists
        if not os.path.exists(images_dir):
            print(f"Warning: No images directory found in {subfolder}")
            continue
        
        # Create corresponding output subfolder
        output_subfolder = os.path.join(output_dir, subfolder)
        os.makedirs(output_subfolder, exist_ok=True)
        
        # Find all .tif files in the images directory
        tif_files = glob.glob(os.path.join(images_dir, '*.tif'))
        
        if not tif_files:
            print(f"Warning: No .tif files found in {images_dir}")
            continue
        
        # Convert each .tif file to .jpg
        for tif_file in tif_files:
            # Get the filename without extension
            filename = os.path.splitext(os.path.basename(tif_file))[0]
            jpg_filename = f"{filename}.jpg"
            jpg_path = os.path.join(output_subfolder, jpg_filename)
            
            # Convert the file
            if convert_tif_to_jpg(tif_file, jpg_path, quality):
                total_converted += 1
            else:
                total_errors += 1
    
    print(f"\nConversion completed!")
    print(f"Total files converted: {total_converted}")
    print(f"Total errors: {total_errors}")
    print(f"Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Convert .tif images to .jpg format for training')
    parser.add_argument('--input_dir', type=str, default='data/SN7_buildings_train',
                        help='Input directory containing the SN7_buildings_train dataset')
    parser.add_argument('--output_dir', type=str, default='data/SN7_buildings_train_jpg',
                        help='Output directory for converted .jpg images')
    parser.add_argument('--quality', type=int, default=95,
                        help='JPEG quality (1-100, default: 95)')
    
    args = parser.parse_args()
    
    print(f"Converting .tif files from {args.input_dir} to {args.output_dir}")
    print(f"JPEG quality: {args.quality}")
    
    process_dataset(args.input_dir, args.output_dir, args.quality)


if __name__ == "__main__":
    main()
