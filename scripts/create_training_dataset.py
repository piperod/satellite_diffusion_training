#!/usr/bin/env python3
"""
Script to create a training dataset from SN7_buildings_train_jpg images
with captions that include location and date information.
"""

import os
import json
import glob
import re
from pathlib import Path
import argparse
from tqdm import tqdm
from datetime import datetime


def parse_location_from_folder(folder_name):
    """
    Parse location information from folder name.
    Example: L15-1848E-0793N_7394_5018_13
    Returns: "Location 15, coordinates 1848E-0793N"
    """
    # Extract the location code (L15-1848E-0793N)
    match = re.match(r'L(\d+)-(\d+E-\d+N)', folder_name)
    if match:
        location_id = match.group(1)
        coordinates = match.group(2)
        return f"Location {location_id}, coordinates {coordinates}"
    else:
        # Fallback: return the folder name as is
        return f"Location {folder_name}"


def parse_date_from_filename(filename):
    """
    Parse date information from filename.
    Example: global_monthly_2018_01_mosaic_L15-1848E-0793N_7394_5018_13.jpg
    Returns: "January 2018"
    """
    # Extract year and month from the filename
    match = re.search(r'global_monthly_(\d{4})_(\d{2})', filename)
    if match:
        year = match.group(1)
        month = int(match.group(2))
        month_name = datetime(year=int(year), month=month, day=1).strftime('%B')
        return f"{month_name} {year}"
    else:
        return "unknown date"


def create_caption(folder_name, filename):
    """
    Create a caption combining location and date information.
    """
    location = parse_location_from_folder(folder_name)
    date = parse_date_from_filename(filename)
    
    # Create a descriptive caption
    caption = f"Satellite image of {location} taken in {date}, showing urban development and building structures"
    
    return caption


def create_dataset_structure(input_dir, output_dir, split_ratio=0.9):
    """
    Create a dataset structure compatible with diffusers training.
    
    Args:
        input_dir (str): Path to SN7_buildings_train_jpg directory
        output_dir (str): Path to output dataset directory
        split_ratio (float): Ratio for train/validation split (default: 0.9 for 90% train)
    """
    
    # Create output directory structure
    train_dir = os.path.join(output_dir, "train")
    val_dir = os.path.join(output_dir, "validation")
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    # Find all subfolders
    subfolders = [f for f in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, f))]
    subfolders.sort()  # Sort for reproducible splits
    
    print(f"Found {len(subfolders)} subfolders")
    
    # Split subfolders into train and validation
    split_idx = int(len(subfolders) * split_ratio)
    train_subfolders = subfolders[:split_idx]
    val_subfolders = subfolders[split_idx:]
    
    print(f"Train subfolders: {len(train_subfolders)}")
    print(f"Validation subfolders: {len(val_subfolders)}")
    
    # Process training data
    train_metadata = []
    print("Processing training data...")
    for subfolder in tqdm(train_subfolders, desc="Processing train"):
        process_subfolder(input_dir, train_dir, subfolder, train_metadata)
    
    # Process validation data
    val_metadata = []
    print("Processing validation data...")
    for subfolder in tqdm(val_subfolders, desc="Processing validation"):
        process_subfolder(input_dir, val_dir, subfolder, val_metadata)
    
    # Save metadata files
    with open(os.path.join(train_dir, "metadata.jsonl"), "w") as f:
        for item in train_metadata:
            f.write(json.dumps(item) + "\n")
    
    with open(os.path.join(val_dir, "metadata.jsonl"), "w") as f:
        for item in val_metadata:
            f.write(json.dumps(item) + "\n")
    
    print(f"\nDataset created successfully!")
    print(f"Training images: {len(train_metadata)}")
    print(f"Validation images: {len(val_metadata)}")
    print(f"Total images: {len(train_metadata) + len(val_metadata)}")
    print(f"Output directory: {output_dir}")


def process_subfolder(input_dir, output_dir, subfolder, metadata_list):
    """
    Process a single subfolder and copy images with metadata.
    """
    input_subfolder = os.path.join(input_dir, subfolder)
    output_subfolder = os.path.join(output_dir, subfolder)
    
    # Create output subfolder
    os.makedirs(output_subfolder, exist_ok=True)
    
    # Find all jpg files
    jpg_files = glob.glob(os.path.join(input_subfolder, "*.jpg"))
    
    for jpg_file in jpg_files:
        filename = os.path.basename(jpg_file)
        
        # Create caption
        caption = create_caption(subfolder, filename)
        
        # Copy image to output directory
        output_path = os.path.join(output_subfolder, filename)
        if not os.path.exists(output_path):
            # Copy the file instead of using symbolic links
            import shutil
            shutil.copy2(jpg_file, output_path)
        
        # Add to metadata
        metadata_list.append({
            "file_name": os.path.join(subfolder, filename),
            "text": caption
        })


def create_simple_dataset(input_dir, output_dir):
    """
    Create a simple dataset structure without train/validation split.
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all subfolders
    subfolders = [f for f in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, f))]
    
    print(f"Found {len(subfolders)} subfolders")
    
    metadata = []
    print("Processing images...")
    for subfolder in tqdm(subfolders, desc="Processing subfolders"):
        input_subfolder = os.path.join(input_dir, subfolder)
        output_subfolder = os.path.join(output_dir, subfolder)
        
        # Create output subfolder
        os.makedirs(output_subfolder, exist_ok=True)
        
        # Find all jpg files
        jpg_files = glob.glob(os.path.join(input_subfolder, "*.jpg"))
        
        for jpg_file in jpg_files:
            filename = os.path.basename(jpg_file)
            
            # Create caption
            caption = create_caption(subfolder, filename)
            
            # Copy image to output directory
            output_path = os.path.join(output_subfolder, filename)
            if not os.path.exists(output_path):
                # Copy the file instead of using symbolic links
                import shutil
                shutil.copy2(jpg_file, output_path)
            
            # Add to metadata
            metadata.append({
                "file_name": os.path.join(subfolder, filename),
                "text": caption
            })
    
    # Save metadata file
    with open(os.path.join(output_dir, "metadata.jsonl"), "w") as f:
        for item in metadata:
            f.write(json.dumps(item) + "\n")
    
    print(f"\nDataset created successfully!")
    print(f"Total images: {len(metadata)}")
    print(f"Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Create training dataset from SN7_buildings_train_jpg')
    parser.add_argument('--input_dir', type=str, default='data/SN7_buildings_train_jpg',
                        help='Input directory containing the converted jpg images')
    parser.add_argument('--output_dir', type=str, default='data/SN7_buildings_dataset',
                        help='Output directory for the training dataset')
    parser.add_argument('--split', action='store_true',
                        help='Create train/validation split')
    parser.add_argument('--split_ratio', type=float, default=0.9,
                        help='Ratio for train/validation split (default: 0.9)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory {args.input_dir} does not exist!")
        return
    
    print(f"Creating dataset from {args.input_dir} to {args.output_dir}")
    
    if args.split:
        create_dataset_structure(args.input_dir, args.output_dir, args.split_ratio)
    else:
        create_simple_dataset(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
