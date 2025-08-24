#!/usr/bin/env python3
"""
Verification script to check that the training setup is complete and ready.
"""

import os
import json
from pathlib import Path


def check_dataset_structure():
    """Check that the dataset structure is correct."""
    print("🔍 Checking dataset structure...")
    
    # Check main directories
    required_dirs = [
        "data/SN7_buildings_train_jpg",
        "data/SN7_buildings_dataset/train",
        "data/SN7_buildings_dataset/validation"
    ]
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✅ {dir_path}")
        else:
            print(f"❌ {dir_path} - MISSING")
            return False
    
    return True


def check_metadata_files():
    """Check that metadata files exist and are valid."""
    print("\n📄 Checking metadata files...")
    
    metadata_files = [
        "data/SN7_buildings_dataset/train/metadata.jsonl",
        "data/SN7_buildings_dataset/validation/metadata.jsonl"
    ]
    
    total_images = 0
    
    for metadata_file in metadata_files:
        if not os.path.exists(metadata_file):
            print(f"❌ {metadata_file} - MISSING")
            return False
        
        # Count lines in metadata file
        with open(metadata_file, 'r') as f:
            lines = f.readlines()
            count = len(lines)
            total_images += count
            print(f"✅ {metadata_file} - {count} images")
            
            # Check first few entries
            if lines:
                try:
                    first_entry = json.loads(lines[0])
                    if "file_name" in first_entry and "text" in first_entry:
                        print(f"   📝 Sample caption: {first_entry['text'][:80]}...")
                    else:
                        print(f"   ⚠️  Invalid metadata format")
                        return False
                except json.JSONDecodeError:
                    print(f"   ⚠️  Invalid JSON in metadata")
                    return False
    
    print(f"📊 Total images: {total_images}")
    return True


def check_image_files():
    """Check that image files exist and are accessible."""
    print("\n🖼️  Checking image files...")
    
    # Check a few sample images
    sample_locations = [
        "L15-1848E-0793N_7394_5018_13",
        "L15-1748E-1247N_6993_3202_13",
        "L15-1204E-1204N_4819_3372_13"
    ]
    
    for location in sample_locations:
        train_path = f"data/SN7_buildings_dataset/train/{location}"
        val_path = f"data/SN7_buildings_dataset/validation/{location}"
        
        if os.path.exists(train_path):
            jpg_files = [f for f in os.listdir(train_path) if f.endswith('.jpg')]
            print(f"✅ {train_path} - {len(jpg_files)} images")
        elif os.path.exists(val_path):
            jpg_files = [f for f in os.listdir(val_path) if f.endswith('.jpg')]
            print(f"✅ {val_path} - {len(jpg_files)} images")
        else:
            print(f"⚠️  {location} - No images found in train or validation")
    
    return True


def check_training_scripts():
    """Check that training scripts exist."""
    print("\n📜 Checking training scripts...")
    
    required_scripts = [
        "convert_tif_to_jpg.py",
        "create_training_dataset.py",
        "train_satellite_diffusion.py",
        "inference_satellite.py"
    ]
    
    for script in required_scripts:
        if os.path.exists(script):
            print(f"✅ {script}")
        else:
            print(f"❌ {script} - MISSING")
            return False
    
    return True


def check_diffusers_setup():
    """Check that diffusers is properly set up."""
    print("\n🧨 Checking diffusers setup...")
    
    diffusers_dir = "diffusers"
    if not os.path.exists(diffusers_dir):
        print(f"❌ {diffusers_dir} - MISSING")
        return False
    
    training_script = "diffusers/examples/text_to_image/train_text_to_image.py"
    if not os.path.exists(training_script):
        print(f"❌ {training_script} - MISSING")
        return False
    
    print(f"✅ diffusers directory found")
    print(f"✅ Training script found")
    return True


def check_dependencies():
    """Check that required dependencies are available."""
    print("\n📦 Checking dependencies...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
    except ImportError:
        print(f"❌ PyTorch - NOT INSTALLED")
        return False
    
    try:
        import diffusers
        print(f"✅ diffusers {diffusers.__version__}")
    except ImportError:
        print(f"❌ diffusers - NOT INSTALLED")
        return False
    
    try:
        import transformers
        print(f"✅ transformers {transformers.__version__}")
    except ImportError:
        print(f"❌ transformers - NOT INSTALLED")
        return False
    
    try:
        import accelerate
        print(f"✅ accelerate {accelerate.__version__}")
    except ImportError:
        print(f"❌ accelerate - NOT INSTALLED")
        return False
    
    return True


def main():
    """Main verification function."""
    print("🚀 Satellite Imagery Training Setup Verification")
    print("=" * 60)
    
    checks = [
        check_dataset_structure,
        check_metadata_files,
        check_image_files,
        check_training_scripts,
        check_diffusers_setup,
        check_dependencies
    ]
    
    all_passed = True
    
    for check in checks:
        if not check():
            all_passed = False
            break
    
    print("\n" + "=" * 60)
    
    if all_passed:
        print("🎉 All checks passed! Your training setup is ready.")
        print("\n📋 Next steps:")
        print("1. Run: python train_satellite_diffusion.py")
        print("2. Monitor training with: tensorboard --logdir sd-satellite-model/logs")
        print("3. Generate images with: python inference_satellite.py")
    else:
        print("❌ Some checks failed. Please fix the issues above before training.")
        print("\n🔧 Common fixes:")
        print("1. Run: python convert_tif_to_jpg.py")
        print("2. Run: python create_training_dataset.py --split")
        print("3. Install missing dependencies: pip install diffusers transformers accelerate")
    
    print("\n📚 For more information, see README_satellite_training.md")


if __name__ == "__main__":
    main()

