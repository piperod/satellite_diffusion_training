#!/usr/bin/env python3
"""
Training script for satellite imagery diffusion model using the SN7 buildings dataset.
Based on the diffusers train_text_to_image.py example.
"""

import os
import sys
import argparse
from pathlib import Path

# Add the diffusers examples directory to the path
diffusers_examples_dir = "diffusers/examples/text_to_image"
if os.path.exists(diffusers_examples_dir):
    sys.path.insert(0, diffusers_examples_dir)

# Import the training script
from train_text_to_image import main as train_main, parse_args


def create_satellite_training_args():
    """
    Create training arguments optimized for satellite imagery training.
    """
    # Base arguments for satellite imagery training
    base_args = [
        "--pretrained_model_name_or_path=CompVis/stable-diffusion-v1-4",
        "--train_data_dir=data/SN7_buildings_dataset/train",
        "--output_dir=sd-satellite-model",
        "--resolution=512",
        "--center_crop",
        "--random_flip",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--gradient_checkpointing",
        "--max_train_steps=10000",
        "--learning_rate=1e-05",
        "--max_grad_norm=1",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        "--mixed_precision=fp16",
        "--validation_prompts=Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures",
        "--validation_prompts=Satellite image of Location 15, coordinates 1748E-1247N taken in June 2019, showing urban development and building structures",
        "--validation_prompts=Satellite image of Location 15, coordinates 1204E-1204N taken in December 2020, showing urban development and building structures",
        "--validation_epochs=2",
        "--checkpointing_steps=1000",
        "--seed=42",
        "--report_to=tensorboard"
    ]
    
    return base_args


def main():
    """
    Main function to run satellite imagery training.
    """
    print("🚀 Starting Satellite Imagery Diffusion Model Training")
    print("=" * 60)
    
    # Check if dataset exists
    train_data_dir = "data/SN7_buildings_dataset/train"
    if not os.path.exists(train_data_dir):
        print(f"❌ Error: Training data directory {train_data_dir} not found!")
        print("Please run create_training_dataset.py first to create the dataset.")
        return
    
    # Check if metadata file exists
    metadata_file = os.path.join(train_data_dir, "metadata.jsonl")
    if not os.path.exists(metadata_file):
        print(f"❌ Error: Metadata file {metadata_file} not found!")
        print("Please run create_training_dataset.py first to create the dataset.")
        return
    
    # Count training images
    with open(metadata_file, 'r') as f:
        num_images = sum(1 for line in f)
    
    print(f"📊 Dataset Statistics:")
    print(f"   Training images: {num_images}")
    print(f"   Training data directory: {train_data_dir}")
    
    # Create training arguments
    training_args = create_satellite_training_args()
    
    print(f"⚙️  Training Configuration:")
    print(f"   Model: CompVis/stable-diffusion-v1-4")
    print(f"   Resolution: 512x512")
    print(f"   Batch size: 1 (effective: 4 with gradient accumulation)")
    print(f"   Learning rate: 1e-05")
    print(f"   Max training steps: 10000")
    print(f"   Mixed precision: fp16")
    
    print(f"\n🎯 Validation Prompts:")
    validation_prompts = [
        "Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures",
        "Satellite image of Location 15, coordinates 1748E-1247N taken in June 2019, showing urban development and building structures",
        "Satellite image of Location 15, coordinates 1204E-1204N taken in December 2020, showing urban development and building structures"
    ]
    for i, prompt in enumerate(validation_prompts, 1):
        print(f"   {i}. {prompt}")
    
    print(f"\n📁 Output directory: sd-satellite-model")
    print(f"📊 Logging: TensorBoard")
    
    print(f"\n" + "=" * 60)
    print(f"🚀 Starting training...")
    print(f"=" * 60)
    
    # Set up sys.argv to simulate command line arguments
    sys.argv = ["train_satellite_diffusion.py"] + training_args
    
    # Run the training
    try:
        train_main()
        print(f"\n✅ Training completed successfully!")
        print(f"📁 Model saved to: sd-satellite-model")
        print(f"🎨 You can now use the model for satellite image generation!")
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        print(f"Please check the error messages above and try again.")


if __name__ == "__main__":
    main()

