#!/usr/bin/env python3
"""
Inference script for the trained satellite imagery diffusion model.
"""

import os
import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


def load_model(model_path):
    """
    Load the trained model.
    """
    print(f"Loading model from: {model_path}")

    model_path = str(model_path)
    model_index_path = os.path.join(model_path, "model_index.json")

    # Prefer loading a full Diffusers pipeline if available
    if os.path.exists(model_index_path):
        print("Loading full model (Diffusers pipeline)...")
        pipeline = StableDiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16
        )
    else:
        # Otherwise, treat as checkpoint containing just UNet weights
        print("Loading base pipeline and applying UNet checkpoint...")
        pipeline = StableDiffusionPipeline.from_pretrained(
            "CompVis/stable-diffusion-v1-4",
            torch_dtype=torch.float16
        )

        # Try safetensors first, then bin
        unet_safetensors = os.path.join(model_path, "unet", "diffusion_pytorch_model.safetensors")
        unet_bin = os.path.join(model_path, "unet", "diffusion_pytorch_model.bin")

        if os.path.exists(unet_safetensors):
            try:
                from safetensors.torch import load_file as load_safetensors
                state_dict = load_safetensors(unet_safetensors)
                pipeline.unet.load_state_dict(state_dict)
                print("Loaded UNet weights from .safetensors")
            except Exception as e:
                raise RuntimeError(f"Failed to load UNet safetensors: {e}")
        elif os.path.exists(unet_bin):
            pipeline.unet.load_state_dict(torch.load(unet_bin, map_location="cpu"))
            print("Loaded UNet weights from .bin")
        else:
            raise FileNotFoundError(
                "Could not find UNet weights. Expected one of: "
                f"{unet_safetensors} or {unet_bin}"
            )
    
    return pipeline


def _sanitize_filename(name: str) -> str:
    """
    Convert an arbitrary prompt/name into a filesystem-safe filename.
    """
    # Keep alphanumerics, spaces, dashes and underscores; replace others with underscore
    safe = []
    for ch in name:
        if ch.isalnum() or ch in [" ", "-", "_"]:
            safe.append(ch)
        else:
            safe.append("_")
    sanitized = "".join(safe).strip()
    # Collapse consecutive spaces/underscores
    while "  " in sanitized:
        sanitized = sanitized.replace("  ", " ")
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    return sanitized if sanitized else "image"


def generate_satellite_images(pipeline, prompts, output_dir="generated_images"):
    """
    Generate satellite images from prompts.
    """
    # Move to GPU
    pipeline = pipeline.to("cuda")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Generating images...")
    print(f"Output directory: {output_dir}")
    
    seen_names = {}
    for i, prompt in enumerate(prompts):
        print(f"\nGenerating image {i+1}/{len(prompts)}")
        print(f"Prompt: {prompt}")

        # Generate image
        with torch.autocast("cuda"):
            image = pipeline(
                prompt,
                num_inference_steps=50,
                guidance_scale=7.5,
                generator=torch.Generator(device="cuda").manual_seed(42 + i)
            ).images[0]

        # Determine safe filename from prompt
        base_name = _sanitize_filename(prompt)
        # Ensure uniqueness if duplicate prompts
        count = seen_names.get(base_name, 0)
        seen_names[base_name] = count + 1
        filename = base_name if count == 0 else f"{base_name}_{count+1}"
        filename = f"{filename}.png"

        filepath = os.path.join(output_dir, filename)
        image.save(filepath)
        print(f"Saved: {filepath}")


def _list_image_files(directory: str):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    paths = []
    for root, _, files in os.walk(directory):
        for f in files:
            if Path(f).suffix.lower() in exts:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def build_prompts_from_dataset(train_data_dir: str = None, test_data_dir: str = None):
    """
    Build prompts from image filenames in the training and test directories.
    Returns a dict with optional keys 'train' and 'test' mapping to lists of prompts.
    """
    result = {}
    if train_data_dir and os.path.exists(train_data_dir):
        files = _list_image_files(train_data_dir)
        result["train"] = [Path(p).stem for p in files]
    if test_data_dir and os.path.exists(test_data_dir):
        files = _list_image_files(test_data_dir)
        result["test"] = [Path(p).stem for p in files]
    return result


def main():
    parser = argparse.ArgumentParser(description='Generate satellite images with trained model')
    parser.add_argument('--model_path', type=str, default='sd-satellite-model',
                        help='Path to the trained model')
    parser.add_argument('--output_dir', type=str, default='generated_images',
                        help='Output directory for generated images')
    parser.add_argument('--num_images', type=int, default=5,
                        help='Number of images to generate')
    parser.add_argument('--train_data_dir', type=str, default='data/SN7_buildings_dataset/train',
                        help='Path to training images directory (to derive prompts from filenames)')
    parser.add_argument('--test_data_dir', type=str, default='data/SN7_buildings_dataset/test',
                        help='Path to test images directory (to derive prompts from filenames)')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"❌ Error: Model path {args.model_path} does not exist!")
        print("Please train the model first using train_satellite_diffusion.py")
        return
    
    # Build prompts from dataset names if available; otherwise use sample prompts
    dataset_prompts = build_prompts_from_dataset(args.train_data_dir, args.test_data_dir)

    if dataset_prompts:
        print("🛰️  Satellite Image Generation from dataset filenames")
        print("=" * 50)
        print(f"Model: {args.model_path}")
        for split in ["train", "test"]:
            if split in dataset_prompts:
                print(f"{split} prompts: {len(dataset_prompts[split])}")
        print(f"Output directory: {args.output_dir}")
    else:
        sample_prompts = [
            "Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures",
            "Satellite image of Location 15, coordinates 1748E-1247N taken in June 2019, showing urban development and building structures",
            "Satellite image of Location 15, coordinates 1204E-1204N taken in December 2020, showing urban development and building structures",
            "Satellite image of Location 15, coordinates 1015E-1062N taken in March 2019, showing urban development and building structures",
            "Satellite image of Location 15, coordinates 0577E-1243N taken in August 2020, showing urban development and building structures"
        ]
        prompts = sample_prompts[:args.num_images]
        print("🛰️  Satellite Image Generation (sample prompts)")
        print("=" * 50)
        print(f"Model: {args.model_path}")
        print(f"Number of images: {len(prompts)}")
        print(f"Output directory: {args.output_dir}")
    
    try:
        # Load model
        pipeline = load_model(args.model_path)

        # Generate images
        if dataset_prompts:
            # Train split
            if "train" in dataset_prompts and dataset_prompts["train"]:
                out_dir = os.path.join(args.output_dir, "train")
                generate_satellite_images(pipeline, dataset_prompts["train"], out_dir)
            # Test split
            if "test" in dataset_prompts and dataset_prompts["test"]:
                out_dir = os.path.join(args.output_dir, "test")
                generate_satellite_images(pipeline, dataset_prompts["test"], out_dir)
        else:
            generate_satellite_images(pipeline, prompts, args.output_dir)
        
        print(f"\n✅ Generation completed!")
        print(f"📁 Images saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"\n❌ Generation failed with error: {e}")
        print(f"Please check the error messages above.")


if __name__ == "__main__":
    main()

