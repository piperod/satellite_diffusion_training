#!/usr/bin/env python3
"""
Script to generate 4096 images from the same prompt with different seeds.
Useful for creating large datasets of generated satellite imagery.
"""

import torch
from diffusers import StableDiffusionPipeline
import argparse
import os
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime


def generate_bulk_images(pipeline, prompt, num_images=4096, output_dir="bulk_generated_images", 
                        num_inference_steps=50, guidance_scale=7.5, start_seed=42):
    """
    Generate multiple images from the same prompt with different seeds.
    
    Args:
        pipeline: Stable Diffusion pipeline
        prompt (str): The prompt to generate images from
        num_images (int): Number of images to generate
        output_dir (str): Output directory for generated images
        num_inference_steps (int): Number of denoising steps
        guidance_scale (float): Guidance scale for classifier-free guidance
        start_seed (int): Starting seed for generation
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create metadata file to track generated images
    metadata_file = os.path.join(output_dir, "generation_metadata.jsonl")
    
    print(f"🛰️  Generating {num_images} satellite images")
    print(f"📝 Prompt: {prompt}")
    print(f"📁 Output directory: {output_dir}")
    print(f"🎲 Starting seed: {start_seed}")
    print(f"⚙️  Inference steps: {num_inference_steps}")
    print(f"🎯 Guidance scale: {guidance_scale}")
    
    # Move pipeline to GPU
    pipeline = pipeline.to("cuda")
    
    # Generate images with progress bar
    for i in tqdm(range(num_images), desc="Generating images"):
        # Set seed for this generation
        seed = start_seed + i
        generator = torch.Generator(device="cuda").manual_seed(seed)
        
        # Generate image
        with torch.autocast("cuda"):
            image = pipeline(
                prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator
            ).images[0]
        
        # Save image
        filename = f"satellite_generated_{i+1:06d}.png"
        filepath = os.path.join(output_dir, filename)
        image.save(filepath)
        
        # Save metadata
        metadata = {
            "file_name": filename,
            "prompt": prompt,
            "seed": seed,
            "generation_id": i + 1,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(metadata_file, "a") as f:
            f.write(json.dumps(metadata) + "\n")
    
    print(f"\n✅ Generation completed!")
    print(f"📊 Total images generated: {num_images}")
    print(f"📁 Images saved to: {output_dir}")
    print(f"📄 Metadata saved to: {metadata_file}")


def load_model(model_path):
    """
    Load the trained model.
    """
    print(f"Loading model from: {model_path}")
    
    # Check if it's a checkpoint or full model
    if os.path.exists(os.path.join(model_path, "unet")):
        # Load from checkpoint
        print("Loading from checkpoint...")
        pipeline = StableDiffusionPipeline.from_pretrained(
            "CompVis/stable-diffusion-v1-4",
            torch_dtype=torch.float16
        )
        pipeline.unet.load_state_dict(
            torch.load(os.path.join(model_path, "unet", "diffusion_pytorch_model.bin"))
        )
    else:
        # Load full model
        print("Loading full model...")
        pipeline = StableDiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16
        )
    
    return pipeline


def create_batch_generation_script(prompt, num_images=4096, output_dir="bulk_generated_images"):
    """
    Create a batch script for generating images in smaller batches to avoid memory issues.
    """
    batch_size = 100  # Generate 100 images at a time
    num_batches = (num_images + batch_size - 1) // batch_size
    
    script_content = f"""#!/usr/bin/env python3
# Batch generation script for {num_images} images
# Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

import torch
from diffusers import StableDiffusionPipeline
import os
from tqdm import tqdm
import json
from datetime import datetime

def generate_batch(pipeline, prompt, start_idx, batch_size, output_dir, start_seed=42):
    \"\"\"Generate a batch of images.\"\"\"
    pipeline = pipeline.to("cuda")
    
    for i in range(batch_size):
        if start_idx + i >= {num_images}:
            break
            
        seed = start_seed + start_idx + i
        generator = torch.Generator(device="cuda").manual_seed(seed)
        
        with torch.autocast("cuda"):
            image = pipeline(
                "{prompt}",
                num_inference_steps=50,
                guidance_scale=7.5,
                generator=generator
            ).images[0]
        
        filename = f"satellite_generated_{{start_idx + i + 1:06d}}.png"
        filepath = os.path.join(output_dir, filename)
        image.save(filepath)
        
        # Save metadata
        metadata = {{
            "file_name": filename,
            "prompt": "{prompt}",
            "seed": seed,
            "generation_id": start_idx + i + 1,
            "batch": start_idx // {batch_size} + 1
        }}
        
        with open(os.path.join(output_dir, "generation_metadata.jsonl"), "a") as f:
            f.write(json.dumps(metadata) + "\\n")

def main():
    # Load model
    model_path = "sd-satellite-model"
    pipeline = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16)
    
    # Create output directory
    os.makedirs("{output_dir}", exist_ok=True)
    
    print(f"Generating {num_images} images in {num_batches} batches...")
    
    for batch in range({num_batches}):
        start_idx = batch * {batch_size}
        print(f"\\nProcessing batch {{batch + 1}}/{{num_batches}} (images {{start_idx + 1}}-{{min(start_idx + {batch_size}, {num_images})}})")
        generate_batch(pipeline, "{prompt}", start_idx, {batch_size}, "{output_dir}")
        
        # Clear GPU memory
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
"""
    
    script_path = "generate_batch_images.py"
    with open(script_path, "w") as f:
        f.write(script_content)
    
    print(f"📜 Batch generation script created: {script_path}")
    print(f"💡 Run with: python {script_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate bulk satellite images from a prompt')
    parser.add_argument('--model_path', type=str, default='sd-satellite-model',
                        help='Path to the trained model')
    parser.add_argument('--prompt', type=str, 
                        default='Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures',
                        help='Prompt to generate images from')
    parser.add_argument('--num_images', type=int, default=4096,
                        help='Number of images to generate')
    parser.add_argument('--output_dir', type=str, default='bulk_generated_images',
                        help='Output directory for generated images')
    parser.add_argument('--num_inference_steps', type=int, default=50,
                        help='Number of inference steps')
    parser.add_argument('--guidance_scale', type=float, default=7.5,
                        help='Guidance scale for classifier-free guidance')
    parser.add_argument('--start_seed', type=int, default=42,
                        help='Starting seed for generation')
    parser.add_argument('--batch_mode', action='store_true',
                        help='Create a batch generation script instead of running generation')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"❌ Error: Model path {args.model_path} does not exist!")
        print("Please train the model first using train_satellite_diffusion.py")
        return
    
    if args.batch_mode:
        # Create batch generation script
        create_batch_generation_script(args.prompt, args.num_images, args.output_dir)
    else:
        # Generate images directly
        try:
            # Load model
            pipeline = load_model(args.model_path)
            
            # Generate images
            generate_bulk_images(
                pipeline=pipeline,
                prompt=args.prompt,
                num_images=args.num_images,
                output_dir=args.output_dir,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                start_seed=args.start_seed
            )
            
        except Exception as e:
            print(f"\n❌ Generation failed with error: {e}")
            print(f"Try using --batch_mode for memory-efficient generation")


if __name__ == "__main__":
    main()

