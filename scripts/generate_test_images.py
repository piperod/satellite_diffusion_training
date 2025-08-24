#!/usr/bin/env python3
"""
Test script to generate a small batch of images to verify the setup works.
"""

import torch
from diffusers import StableDiffusionPipeline
import os
from tqdm import tqdm


def generate_test_images(prompt, num_images=10, output_dir="test_generated_images"):
    """
    Generate a small test batch of images.
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"🧪 Generating {num_images} test images")
    print(f"📝 Prompt: {prompt}")
    print(f"📁 Output directory: {output_dir}")
    
    # Load model (use base model for testing)
    print("Loading Stable Diffusion model...")
    pipeline = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16
    )
    
    # Move to GPU
    pipeline = pipeline.to("cuda")
    
    # Generate test images
    for i in tqdm(range(num_images), desc="Generating test images"):
        # Set seed for reproducible results
        generator = torch.Generator(device="cuda").manual_seed(42 + i)
        
        # Generate image
        with torch.autocast("cuda"):
            image = pipeline(
                prompt,
                num_inference_steps=30,  # Fewer steps for faster testing
                guidance_scale=7.5,
                generator=generator
            ).images[0]
        
        # Save image
        filename = f"test_satellite_{i+1:02d}.png"
        filepath = os.path.join(output_dir, filename)
        image.save(filepath)
        print(f"Saved: {filepath}")
    
    print(f"\n✅ Test generation completed!")
    print(f"📊 Generated {num_images} test images")
    print(f"📁 Check the images in: {output_dir}")


def main():
    # Test prompt for satellite imagery
    test_prompt = "Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures"
    
    print("🧪 Satellite Image Generation Test")
    print("=" * 50)
    
    try:
        generate_test_images(test_prompt, num_images=5)
        print("\n🎉 Test successful! You can now run the full generation.")
        print("💡 Next steps:")
        print("   python generate_bulk_images.py --batch_mode  # Create batch script")
        print("   python generate_batch_images.py              # Run batch generation")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        print("Please check your setup and try again.")


if __name__ == "__main__":
    main()

