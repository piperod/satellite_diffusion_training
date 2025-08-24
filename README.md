

# Satellite Diffusion Training

A complete pipeline for training Stable Diffusion models on satellite imagery from the SpaceNet-7 Buildings dataset and generating large datasets of synthetic satellite images.

## 🛰️ Overview

This repository provides everything you need to:
- Convert SpaceNet-7 satellite imagery from .tif to .jpg format
- Create training datasets with descriptive captions
- Train Stable Diffusion models on satellite imagery
- Generate large datasets of synthetic satellite images (4096+ images)

## 📁 Repository Structure

```
satellite_diffusion_training/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── setup.sh                           # Setup script
├── scripts/
│   ├── convert_tif_to_jpg.py          # Convert .tif images to .jpg
│   ├── create_training_dataset.py     # Create training dataset with captions
│   ├── train_satellite_diffusion.py   # Training script
│   ├── inference_satellite.py         # Single image inference
│   ├── generate_bulk_images.py        # Bulk image generation (4096+ images)
│   ├── generate_test_images.py        # Test generation script
│   └── verify_training_setup.py       # Setup verification
├── docs/
│   └── bulk_generation_guide.md       # Bulk generation instructions
├── examples/
│   ├── sample_prompts.txt             # Example prompts for generation
│   └── configs/
│       ├── training_config.json       # Training configuration
│       └── generation_config.json     # Generation configuration
└── data/                              # Data directory (create this)
    ├── SN7_buildings_train/           # Original .tif dataset
    ├── SN7_buildings_train_jpg/       # Converted .jpg images
    └── SN7_buildings_dataset/         # Training dataset with captions
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone the repository
git clone <your-repo-url>
cd satellite_diffusion_training

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate     # On Windows

# Install dependencies
pip install -r requirements.txt

# Run setup script
bash setup.sh
```

### 2. Prepare Your Data

Place your SpaceNet-7 dataset in the `data/` directory:
```
data/
└── SN7_buildings_train/
    └── train/
        ├── L15-1848E-0793N_7394_5018_13/
        │   └── images/
        │       ├── global_monthly_2018_01_mosaic_L15-1848E-0793N_7394_5018_13.tif
        │       └── ...
        └── ...
```

### 3. Convert Images

```bash
python scripts/convert_tif_to_jpg.py
```

### 4. Create Training Dataset

```bash
python scripts/create_training_dataset.py --split
```

### 5. Train the Model

```bash
python scripts/train_satellite_diffusion.py
```

### 6. Generate Images

```bash
# Test generation
python scripts/generate_test_images.py

# Bulk generation (4096 images)
python scripts/generate_bulk_images.py --batch_mode
python generate_batch_images.py
```

## 📊 Dataset Information

### Original Dataset
- **Source**: SpaceNet-7 Buildings dataset
- **Format**: .tif files (4MB each)
- **Resolution**: 1024x1023 pixels
- **Content**: Monthly satellite imagery (2017-2020)
- **Locations**: 60 unique geographic areas

### Converted Dataset
- **Format**: .jpg files (~300KB each)
- **Quality**: 95% JPEG compression
- **Total images**: 1,423
- **Storage saved**: ~85% reduction

### Training Dataset
- **Training images**: 1,278 (90%)
- **Validation images**: 145 (10%)
- **Caption format**: "Satellite image of [Location] taken in [Date], showing urban development and building structures"

## 🎯 Caption Examples

```
"Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures"
"Satellite image of Location 15, coordinates 1748E-1247N taken in June 2019, showing urban development and building structures"
"Satellite image of Location 15, coordinates 1204E-1204N taken in December 2020, showing urban development and building structures"
```

## ⚙️ Training Configuration

### Model
- **Base model**: CompVis/stable-diffusion-v1-4
- **Resolution**: 512x512
- **Mixed precision**: fp16

### Training Parameters
- **Batch size**: 1 (effective: 4 with gradient accumulation)
- **Learning rate**: 1e-05
- **Max steps**: 10,000
- **Gradient checkpointing**: Enabled
- **Validation**: Every 2 epochs

### Hardware Requirements
- **Minimum**: 24GB GPU (with gradient checkpointing)
- **Recommended**: 32GB+ GPU for faster training
- **Memory optimization**: Mixed precision, gradient checkpointing

## 🎨 Image Generation

### Single Image Generation
```bash
python scripts/inference_satellite.py --model_path sd-satellite-model
```

### Bulk Generation (4096+ images)

#### Step 1: Test the Setup
```bash
python scripts/generate_test_images.py
```

#### Step 2: Create Batch Generation Script
```bash
python scripts/generate_bulk_images.py --batch_mode
```

#### Step 3: Run Bulk Generation
```bash
python generate_batch_images.py
```

### Generation Options

#### Basic Generation
```bash
python scripts/generate_bulk_images.py --num_images 4096
```

#### Custom Prompt
```bash
python scripts/generate_bulk_images.py \
  --prompt "Satellite image of Location 15, coordinates 1748E-1247N taken in June 2019, showing urban development and building structures" \
  --num_images 4096
```

#### Different Parameters
```bash
python scripts/generate_bulk_images.py \
  --num_images 4096 \
  --num_inference_steps 50 \
  --guidance_scale 7.5 \
  --start_seed 100 \
  --output_dir "my_generated_images"
```

## 🎲 Seed Management

Each image is generated with a unique seed:
- **Starting seed**: 42 (default)
- **Seed progression**: 42, 43, 44, ..., 42+4095
- **Reproducibility**: Same seed = same image (with same model)

### Custom Seed Range
```bash
python scripts/generate_bulk_images.py --start_seed 1000 --num_images 4096
# This will use seeds: 1000, 1001, 1002, ..., 5095
```

## 📁 Output Structure

### Training Output
```
sd-satellite-model/
├── unet/
├── scheduler/
├── text_encoder/
├── vae/
└── logs/
```

### Generation Output
```
bulk_generated_images/
├── satellite_generated_000001.png
├── satellite_generated_000002.png
├── ...
├── satellite_generated_004096.png
└── generation_metadata.jsonl
```

### Metadata Format
Each line in `generation_metadata.jsonl` contains:
```json
{
  "file_name": "satellite_generated_000001.png",
  "prompt": "Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures",
  "seed": 42,
  "generation_id": 1,
  "num_inference_steps": 50,
  "guidance_scale": 7.5,
  "timestamp": "2024-08-20T00:30:15.123456"
}
```

## ⚙️ Performance Optimization

### Memory Management
- **Batch processing**: 100 images per batch
- **GPU memory clearing**: Automatic after each batch
- **Mixed precision**: FP16 for faster generation

### Speed Optimization
- **Inference steps**: 50 (default), reduce for speed
- **Guidance scale**: 7.5 (default), lower for speed
- **Batch size**: Adjust based on GPU memory

### Estimated Times
- **4096 images**: ~4-8 hours (depending on GPU)
- **1000 images**: ~1-2 hours
- **100 images**: ~10-20 minutes

## 📈 Monitoring

### Training Progress
```bash
tensorboard --logdir sd-satellite-model/logs
```

### Setup Verification
```bash
python scripts/verify_training_setup.py
```

### Progress Tracking
- **Progress bar**: Shows current generation progress
- **Batch updates**: Displays batch completion status
- **Time estimates**: Approximate time remaining

## 🎯 Use Cases

The trained model can be used for:

1. **Satellite Image Generation**: Generate realistic satellite imagery
2. **Urban Development Simulation**: Create synthetic urban development scenarios
3. **Data Augmentation**: Generate additional training data for computer vision tasks
4. **Temporal Analysis**: Generate satellite images for different time periods
5. **Geographic Variation**: Generate images for different locations
6. **Dataset Augmentation**: Generate additional training data for computer vision models
7. **Model Evaluation**: Create test sets for evaluating model performance
8. **Research Studies**: Generate controlled datasets for research

## 🔧 Advanced Usage

### Custom Training Parameters
Modify `scripts/train_satellite_diffusion.py` to adjust:
- Learning rate
- Batch size
- Training steps
- Validation frequency

### LoRA Training
For faster training with less memory:
```bash
cd diffusers/examples/text_to_image
accelerate launch --mixed_precision="fp16" train_text_to_image_lora.py \
  --pretrained_model_name_or_path=CompVis/stable-diffusion-v1-4 \
  --train_data_dir=../../data/SN7_buildings_dataset/train \
  --resolution=512 --random_flip \
  --train_batch_size=1 \
  --num_train_epochs=100 \
  --learning_rate=1e-04 \
  --output_dir=../../sd-satellite-model-lora
```

### Multiple Prompts
Create a script to generate from multiple prompts:

```python
prompts = [
    "Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures",
    "Satellite image of Location 15, coordinates 1748E-1247N taken in June 2019, showing urban development and building structures",
    "Satellite image of Location 15, coordinates 1204E-1204N taken in December 2020, showing urban development and building structures"
]

for i, prompt in enumerate(prompts):
    os.system(f'python scripts/generate_bulk_images.py --prompt "{prompt}" --num_images 1000 --output_dir "prompt_{i+1}_images"')
```

### Custom Model Loading
Modify the script to load your trained model:

```python
# In generate_bulk_images.py, change:
pipeline = StableDiffusionPipeline.from_pretrained(
    "sd-satellite-model",  # Your trained model
    torch_dtype=torch.float16
)
```

## 🛠️ Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch size or enable gradient checkpointing
2. **Slow Training**: Use mixed precision and ensure GPU is properly configured
3. **Poor Quality**: Increase training steps or adjust learning rate
4. **Dataset Issues**: Verify metadata.jsonl format and image paths

### Memory Issues
```bash
# Reduce batch size
python scripts/generate_bulk_images.py --batch_mode  # Creates memory-efficient script

# Or reduce inference steps
python scripts/generate_bulk_images.py --num_inference_steps 30
```

### Slow Generation
```bash
# Reduce quality for speed
python scripts/generate_bulk_images.py --num_inference_steps 20 --guidance_scale 5.0
```

### Model Loading Issues
```bash
# Check model path
ls -la sd-satellite-model/

# Use base model for testing
python scripts/generate_test_images.py
```

### Performance Tips

1. **Use SSD storage** for faster data loading
2. **Enable xFormers** for memory-efficient attention
3. **Use gradient accumulation** for larger effective batch sizes
4. **Monitor GPU utilization** to optimize resource usage

## 📊 Quality Control

### Image Quality
- **Resolution**: 512x512 pixels
- **Format**: PNG (lossless)
- **Color space**: RGB

### Consistency
- **Same prompt**: All images use identical prompt
- **Different seeds**: Ensures variety in generation
- **Metadata tracking**: Complete generation history

## 🎨 Customization

### Different Prompts
Experiment with various satellite imagery prompts:
- Different locations
- Different time periods
- Different urban development stages
- Different weather conditions

### Generation Parameters
Adjust for different effects:
- **Higher guidance_scale**: More prompt adherence
- **More inference_steps**: Higher quality, slower generation
- **Different seeds**: Different random variations

## 📚 Next Steps

After generating your images:

1. **Quality Assessment**: Review generated images for quality
2. **Dataset Creation**: Organize images into training/validation sets
3. **Model Evaluation**: Use generated images to evaluate model performance
4. **Further Training**: Use generated images for additional model training

## 🤝 Contributing

Feel free to contribute improvements to the training pipeline, add new features, or report issues.

## 📄 License

This project follows the same license as the original diffusers library (Apache 2.0).

## 🙏 Acknowledgments

- [SpaceNet-7 Dataset](https://spacenet.ai/spacenet-7/) for the satellite imagery
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers) for the training framework
- [Stable Diffusion](https://github.com/CompVis/stable-diffusion) for the base model

