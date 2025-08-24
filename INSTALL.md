

# Installation Guide

## Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended)
- At least 24GB GPU memory for training
- Git

## Quick Installation

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd satellite_diffusion_training
```

### 2. Run Setup Script
```bash
bash setup.sh
```

This script will:
- Create a virtual environment
- Install PyTorch with CUDA support
- Install all required dependencies
- Clone the diffusers repository
- Set up example configurations

### 3. Activate Virtual Environment
```bash
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate     # On Windows
```

## Manual Installation

If you prefer to install manually:

### 1. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate     # On Windows
```

### 2. Install PyTorch
```bash
# With CUDA support
pip install torch>=2.1.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CPU only
pip install torch>=2.1.0 torchvision torchaudio
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Clone Diffusers
```bash
git clone https://github.com/huggingface/diffusers.git
cd diffusers
pip install -e .
cd ..
```

### 5. Install Training Dependencies
```bash
cd diffusers/examples/text_to_image
pip install -r requirements.txt
cd ../../..
```

## Verification

Run the verification script to check your setup:
```bash
python scripts/verify_training_setup.py
```

## Troubleshooting

### CUDA Issues
- Make sure you have CUDA drivers installed
- Check CUDA version compatibility with PyTorch
- Verify GPU memory availability

### Memory Issues
- Reduce batch size in training scripts
- Enable gradient checkpointing
- Use mixed precision training

### Import Errors
- Make sure virtual environment is activated
- Check that all dependencies are installed
- Verify Python version compatibility

## Next Steps

After installation:
1. Place your SpaceNet-7 dataset in the `data/` directory
2. Follow the instructions in [README.md](README.md)

