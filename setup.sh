#!/bin/bash

# Satellite Diffusion Training Setup Script
# This script sets up the environment and downloads necessary components

set -e  # Exit on any error

echo "🚀 Setting up Satellite Diffusion Training Environment"
echo "=================================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
print_status "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
print_status "Found Python $PYTHON_VERSION"

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    print_error "pip3 is not installed. Please install pip first."
    exit 1
fi

# Check if CUDA is available
print_status "Checking CUDA availability..."
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi --query-gpu=cuda_version --format=csv,noheader,nounits | head -1)
    print_status "Found CUDA $CUDA_VERSION"
else
    print_warning "CUDA not found. Training will be slower on CPU."
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    python3 -m venv venv
    print_status "Virtual environment created successfully."
else
    print_status "Virtual environment already exists."
fi

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
print_status "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA support
print_status "Installing PyTorch with CUDA support..."
if command -v nvidia-smi &> /dev/null; then
    pip install torch>=2.1.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
else
    pip install torch>=2.1.0 torchvision torchaudio
fi

# Install other requirements
print_status "Installing other dependencies..."
pip install -r requirements.txt

# Create data directory
print_status "Creating data directory..."
mkdir -p data

# Clone diffusers repository if not exists
if [ ! -d "diffusers" ]; then
    print_status "Cloning diffusers repository..."
    git clone https://github.com/huggingface/diffusers.git
    cd diffusers
    pip install -e .
    cd ..
else
    print_status "Diffusers repository already exists."
fi

# Install diffusers training dependencies
if [ -d "diffusers/examples/text_to_image" ]; then
    print_status "Installing diffusers training dependencies..."
    cd diffusers/examples/text_to_image
    pip install -r requirements.txt
    cd ../../..
else
    print_warning "Diffusers examples not found. Training dependencies may need manual installation."
fi

# Create example files
print_status "Creating example files..."

# Sample prompts
cat > examples/sample_prompts.txt << 'EOF'
# Sample prompts for satellite image generation

# Location 1 - January 2018
Satellite image of Location 15, coordinates 1848E-0793N taken in January 2018, showing urban development and building structures

# Location 2 - June 2019
Satellite image of Location 15, coordinates 1748E-1247N taken in June 2019, showing urban development and building structures

# Location 3 - December 2020
Satellite image of Location 15, coordinates 1204E-1204N taken in December 2020, showing urban development and building structures

# Location 4 - March 2019
Satellite image of Location 15, coordinates 1015E-1062N taken in March 2019, showing urban development and building structures

# Location 5 - August 2020
Satellite image of Location 15, coordinates 0577E-1243N taken in August 2020, showing urban development and building structures
EOF

# Training configuration
cat > examples/configs/training_config.json << 'EOF'
{
  "model_name": "CompVis/stable-diffusion-v1-4",
  "resolution": 512,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 4,
  "max_train_steps": 10000,
  "learning_rate": 1e-05,
  "mixed_precision": "fp16",
  "gradient_checkpointing": true,
  "validation_epochs": 2,
  "checkpointing_steps": 1000
}
EOF

# Generation configuration
cat > examples/configs/generation_config.json << 'EOF'
{
  "num_inference_steps": 50,
  "guidance_scale": 7.5,
  "num_images": 4096,
  "output_dir": "bulk_generated_images",
  "start_seed": 42
}
EOF

# Make scripts executable
print_status "Making scripts executable..."
chmod +x scripts/*.py

print_status "Setup completed successfully!"
echo ""
echo "🎉 Environment is ready for satellite diffusion training!"
echo ""
echo "📋 Next steps:"
echo "1. Place your SpaceNet-7 dataset in the data/ directory"
echo "2. Run: python scripts/convert_tif_to_jpg.py"
echo "3. Run: python scripts/create_training_dataset.py --split"
echo "4. Run: python scripts/train_satellite_diffusion.py"
echo ""
echo "📚 For detailed instructions, see README.md"
echo "🔧 For troubleshooting, see docs/troubleshooting.md"
