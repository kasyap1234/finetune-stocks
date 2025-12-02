#!/bin/bash

# Setup script for ERNIE Indian Stock Fine-tuning - API Keys & Environment

echo "=========================================="
echo "ERNIE Fine-tuning Environment Setup"
echo "=========================================="
echo

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check if .env file already exists
if [ -f .env ]; then
    echo -e "${YELLOW}⚠ .env file already exists${NC}"
    read -p "Do you want to overwrite it? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Skipping .env creation"
        exit 0
    fi
fi

# Create .env file
echo -e "${BLUE}Setting up environment variables...${NC}"
echo

# Groq API Key
echo -e "${YELLOW}1. Groq API Key (Recommended - Free & Fast)${NC}"
echo "   Sign up: https://console.groq.com"
read -p "Enter your Groq API key (or press Enter to skip): " GROQ_KEY
echo

# Cerebras API Key
echo -e "${YELLOW}2. Cerebras API Key${NC}"
echo "   Sign up: https://www.cerebras.ai"
read -p "Enter your Cerebras API key (or press Enter to skip): " CEREBRAS_KEY
echo

# Gemini API Key
echo -e "${YELLOW}3. Google Gemini API Key${NC}"
echo "   Get key: https://aistudio.google.com/apikey"
read -p "Enter your Gemini API key (or press Enter to skip): " GEMINI_KEY
echo

# Create .env file with provided keys
cat > .env << EOF
# ERNIE Indian Stock Market Fine-tuning - API Configuration
# Generated on $(date)

# Provider APIs for synthetic data generation
GROQ_API_KEY=${GROQ_KEY}
CEREBRAS_API_KEY=${CEREBRAS_KEY}
GEMINI_API_KEY=${GEMINI_KEY}

# Model Configuration (optional)
# WANDB_API_KEY=  # For weights & biases integration (optional)

# Hardware
DEVICE=cuda
MIXED_PRECISION=auto
EOF

echo -e "${GREEN}✓ .env file created${NC}"
echo

# Validate at least one key is set
if [ -z "$GROQ_KEY" ] && [ -z "$CEREBRAS_KEY" ] && [ -z "$GEMINI_KEY" ]; then
    echo -e "${RED}✗ Error: At least one API key is required!${NC}"
    echo "Please set at least one of the following environment variables:"
    echo "  - GROQ_API_KEY"
    echo "  - CEREBRAS_API_KEY"
    echo "  - GEMINI_API_KEY"
    exit 1
fi

echo -e "${YELLOW}Active providers:${NC}"
[ ! -z "$GROQ_KEY" ] && echo "  ✓ Groq"
[ ! -z "$CEREBRAS_KEY" ] && echo "  ✓ Cerebras"
[ ! -z "$GEMINI_KEY" ] && echo "  ✓ Gemini"
echo

# Source the .env file
source .env

# Verify Python and dependencies
echo -e "${YELLOW}Checking Python environment...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ Python 3 not found${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Python $(python3 --version)${NC}"
echo

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate venv
source venv/bin/activate
echo -e "${GREEN}✓ Virtual environment activated${NC}"
echo

echo "=========================================="
echo -e "${GREEN}✓ Setup Complete!${NC}"
echo "=========================================="
echo
echo "Next steps:"
echo "1. Install dependencies:"
echo "   pip install -r ../requirements.txt"
echo
echo "2. Fetch stock fundamentals:"
echo "   python3 scripts/fetch_fundamentals.py"
echo
echo "3. Generate conversations:"
echo "   python3 scripts/generate_conversations.py"
echo
echo "4. Generate synthetic data:"
echo "   python3 scripts/generate_synthetic.py --samples 500"
echo
echo "5. Filter and validate:"
echo "   python3 scripts/quality_filter.py"
echo
echo "6. Prepare dataset for fine-tuning:"
echo "   python3 scripts/prepare_dataset.py"
echo
echo "For more details, see DATASET_PREPARATION.md"
echo "=========================================="

