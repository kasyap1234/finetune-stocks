#!/bin/bash

# Quick start script for ERNIE Indian Stock Market Fine-tuning
# This script automates the entire pipeline

set -e

echo "=========================================="
echo "ERNIE Indian Stock Fine-tuning - Quick Start"
echo "=========================================="
echo

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python 3 is not installed${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Python found: $(python3 --version)${NC}"
echo

# Step 1: Install dependencies
echo -e "${YELLOW}Step 1: Installing dependencies...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

source venv/bin/activate
pip install -r requirements.txt
echo -e "${GREEN}✓ Dependencies installed${NC}"
echo

# Step 2: Fetch fundamentals
echo -e "${YELLOW}Step 2: Fetching Nifty 50 fundamentals...${NC}"
echo "This will take 2-3 minutes..."
python3 scripts/fetch_fundamentals.py
echo

# Step 3: Generate conversations
echo -e "${YELLOW}Step 3: Generating conversations dataset...${NC}"
python3 scripts/generate_conversations.py
echo

# Step 4: Ask if user wants to start training
echo -e "${YELLOW}Step 4: Ready for fine-tuning!${NC}"
echo

read -p "Do you want to start fine-tuning now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${YELLOW}Starting fine-tuning...${NC}"
    echo "This will take 8-12 hours depending on your GPU"
    echo
    python3 scripts/finetune.py
else
    echo -e "${GREEN}To start fine-tuning later, run:${NC}"
    echo "  python3 scripts/finetune.py"
    echo
fi

echo -e "${GREEN}✓ Quick start completed!${NC}"
echo

# Step 5: Information about inference
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo
echo "After fine-tuning completes:"
echo
echo "1. Test with a single prompt:"
echo "   python3 scripts/inference.py --prompt \"Analyze TCS stock\""
echo
echo "2. Start interactive chat:"
echo "   python3 scripts/inference.py"
echo
echo "3. Use the fine-tuned model in your code:"
echo "   from unsloth import FastLanguageModel"
echo "   model, tokenizer = FastLanguageModel.from_pretrained("
echo "       model_name='outputs/ernie-indian-stocks/merged_16bit',"
echo "       load_in_4bit=True"
echo "   )"
echo
echo "=========================================="

