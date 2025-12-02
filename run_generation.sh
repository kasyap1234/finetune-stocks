#!/bin/bash

# Load environment variables from .env file
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | grep -v '^$' | xargs)
else
    echo "Error: .env file not found"
    echo "Please create .env with your API keys:"
    echo "  GROQ_API_KEY=..."
    echo "  CEREBRAS_API_KEY=..."
    echo "  GEMINI_API_KEY=..."
    exit 1
fi

# Verify at least one API key is set
if [ -z "$GROQ_API_KEY" ] && [ -z "$CEREBRAS_API_KEY" ] && [ -z "$GEMINI_API_KEY" ]; then
    echo "Error: No API keys found in .env file"
    echo "Please set at least one of:"
    echo "  GROQ_API_KEY"
    echo "  CEREBRAS_API_KEY"
    echo "  GEMINI_API_KEY"
    exit 1
fi

# Run the synthetic generation script
echo "Generating synthetic conversations..."
echo "Samples: $1"
echo "Providers: groq,cerebras,gemini"
echo ""

/usr/bin/python3 scripts/generate_synthetic.py --samples "${1:-100}" --providers groq,cerebras,gemini
