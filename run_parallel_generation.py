#!/usr/bin/env python3
"""Load .env and run parallel synthetic generation."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env file
env_file = Path(__file__).parent / ".env"
if env_file.exists():
    load_dotenv(env_file)
    print(f"Loaded environment from {env_file}")
else:
    print(f"Warning: .env file not found at {env_file}")

# Verify API keys
groq_key = os.getenv("GROQ_API_KEY", "").strip()
cerebras_key = os.getenv("CEREBRAS_API_KEY", "").strip()
gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

if not groq_key and not cerebras_key and not gemini_key:
    print(
        "Error: No API keys found. Please set GROQ_API_KEY, CEREBRAS_API_KEY, or GEMINI_API_KEY"
    )
    sys.exit(1)

print("✓ API keys loaded:")
if groq_key:
    print(f"  ✓ GROQ_API_KEY: {groq_key[:10]}...")
if cerebras_key:
    print(f"  ✓ CEREBRAS_API_KEY: {cerebras_key[:10]}...")
if gemini_key:
    print(f"  ✓ GEMINI_API_KEY: {gemini_key[:10]}...")
print()

# Import and run the parallel generation script
from scripts.generate_synthetic_parallel import main

if __name__ == "__main__":
    main()
