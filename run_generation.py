#!/usr/bin/env python3
"""Load .env file and run synthetic generation with proper environment setup."""

import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv


def main():
    # Get project directory
    project_dir = Path(__file__).parent
    env_file = project_dir / ".env"

    # Load environment variables from .env
    if not env_file.exists():
        print(f"Error: .env file not found at {env_file}")
        print("Please create .env with your API keys")
        sys.exit(1)

    print(f"Loading environment from {env_file}")
    load_dotenv(env_file)

    # Verify at least one API key is set
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    cerebras_key = os.getenv("CEREBRAS_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not groq_key and not cerebras_key and not gemini_key:
        print("Error: No API keys found in .env file")
        print("Please set at least one of:")
        print("  GROQ_API_KEY")
        print("  CEREBRAS_API_KEY")
        print("  GEMINI_API_KEY")
        sys.exit(1)

    print("✓ API keys loaded successfully")
    if groq_key:
        print("  ✓ GROQ_API_KEY is set")
    if cerebras_key:
        print("  ✓ CEREBRAS_API_KEY is set")
    if gemini_key:
        print("  ✓ GEMINI_API_KEY is set")
    print()

    # Get number of samples from command line or use default
    samples = sys.argv[1] if len(sys.argv) > 1 else "100"

    print(f"Starting synthetic conversation generation...")
    print(f"  Samples: {samples}")
    print(f"  Providers: groq,cerebras,gemini")
    print()

    # Run the generation script
    cmd = [
        sys.executable,
        str(project_dir / "scripts" / "generate_synthetic.py"),
        "--samples",
        samples,
        "--providers",
        "groq,cerebras,gemini",
    ]

    result = subprocess.run(cmd, cwd=project_dir)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
