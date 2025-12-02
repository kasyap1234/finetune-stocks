#!/usr/bin/env python3
"""Test script to verify unsloth import and dependencies."""

import sys

print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")

try:
    import unsloth

    print(f"Unsloth imported successfully")
    if hasattr(unsloth, "__version__"):
        print(f"Unsloth version: {unsloth.__version__}")
except ImportError as e:
    print(f"Failed to import unsloth: {e}")

try:
    import torch

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
except ImportError as e:
    print(f"Failed to import torch: {e}")

try:
    from transformers import AutoTokenizer

    print("Transformers imported successfully")
except ImportError as e:
    print(f"Failed to import transformers: {e}")

try:
    from datasets import Dataset

    print("Datasets imported successfully")
except ImportError as e:
    print(f"Failed to import datasets: {e}")

try:
    from trl import SFTTrainer

    print("TRL imported successfully")
except ImportError as e:
    print(f"Failed to import trl: {e}")

print("\nAll imports test complete.")
