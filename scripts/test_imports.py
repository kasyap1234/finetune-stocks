#!/usr/bin/env python3
"""
Test script to diagnose import and loading issues for fine-tuning.
Run with: python3 scripts/test_imports.py
"""

import os
import sys

# Force unbuffered output
os.environ["PYTHONUNBUFFERED"] = "1"


def log(msg):
    print(msg, flush=True)


log("=" * 60)
log("Fine-tuning Import Diagnostics")
log("=" * 60)

log("\n[1/8] Basic Python info...")
log(f"  Python version: {sys.version}")
log(f"  Python executable: {sys.executable}")

log("\n[2/8] Importing torch...")
try:
    import torch

    log(f"  Torch version: {torch.__version__}")
    log(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"  CUDA version: {torch.version.cuda}")
        log(f"  GPU count: {torch.cuda.device_count()}")
        log(f"  GPU name: {torch.cuda.get_device_name(0)}")
        log(
            f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
        )
except Exception as e:
    log(f"  ERROR: {e}")

log("\n[3/8] Importing unsloth...")
try:
    import unsloth

    log(f"  Unsloth imported successfully")
    if hasattr(unsloth, "__version__"):
        log(f"  Unsloth version: {unsloth.__version__}")
except Exception as e:
    log(f"  ERROR: {e}")

log("\n[4/8] Importing FastLanguageModel...")
try:
    from unsloth import FastLanguageModel

    log(f"  FastLanguageModel imported successfully")
except Exception as e:
    log(f"  ERROR: {e}")

log("\n[5/8] Importing transformers...")
try:
    import transformers

    log(f"  Transformers version: {transformers.__version__}")
except Exception as e:
    log(f"  ERROR: {e}")

log("\n[6/8] Importing trl...")
try:
    import trl

    log(f"  TRL version: {trl.__version__}")
    from trl import SFTConfig, SFTTrainer

    log(f"  SFTConfig and SFTTrainer imported")
except Exception as e:
    log(f"  ERROR: {e}")

log("\n[7/8] Importing datasets...")
try:
    from datasets import Dataset

    log(f"  Dataset imported successfully")
except Exception as e:
    log(f"  ERROR: {e}")

log("\n[8/8] Checking data files...")
try:
    from pathlib import Path

    script_dir = Path(__file__).parent
    data_dir = script_dir.parent / "data"
    train_file = data_dir / "train.jsonl"
    val_file = data_dir / "val.jsonl"

    log(f"  Data directory: {data_dir}")
    log(f"  Train file exists: {train_file.exists()}")
    log(f"  Val file exists: {val_file.exists()}")

    if train_file.exists():
        with open(train_file, "r") as f:
            lines = sum(1 for _ in f)
        log(f"  Train samples: {lines}")

    if val_file.exists():
        with open(val_file, "r") as f:
            lines = sum(1 for _ in f)
        log(f"  Val samples: {lines}")
except Exception as e:
    log(f"  ERROR: {e}")

log("\n" + "=" * 60)
log("All imports completed!")
log("=" * 60)

# Quick model loading test
log("\n[OPTIONAL] Testing model loading (this may take a while)...")
log("To skip, press Ctrl+C")

try:
    log("  Loading model: unsloth/ERNIE-4.5-21B-A3B-Thinking")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/ERNIE-4.5-21B-A3B-Thinking",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    log("  Model loaded successfully!")

    if torch.cuda.is_available():
        log(
            f"  GPU memory after load: {torch.cuda.memory_allocated() / 1024**3:.2f} GB"
        )

    log("  Adding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        random_state=3407,
    )
    log("  LoRA adapters added successfully!")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"  Trainable params: {trainable:,} ({100 * trainable / total:.2f}%)")

except KeyboardInterrupt:
    log("  Skipped by user")
except Exception as e:
    log(f"  ERROR during model loading: {e}")
    import traceback

    traceback.print_exc()

log("\nDiagnostics complete!")
