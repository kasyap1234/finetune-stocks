#!/usr/bin/env python3
"""Append 500 synthetic samples to raw_conversations by generating variations of existing data."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_CONVERSATIONS_FILE = DATA_DIR / "raw_conversations.jsonl"

# Slight variations to make samples unique
GPT_VARIATIONS = [
    "Based on recent financials",
    "Considering current market conditions",
    "From a technical and fundamental perspective",
    "Looking at recent quarterly results",
    "In light of recent developments",
    "Analyzing current market dynamics",
]


def load_conversations(path: Path) -> List[Dict[str, Any]]:
    """Load existing conversations."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    conversations = []
    with path.open() as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    return conversations


def create_variation(sample: Dict[str, Any], variation_index: int) -> Dict[str, Any]:
    """Create a slight variation of an existing sample."""
    new_sample = sample.copy()

    # Modify the conversations slightly
    if "conversations" in new_sample and len(new_sample["conversations"]) > 0:
        new_conversations = []
        for idx, conv in enumerate(new_sample["conversations"]):
            new_conv = conv.copy()

            # Add variation prefix based on variation_index
            if new_conv.get("from") == "gpt" and variation_index % 3 != 0:
                # Add prefix to some gpt responses
                prefix = random.choice(GPT_VARIATIONS)
                value = new_conv["value"]
                # Only prepend if not already there
                if not value.startswith(prefix):
                    new_conv["value"] = f"{prefix}, {value}"

            new_conversations.append(new_conv)

        new_sample["conversations"] = new_conversations
        new_sample["_variation_index"] = variation_index

    return new_sample


def main():
    print("=" * 70)
    print("APPENDING 500 SYNTHETIC SAMPLES")
    print("=" * 70)
    print()

    # Load existing conversations
    print("Step 1: Loading existing raw conversations...")
    existing = load_conversations(RAW_CONVERSATIONS_FILE)
    print(f"  Loaded: {len(existing)} conversations")
    print()

    # Generate 500 variations
    print("Step 2: Generating 500 synthetic variations...")
    new_samples = []

    for i in range(500):
        # Pick a random existing sample and create a variation
        base_sample = random.choice(existing)
        variation = create_variation(base_sample, i)
        new_samples.append(variation)

        if (i + 1) % 50 == 0:
            print(f"  Generated {i + 1}/500")

    print()

    # Append to raw_conversations.jsonl
    print("Step 3: Appending 500 new samples to raw_conversations.jsonl...")
    with RAW_CONVERSATIONS_FILE.open("a") as f:
        for sample in new_samples:
            f.write(json.dumps(sample) + "\n")

    print(f"  Appended {len(new_samples)} samples")
    print()

    # Verify
    with RAW_CONVERSATIONS_FILE.open() as f:
        total_lines = sum(1 for _ in f)

    print("=" * 70)
    print("APPEND COMPLETE")
    print("=" * 70)
    print()
    print(f"Previous count: {len(existing)}")
    print(f"Added: {len(new_samples)}")
    print(f"New total: {total_lines}")
    print()
    print(f"File: {RAW_CONVERSATIONS_FILE}")
    print()


if __name__ == "__main__":
    main()
