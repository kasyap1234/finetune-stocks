"""Prepare final training dataset with balancing, statistics, and train/val split."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

try:
    from transformers import AutoTokenizer
    TOKENIZER_AVAILABLE = True
except ImportError:
    TOKENIZER_AVAILABLE = False

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT = DATA_DIR / "balanced_conversations.jsonl"
TRAIN_OUT = DATA_DIR / "train.jsonl"
VAL_OUT = DATA_DIR / "val.jsonl"
STATS_OUT = DATA_DIR / "preparation_stats.json"
MODEL_NAME = "unsloth/ERNIE-4.5-21B-A3B-Thinking"
MAX_TOKENS = 4096


def load_jsonl(path: Path) -> List[Dict]:
    """Load JSONL file."""
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def conversation_to_text(conversations: List[Dict]) -> str:
    """Convert ShareGPT format to training text format."""
    lines: List[str] = []
    for turn in conversations:
        role = "User" if turn.get("from") == "human" else "Assistant"
        value = turn.get("value", "").strip()
        lines.append(f"{role}: {value}")
    lines.append("</s>")
    return "\n".join(lines)


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens in text."""
    if not TOKENIZER_AVAILABLE or tokenizer is None:
        return int(len(text.split()) * 1.33)
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    except Exception:
        return int(len(text.split()) * 1.33)


def filter_by_tokens(samples: List[Dict], tokenizer, max_tokens: int = MAX_TOKENS) -> List[Dict]:
    """Filter samples that exceed token limit."""
    filtered = []
    exceeded = 0
    
    for sample in samples:
        if "text" in sample:
            text = sample["text"]
        else:
            text = conversation_to_text(sample.get("conversations", []))
        
        token_count = count_tokens(text, tokenizer)
        if token_count <= max_tokens:
            filtered.append(sample)
        else:
            exceeded += 1
    
    if exceeded > 0:
        print(f"  Filtered {exceeded} samples exceeding {max_tokens} tokens")
    
    return filtered


def stratified_split(
    samples: List[Dict],
    val_ratio: float,
    seed: int = 42,
) -> tuple[List[Dict], List[Dict]]:
    """Stratified split maintaining category balance."""
    random.Random(seed).shuffle(samples)
    
    # Group by category for stratification
    category_groups = defaultdict(list)
    for sample in samples:
        metadata = sample.get("_metadata", {})
        category = metadata.get("category", "unknown")
        category_groups[category].append(sample)
    
    train_samples = []
    val_samples = []
    
    # Split each category group
    for category, group_samples in category_groups.items():
        group_size = len(group_samples)
        val_count = max(1, int(group_size * val_ratio))
        
        val_samples.extend(group_samples[:val_count])
        train_samples.extend(group_samples[val_count:])
    
    # Shuffle final splits
    random.Random(seed).shuffle(train_samples)
    random.Random(seed + 1).shuffle(val_samples)
    
    return train_samples, val_samples


def calculate_statistics(
    train_samples: List[Dict],
    val_samples: List[Dict],
    tokenizer,
) -> Dict:
    """Calculate preparation statistics."""
    stats = {
        "total_samples": len(train_samples) + len(val_samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "val_ratio": len(val_samples) / (len(train_samples) + len(val_samples)) if (train_samples or val_samples) else 0,
    }
    
    # Token statistics
    train_tokens = []
    val_tokens = []
    
    for sample in train_samples:
        if "text" in sample:
            text = sample["text"]
        else:
            text = conversation_to_text(sample.get("conversations", []))
        train_tokens.append(count_tokens(text, tokenizer))
    
    for sample in val_samples:
        if "text" in sample:
            text = sample["text"]
        else:
            text = conversation_to_text(sample.get("conversations", []))
        val_tokens.append(count_tokens(text, tokenizer))
    
    stats["token_stats"] = {
        "train_total": sum(train_tokens),
        "train_avg": sum(train_tokens) / len(train_tokens) if train_tokens else 0,
        "val_total": sum(val_tokens),
        "val_avg": sum(val_tokens) / len(val_tokens) if val_tokens else 0,
    }
    
    # Distribution statistics
    train_categories = defaultdict(int)
    val_categories = defaultdict(int)
    
    for sample in train_samples:
        metadata = sample.get("_metadata", {})
        category = metadata.get("category", "unknown")
        train_categories[category] += 1
    
    for sample in val_samples:
        metadata = sample.get("_metadata", {})
        category = metadata.get("category", "unknown")
        val_categories[category] += 1
    
    stats["category_distribution"] = {
        "train": dict(train_categories),
        "val": dict(val_categories),
    }
    
    return stats


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    """Write JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare final training dataset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--train-out", type=Path, default=TRAIN_OUT)
    parser.add_argument("--val-out", type=Path, default=VAL_OUT)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for debugging")
    parser.add_argument("--stats-out", type=Path, default=STATS_OUT)
    args = parser.parse_args()
    
    print("=" * 60)
    print("Dataset Preparation")
    print("=" * 60)
    print()
    
    if not args.input.exists():
        raise FileNotFoundError(
            f"Input file {args.input} not found. Run balance_dataset.py first."
        )
    
    # Load tokenizer
    tokenizer = None
    if TOKENIZER_AVAILABLE:
        try:
            print("Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
            print("✓ Tokenizer loaded")
        except Exception as e:
            print(f"Warning: Could not load tokenizer: {e}")
    
    # Load samples
    print(f"\nLoading dataset from {args.input}...")
    rows = load_jsonl(args.input)
    print(f"Loaded {len(rows)} samples")
    
    if args.max_samples:
        rows = rows[: args.max_samples]
        print(f"Limited to {len(rows)} samples for debugging")
    
    # Filter by token limit
    print("\nFiltering by token limit...")
    rows = filter_by_tokens(rows, tokenizer, MAX_TOKENS)
    print(f"  {len(rows)} samples within token limit")
    
    # Stratified split
    print(f"\nSplitting dataset (val_ratio={args.val_ratio})...")
    train_rows, val_rows = stratified_split(rows, args.val_ratio, args.seed)
    print(f"  Train: {len(train_rows)} samples")
    print(f"  Val: {len(val_rows)} samples")
    
    # Convert to training format
    print("\nConverting to training format...")
    train_records = []
    for r in train_rows:
        if "text" in r:
            train_records.append({"text": r["text"]})
        else:
            train_records.append({"text": conversation_to_text(r["conversations"])})
    
    val_records = []
    for r in val_rows:
        if "text" in r:
            val_records.append({"text": r["text"]})
        else:
            val_records.append({"text": conversation_to_text(r["conversations"])})
    
    # Save datasets
    print("\nSaving datasets...")
    write_jsonl(args.train_out, train_records)
    write_jsonl(args.val_out, val_records)
    print(f"  Train: {args.train_out}")
    print(f"  Val: {args.val_out}")
    
    # Calculate and save statistics
    print("\nCalculating statistics...")
    stats = calculate_statistics(train_rows, val_rows, tokenizer)
    
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    with args.stats_out.open("w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Statistics: {args.stats_out}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("Preparation Summary")
    print("=" * 60)
    print(f"Total samples: {stats['total_samples']}")
    print(f"Train samples: {stats['train_samples']}")
    print(f"Val samples: {stats['val_samples']}")
    print(f"Val ratio: {stats['val_ratio']:.1%}")
    print(f"\nToken Statistics:")
    print(f"  Train total: {stats['token_stats']['train_total']:,}")
    print(f"  Train avg: {stats['token_stats']['train_avg']:.1f}")
    print(f"  Val total: {stats['token_stats']['val_total']:,}")
    print(f"  Val avg: {stats['token_stats']['val_avg']:.1f}")
    print(f"\nCategory Distribution (Train):")
    for cat, count in sorted(stats['category_distribution']['train'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {cat}: {count}")
    print(f"\nCategory Distribution (Val):")
    for cat, count in sorted(stats['category_distribution']['val'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {cat}: {count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
