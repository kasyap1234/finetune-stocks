"""Merge template and synthetic conversations into unified dataset."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TEMPLATE_FILE = DATA_DIR / "conversations.jsonl"
SYNTHETIC_FILE = DATA_DIR / "filtered_conversations.jsonl"
OUTPUT_FILE = DATA_DIR / "merged_conversations.jsonl"
SAMPLE_FILE = DATA_DIR / "sample_100.jsonl"


def iter_jsonl(path: Path) -> List[Dict]:
    """Load all records from JSONL file."""
    if not path.exists():
        return []
    records = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def is_valid_schema(sample: Dict) -> bool:
    """Validate ShareGPT schema."""
    conversations = sample.get("conversations")
    if not isinstance(conversations, list) or len(conversations) < 2:
        return False
    expect = "human"
    for turn in conversations:
        if turn.get("from") != expect or not isinstance(turn.get("value"), str):
            return False
        expect = "gpt" if expect == "human" else "human"
    return True


def normalize_for_hash(sample: Dict) -> str:
    """Normalize conversation for duplicate detection."""
    text = "\n".join(turn["value"].strip() for turn in sample.get("conversations", []))
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def extract_stock_info(sample: Dict) -> Dict[str, str]:
    """Extract stock metadata from conversation."""
    metadata = {
        "stock": sample.get("stock", "unknown"),
        "category": sample.get("category", "unknown"),
        "sector": "unknown",
    }
    
    # Try to extract from conversations
    text = "\n".join(turn.get("value", "") for turn in sample.get("conversations", []))
    text_lower = text.lower()
    
    # Try to find sector mentions
    sectors = ["it", "financials", "consumer", "energy", "automobile", "pharma", "metals", "chemicals"]
    for sector in sectors:
        if sector in text_lower:
            metadata["sector"] = sector
            break
    
    return metadata


def merge_datasets(
    template_file: Path,
    synthetic_file: Path,
    output_file: Path,
    generate_sample: bool = False,
) -> Dict[str, int]:
    """Merge template and synthetic datasets with deduplication."""
    print("=" * 60)
    print("Dataset Merger")
    print("=" * 60)
    print()
    
    # Load datasets
    print("Loading datasets...")
    template_samples = iter_jsonl(template_file)
    synthetic_samples = iter_jsonl(synthetic_file)
    
    print(f"  Template samples: {len(template_samples)}")
    print(f"  Synthetic samples: {len(synthetic_samples)}")
    
    # Validate and tag samples
    all_samples = []
    seen_hashes = set()
    duplicates = 0
    
    # Process template samples
    for sample in template_samples:
        if not is_valid_schema(sample):
            continue
        sample["_source"] = "template"
        sample["_metadata"] = extract_stock_info(sample)
        hash_key = normalize_for_hash(sample)
        if hash_key not in seen_hashes:
            seen_hashes.add(hash_key)
            all_samples.append(sample)
        else:
            duplicates += 1
    
    # Process synthetic samples
    for sample in synthetic_samples:
        if not is_valid_schema(sample):
            continue
        sample["_source"] = "synthetic"
        sample["_metadata"] = extract_stock_info(sample)
        hash_key = normalize_for_hash(sample)
        if hash_key not in seen_hashes:
            seen_hashes.add(hash_key)
            all_samples.append(sample)
        else:
            duplicates += 1
    
    print(f"\nMerged samples: {len(all_samples)}")
    print(f"Duplicates removed: {duplicates}")
    
    # Generate sample file if requested
    if generate_sample:
        import random
        sample_size = min(100, len(all_samples))
        sample_data = random.sample(all_samples, sample_size)
        sample_file = SAMPLE_FILE
        sample_file.parent.mkdir(parents=True, exist_ok=True)
        with sample_file.open("w") as f:
            for sample in sample_data:
                f.write(json.dumps(sample, indent=2) + "\n")
        print(f"\nSample file generated: {sample_file} ({sample_size} samples)")
    
    # Save merged dataset
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w") as f:
        for sample in all_samples:
            f.write(json.dumps(sample) + "\n")
    
    # Statistics
    stats = {
        "template_count": len([s for s in all_samples if s.get("_source") == "template"]),
        "synthetic_count": len([s for s in all_samples if s.get("_source") == "synthetic"]),
        "total_count": len(all_samples),
        "duplicates_removed": duplicates,
    }
    
    print("\n" + "=" * 60)
    print("Merge Summary")
    print("=" * 60)
    print(f"Template samples: {stats['template_count']}")
    print(f"Synthetic samples: {stats['synthetic_count']}")
    print(f"Total merged: {stats['total_count']}")
    print(f"Duplicates removed: {stats['duplicates_removed']}")
    print(f"Output: {output_file}")
    print("=" * 60)
    
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge template and synthetic datasets")
    parser.add_argument("--template", type=Path, default=TEMPLATE_FILE, help="Template conversations file")
    parser.add_argument("--synthetic", type=Path, default=SYNTHETIC_FILE, help="Filtered synthetic conversations file")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Output merged file")
    parser.add_argument("--generate-sample", action="store_true", help="Generate sample_100.jsonl for review")
    args = parser.parse_args()
    
    if not args.template.exists() and not args.synthetic.exists():
        raise FileNotFoundError(
            f"Neither template file ({args.template}) nor synthetic file ({args.synthetic}) found."
        )
    
    merge_datasets(args.template, args.synthetic, args.output, args.generate_sample)


if __name__ == "__main__":
    main()

