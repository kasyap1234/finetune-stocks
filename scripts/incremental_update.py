"""Incremental dataset update pipeline - merges new conversations with existing data."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

# Input files
RAW_CONVERSATIONS_FILE = DATA_DIR / "raw_conversations.jsonl"
EXISTING_FILTERED_FILE = DATA_DIR / "filtered_conversations.jsonl"
EXISTING_MERGED_FILE = DATA_DIR / "merged_conversations.jsonl"
EXISTING_BALANCED_FILE = DATA_DIR / "balanced_conversations.jsonl"
TEMPLATE_FILE = DATA_DIR / "conversations.jsonl"
TICKERS_FILE = DATA_DIR / "nifty50_tickers.json"

# Output files
NEW_FILTERED_FILE = DATA_DIR / "filtered_conversations_new.jsonl"
COMBINED_FILTERED_FILE = DATA_DIR / "filtered_conversations_combined.jsonl"
NEW_MERGED_FILE = DATA_DIR / "merged_conversations_new.jsonl"
NEW_BALANCED_FILE = DATA_DIR / "balanced_conversations_new.jsonl"
NEW_TRAIN_FILE = DATA_DIR / "train.jsonl"
NEW_VAL_FILE = DATA_DIR / "val.jsonl"
NEW_STATS_FILE = DATA_DIR / "preparation_stats_new.json"

# Configuration
MIN_WORDS = 120
INDIA_KEYWORDS = [
    "nse",
    "bse",
    "sebi",
    "rbi",
    "fpi",
    "dii",
    "rupee",
    "india",
    "nifty",
    "sensex",
]
REASONING_HINTS = [
    "step",
    "therefore",
    "because",
    "net takeaway",
    "conclusion",
    "scenario",
    "analysis",
    "valuation",
]
GUARANTEE_WORDS = [
    "guaranteed",
    "will definitely",
    "certain to",
    "guarantee",
    "assured profit",
]
GENERIC_ADVICE_PATTERNS = [
    "consult a financial advisor",
    "diversify your portfolio",
    "depends on your risk tolerance",
    "seek professional advice",
    "consider your investment goals",
    "speak with a financial planner",
    "every investor is different",
    "no one-size-fits-all",
]
SPECIFIC_RECOMMENDATION_INDICATORS = [
    "buy",
    "sell",
    "hold",
    "target price",
    "entry level",
    "stop loss",
    "price target",
    "recommend",
    "accumulate",
    "reduce",
]


def load_jsonl(path: Path) -> List[Dict]:
    """Load JSONL file."""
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


def save_jsonl(path: Path, records: List[Dict]) -> None:
    """Save records to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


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


def word_count(sample: Dict) -> int:
    """Count words in conversation."""
    text = "\n".join(turn.get("value", "") for turn in sample.get("conversations", []))
    return len(text.split())


def contains_keywords(text: str) -> bool:
    """Check for Indian market keywords and reasoning hints."""
    text_lower = text.lower()
    if not any(keyword in text_lower for keyword in INDIA_KEYWORDS):
        return False
    return any(hint in text_lower for hint in REASONING_HINTS)


def check_investment_advice_quality(text: str) -> Tuple[bool, bool, bool]:
    """Check investment advice quality. Returns: (has_guarantees, is_generic, is_valid)"""
    text_lower = text.lower()

    has_guarantees = any(word in text_lower for word in GUARANTEE_WORDS)
    is_generic = any(pattern in text_lower for pattern in GENERIC_ADVICE_PATTERNS)
    has_specific_recommendation = any(
        indicator in text_lower for indicator in SPECIFIC_RECOMMENDATION_INDICATORS
    )
    has_numbers = bool(re.search(r"\d+\.?\d*%?", text))

    is_valid = (
        not has_guarantees
        and (not is_generic or has_specific_recommendation)
        and (has_specific_recommendation or has_numbers)
    )

    return has_guarantees, is_generic, is_valid


def check_factual_quality(sample: Dict) -> bool:
    """Factual validation."""
    text = "\n".join(turn.get("value", "") for turn in sample.get("conversations", []))
    text_lower = text.lower()

    has_numbers = bool(re.search(r"\d+\.?\d*%?", text))
    has_terminology = any(
        term in text_lower
        for term in [
            "p/e",
            "pe ratio",
            "roe",
            "roce",
            "valuation",
            "sector",
            "market",
            "earnings",
            "revenue",
        ]
    )
    has_reasoning = any(
        pattern in text_lower
        for pattern in [
            "step",
            "factor",
            "consider",
            "analysis",
            "conclusion",
            "therefore",
            "because",
        ]
    )

    return has_numbers and has_terminology and has_reasoning


def normalize_for_hash(sample: Dict) -> str:
    """Normalize for duplicate detection."""
    text = "\n".join(turn["value"].strip() for turn in sample.get("conversations", []))
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def filter_new_conversations(
    raw_samples: List[Dict], existing_hashes: Set[str]
) -> Tuple[List[Dict], int]:
    """Filter new conversations, removing duplicates with existing data."""
    stats = {
        "total": 0,
        "kept": 0,
        "dropped_schema": 0,
        "dropped_short": 0,
        "dropped_keywords": 0,
        "dropped_quality": 0,
        "dropped_duplicates": 0,
    }
    kept = []

    for sample in raw_samples:
        stats["total"] += 1

        if not is_valid_schema(sample):
            stats["dropped_schema"] += 1
            continue

        if word_count(sample) < MIN_WORDS:
            stats["dropped_short"] += 1
            continue

        joined_text = "\n".join(
            turn["value"] for turn in sample.get("conversations", [])
        )

        if not contains_keywords(joined_text):
            stats["dropped_keywords"] += 1
            continue

        has_guarantees, is_generic, advice_valid = check_investment_advice_quality(
            joined_text
        )
        if not advice_valid or not check_factual_quality(sample):
            stats["dropped_quality"] += 1
            continue

        signature = normalize_for_hash(sample)
        if signature in existing_hashes:
            stats["dropped_duplicates"] += 1
            continue

        existing_hashes.add(signature)
        kept.append(sample)
        stats["kept"] += 1

    return kept, stats


def extract_metadata(sample: Dict) -> Dict[str, str]:
    """Extract metadata from sample."""
    metadata = sample.get("_metadata", {})
    stock = metadata.get("stock", "unknown")
    category = metadata.get("category", "unknown")
    sector = metadata.get("sector", "unknown")

    # Try to extract from conversation if not found
    if sector == "unknown":
        text = "\n".join(
            turn.get("value", "") for turn in sample.get("conversations", [])
        ).lower()
        sectors_map = {
            "it": ["it", "technology", "software", "tcs", "infosys", "wipro"],
            "financials": ["bank", "financial", "nbfc", "hdfc", "icici", "sbi"],
            "consumer": ["consumer", "fmcg", "hul", "nestle", "britannia"],
            "energy": ["energy", "oil", "gas", "reliance", "ongc"],
            "automobile": ["auto", "automobile", "maruti", "tata motors"],
            "pharma": ["pharma", "pharmaceutical", "sun pharma", "dr reddy"],
            "metals": ["steel", "metal", "tata steel", "jsw"],
        }
        for sec, keywords in sectors_map.items():
            if any(kw in text for kw in keywords):
                sector = sec
                break

    return {"stock": stock, "category": category, "sector": sector}


def merge_datasets_incremental(
    existing_merged: List[Dict], new_filtered: List[Dict]
) -> Tuple[List[Dict], Dict[str, int]]:
    """Merge new filtered conversations with existing merged dataset."""
    print("Merging new filtered conversations with existing merged dataset...")

    # Get existing hashes to avoid duplicates
    existing_hashes = set()
    for sample in existing_merged:
        signature = normalize_for_hash(sample)
        existing_hashes.add(signature)

    # Add new filtered conversations, checking for duplicates
    merged = existing_merged.copy()
    duplicates = 0
    added = 0

    for sample in new_filtered:
        sample["_source"] = "synthetic"
        sample["_metadata"] = extract_metadata(sample)
        signature = normalize_for_hash(sample)

        if signature not in existing_hashes:
            existing_hashes.add(signature)
            merged.append(sample)
            added += 1
        else:
            duplicates += 1

    stats = {
        "existing": len(existing_merged),
        "new_filtered": len(new_filtered),
        "added": added,
        "duplicates_removed": duplicates,
        "total": len(merged),
    }

    return merged, stats


def balance_dataset(samples: List[Dict]) -> Tuple[List[Dict], Dict]:
    """Balance dataset across dimensions."""
    print("Balancing dataset...")

    # Group by stock/sector/category
    stock_counts = defaultdict(int)
    sector_counts = defaultdict(int)
    category_counts = defaultdict(int)

    for sample in samples:
        metadata = sample.get("_metadata", {})
        stock_counts[metadata["stock"]] += 1
        sector_counts[metadata["sector"]] += 1
        category_counts[metadata["category"]] += 1

    # Shuffle
    balanced = samples.copy()
    random.shuffle(balanced)

    stats = {
        "total": len(balanced),
        "stocks": len(stock_counts),
        "sectors": len(sector_counts),
        "categories": len(category_counts),
        "stock_distribution": dict(stock_counts),
        "sector_distribution": dict(sector_counts),
        "category_distribution": dict(category_counts),
    }

    return balanced, stats


def prepare_train_val_split(
    samples: List[Dict], val_ratio: float = 0.1, seed: int = 42
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Split into train/validation sets."""
    print(f"Splitting dataset (val_ratio={val_ratio})...")

    random.Random(seed).shuffle(samples)

    # Stratified split by category
    category_groups = defaultdict(list)
    for sample in samples:
        metadata = sample.get("_metadata", {})
        category = metadata.get("category", "unknown")
        category_groups[category].append(sample)

    train_samples = []
    val_samples = []

    for category, group in category_groups.items():
        val_count = max(1, int(len(group) * val_ratio))
        val_samples.extend(group[:val_count])
        train_samples.extend(group[val_count:])

    random.Random(seed).shuffle(train_samples)
    random.Random(seed + 1).shuffle(val_samples)

    stats = {
        "total": len(train_samples) + len(val_samples),
        "train": len(train_samples),
        "val": len(val_samples),
        "val_ratio": len(val_samples) / (len(train_samples) + len(val_samples))
        if (train_samples or val_samples)
        else 0,
    }

    return train_samples, val_samples, stats


def convert_to_training_format(conversations: List[Dict]) -> List[Dict]:
    """Convert ShareGPT format to training format."""
    records = []
    for sample in conversations:
        lines = []
        for turn in sample.get("conversations", []):
            role = "User" if turn.get("from") == "human" else "Assistant"
            value = turn.get("value", "").strip()
            lines.append(f"{role}: {value}")
        lines.append("</s>")
        text = "\n".join(lines)
        records.append({"text": text})
    return records


def main() -> None:
    print("=" * 70)
    print("INCREMENTAL DATASET UPDATE PIPELINE")
    print("=" * 70)
    print()

    # Step 1: Load existing data
    print("Step 1: Loading existing data...")
    existing_filtered = load_jsonl(EXISTING_FILTERED_FILE)
    existing_merged = load_jsonl(EXISTING_MERGED_FILE)
    existing_balanced = load_jsonl(EXISTING_BALANCED_FILE)
    raw_conversations = load_jsonl(RAW_CONVERSATIONS_FILE)

    print(f"  Existing filtered conversations: {len(existing_filtered)}")
    print(f"  Existing merged conversations: {len(existing_merged)}")
    print(f"  Existing balanced conversations: {len(existing_balanced)}")
    print(f"  New raw conversations to process: {len(raw_conversations)}")
    print()

    # Step 2: Get existing hashes to avoid duplicates
    print("Step 2: Building deduplication index from existing data...")
    existing_hashes = set()
    for sample in existing_merged:
        signature = normalize_for_hash(sample)
        existing_hashes.add(signature)
    print(f"  Index size: {len(existing_hashes)} unique conversations")
    print()

    # Step 3: Filter new raw conversations
    print("Step 3: Filtering new raw conversations...")
    new_filtered, filter_stats = filter_new_conversations(
        raw_conversations, existing_hashes
    )

    print(f"  Total raw: {filter_stats['total']}")
    print(f"  Kept: {filter_stats['kept']}")
    print(f"  Dropped (schema): {filter_stats['dropped_schema']}")
    print(f"  Dropped (short): {filter_stats['dropped_short']}")
    print(f"  Dropped (keywords): {filter_stats['dropped_keywords']}")
    print(f"  Dropped (quality): {filter_stats['dropped_quality']}")
    print(f"  Dropped (duplicates): {filter_stats['dropped_duplicates']}")
    print()

    # Save new filtered conversations
    save_jsonl(NEW_FILTERED_FILE, new_filtered)
    print(f"  Saved to: {NEW_FILTERED_FILE}")
    print()

    # Step 4: Merge with existing
    print("Step 4: Merging new filtered with existing merged data...")
    merged_combined, merge_stats = merge_datasets_incremental(
        existing_merged, new_filtered
    )

    print(f"  Existing merged: {merge_stats['existing']}")
    print(f"  New filtered: {merge_stats['new_filtered']}")
    print(f"  Added (new): {merge_stats['added']}")
    print(f"  Duplicates removed: {merge_stats['duplicates_removed']}")
    print(f"  Total after merge: {merge_stats['total']}")
    print()

    # Save merged
    save_jsonl(NEW_MERGED_FILE, merged_combined)
    print(f"  Saved to: {NEW_MERGED_FILE}")
    print()

    # Step 5: Balance dataset
    print("Step 5: Balancing dataset...")
    balanced_combined, balance_stats = balance_dataset(merged_combined)

    print(f"  Total samples: {balance_stats['total']}")
    print(f"  Unique stocks: {balance_stats['stocks']}")
    print(f"  Unique sectors: {balance_stats['sectors']}")
    print(f"  Unique categories: {balance_stats['categories']}")
    print()

    # Save balanced
    save_jsonl(NEW_BALANCED_FILE, balanced_combined)
    print(f"  Saved to: {NEW_BALANCED_FILE}")
    print()

    # Step 6: Prepare train/val split
    print("Step 6: Preparing train/validation split...")
    train_samples, val_samples, split_stats = prepare_train_val_split(
        balanced_combined, val_ratio=0.1
    )

    print(f"  Total: {split_stats['total']}")
    print(f"  Train: {split_stats['train']}")
    print(f"  Val: {split_stats['val']}")
    print(f"  Val ratio: {split_stats['val_ratio']:.1%}")
    print()

    # Step 7: Convert to training format
    print("Step 7: Converting to training format...")
    train_records = convert_to_training_format(train_samples)
    val_records = convert_to_training_format(val_samples)

    # Save final datasets
    save_jsonl(NEW_TRAIN_FILE, train_records)
    save_jsonl(NEW_VAL_FILE, val_records)

    print(f"  Train file: {NEW_TRAIN_FILE} ({len(train_records)} samples)")
    print(f"  Val file: {NEW_VAL_FILE} ({len(val_records)} samples)")
    print()

    # Summary
    print("=" * 70)
    print("INCREMENTAL UPDATE COMPLETE")
    print("=" * 70)
    print()
    print("Summary:")
    print(f"  Previous dataset: {len(existing_balanced)} samples")
    print(f"  New conversations generated: {len(raw_conversations)}")
    print(f"  New conversations after filtering: {len(new_filtered)}")
    print(f"  New unique conversations added: {merge_stats['added']}")
    print(f"  Updated dataset: {len(balanced_combined)} samples")
    print(f"  Final train/val: {len(train_records)} / {len(val_records)}")
    print()
    print("Output files:")
    print(f"  ✓ {NEW_FILTERED_FILE}")
    print(f"  ✓ {NEW_MERGED_FILE}")
    print(f"  ✓ {NEW_BALANCED_FILE}")
    print(f"  ✓ {NEW_TRAIN_FILE}")
    print(f"  ✓ {NEW_VAL_FILE}")
    print()
    print("Next steps:")
    print(f"  1. Review the new files")
    print(f"  2. Back up old files if needed")
    print(f"  3. Replace old files with new ones")
    print(f"  4. Start fine-tuning with new dataset")
    print()


if __name__ == "__main__":
    main()
