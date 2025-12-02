"""Multi-stage filter for conversations: schema → quality → diversity → factual."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    print("Warning: sentence-transformers not available. Semantic similarity disabled.")

try:
    from transformers import AutoTokenizer
    TOKENIZER_AVAILABLE = True
except ImportError:
    TOKENIZER_AVAILABLE = False
    print("Warning: transformers not available. Token counting disabled.")

RAW_FILE = Path(__file__).resolve().parents[1] / "data" / "raw_conversations.jsonl"
OUTPUT_FILE = Path(__file__).resolve().parents[1] / "data" / "filtered_conversations.jsonl"

# Configuration
MIN_WORDS = 120
MAX_TOKENS = 4096  # Match MAX_SEQ_LENGTH from finetune.py
INDIA_KEYWORDS = ["nse", "bse", "sebi", "rbi", "fpi", "dii", "rupee", "india", "nifty", "sensex"]
REASONING_HINTS = ["step", "therefore", "because", "net takeaway", "conclusion", "scenario", "analysis", "valuation"]
GUARANTEE_WORDS = ["guaranteed", "will definitely", "certain to", "guarantee", "assured profit"]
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
MODEL_NAME = "unsloth/ERNIE-4.5-21B-A3B-Thinking"
SEMANTIC_THRESHOLD = 0.85  # Cosine similarity threshold for near-duplicates


@dataclass
class FilterStats:
    total: int = 0
    kept: int = 0
    dropped_schema: int = 0
    dropped_short: int = 0
    dropped_tokens: int = 0
    dropped_keywords: int = 0
    dropped_guarantees: int = 0
    dropped_generic: int = 0
    dropped_similarity: int = 0
    dropped_factual: int = 0
    dropped_duplicates: int = 0

    def log(self) -> None:
        print("=== Filter Summary ===")
        print(f"Total              : {self.total}")
        print(f"Kept               : {self.kept}")
        print(f"Dropped - Schema   : {self.dropped_schema}")
        print(f"Dropped - Short    : {self.dropped_short}")
        print(f"Dropped - Tokens   : {self.dropped_tokens}")
        print(f"Dropped - Keywords  : {self.dropped_keywords}")
        print(f"Dropped - Guarantees: {self.dropped_guarantees}")
        print(f"Dropped - Generic   : {self.dropped_generic}")
        print(f"Dropped - Similarity: {self.dropped_similarity}")
        print(f"Dropped - Factual  : {self.dropped_factual}")
        print(f"Dropped - Duplicates: {self.dropped_duplicates}")


def iter_jsonl(path: Path) -> Iterable[Dict]:
    """Iterate over JSONL file."""
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def is_valid_schema(sample: Dict) -> bool:
    """Stage 1: Schema validation."""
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


def check_token_limit(sample: Dict, tokenizer) -> Tuple[bool, int]:
    """Stage 2: Check if conversation exceeds token limit."""
    if not TOKENIZER_AVAILABLE or tokenizer is None:
        return True, 0
    
    text = "\n".join(turn.get("value", "") for turn in sample.get("conversations", []))
    tokens = tokenizer.encode(text, add_special_tokens=False)
    token_count = len(tokens)
    return token_count <= MAX_TOKENS, token_count


def contains_keywords(text: str) -> bool:
    """Check for Indian market keywords and reasoning hints."""
    text_lower = text.lower()
    if not any(keyword in text_lower for keyword in INDIA_KEYWORDS):
        return False
    return any(hint in text_lower for hint in REASONING_HINTS)


def check_investment_advice_quality(text: str) -> Tuple[bool, bool, bool]:
    """Stage 2: Check investment advice quality.
    Returns: (has_guarantees, is_generic, is_valid)
    """
    text_lower = text.lower()
    
    # Check for absolute guarantees (bad)
    has_guarantees = any(word in text_lower for word in GUARANTEE_WORDS)
    
    # Check for generic advice patterns (bad for recommendations)
    is_generic = any(pattern in text_lower for pattern in GENERIC_ADVICE_PATTERNS)
    
    # Check for specific recommendation indicators (good)
    has_specific_recommendation = any(indicator in text_lower for indicator in SPECIFIC_RECOMMENDATION_INDICATORS)
    
    # Check for numbers/metrics (indicates specificity)
    has_numbers = bool(re.search(r'\d+\.?\d*%?', text))
    
    # Valid if:
    # - No guarantees
    # - Not too generic (unless it has specific recommendations)
    # - Has specific recommendations OR has numbers (shows analysis)
    is_valid = (
        not has_guarantees
        and (not is_generic or has_specific_recommendation)
        and (has_specific_recommendation or has_numbers)
    )
    
    return has_guarantees, is_generic, is_valid


def check_factual_quality(sample: Dict) -> bool:
    """Stage 4: Factual validation."""
    text = "\n".join(turn.get("value", "") for turn in sample.get("conversations", []))
    text_lower = text.lower()
    
    # Check for numerical data format
    has_numbers = bool(re.search(r'\d+\.?\d*%?', text))
    
    # Check for proper financial terminology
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
    
    # Check for reasoning structure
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
    """Normalize for exact duplicate detection."""
    text = "\n".join(turn["value"].strip() for turn in sample.get("conversations", []))
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def get_conversation_text(sample: Dict) -> str:
    """Extract full conversation text."""
    return "\n".join(turn.get("value", "") for turn in sample.get("conversations", []))


def check_semantic_similarity(
    sample: Dict, kept_samples: List[Dict], model, threshold: float
) -> bool:
    """Stage 3: Check semantic similarity with existing samples."""
    if not SEMANTIC_AVAILABLE or model is None:
        return True  # Skip if not available
    
    if not kept_samples:
        return True
    
    current_text = get_conversation_text(sample)
    current_embedding = model.encode([current_text])
    
    # Compare with recent samples (last 100 for efficiency)
    recent_samples = kept_samples[-100:]
    if not recent_samples:
        return True
    
    existing_texts = [get_conversation_text(s) for s in recent_samples]
    existing_embeddings = model.encode(existing_texts)
    
    similarities = cosine_similarity(current_embedding, existing_embeddings)[0]
    max_similarity = float(np.max(similarities))
    
    return max_similarity < threshold


def filter_samples(
    samples: Iterable[Dict],
    use_semantic: bool = True,
    use_tokenizer: bool = True,
) -> Tuple[List[Dict], FilterStats]:
    """Multi-stage filtering pipeline."""
    stats = FilterStats()
    kept: List[Dict] = []
    seen_hashes = set()
    
    # Initialize models
    semantic_model = None
    tokenizer = None
    
    if use_semantic and SEMANTIC_AVAILABLE:
        try:
            print("Loading semantic similarity model...")
            semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
            print("✓ Semantic model loaded")
        except Exception as e:
            print(f"Warning: Could not load semantic model: {e}")
            semantic_model = None
    
    if use_tokenizer and TOKENIZER_AVAILABLE:
        try:
            print("Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
            print("✓ Tokenizer loaded")
        except Exception as e:
            print(f"Warning: Could not load tokenizer: {e}")
            tokenizer = None
    
    print("\nFiltering samples...")
    for sample in samples:
        stats.total += 1
        
        # Stage 1: Schema Validation
        if not is_valid_schema(sample):
            stats.dropped_schema += 1
            continue
        
        # Stage 2: Quality Filtering
        if word_count(sample) < MIN_WORDS:
            stats.dropped_short += 1
            continue
        
        if use_tokenizer and tokenizer:
            within_limit, token_count = check_token_limit(sample, tokenizer)
            if not within_limit:
                stats.dropped_tokens += 1
                continue
        
        joined_text = "\n".join(turn["value"] for turn in sample.get("conversations", []))
        
        if not contains_keywords(joined_text):
            stats.dropped_keywords += 1
            continue
        
        has_guarantees, is_generic, advice_valid = check_investment_advice_quality(joined_text)
        if not advice_valid:
            if has_guarantees:
                stats.dropped_guarantees += 1
            elif is_generic:
                stats.dropped_generic += 1
            else:
                stats.dropped_guarantees += 1
            continue
        
        # Stage 3: Diversity Filtering (Semantic Similarity)
        if use_semantic and semantic_model:
            if not check_semantic_similarity(sample, kept, semantic_model, SEMANTIC_THRESHOLD):
                stats.dropped_similarity += 1
                continue
        
        # Stage 4: Factual Validation
        if not check_factual_quality(sample):
            stats.dropped_factual += 1
            continue
        
        # Exact duplicate check
        signature = normalize_for_hash(sample)
        if signature in seen_hashes:
            stats.dropped_duplicates += 1
            continue
        
        seen_hashes.add(signature)
        kept.append(sample)
        stats.kept += 1
        
        if stats.total % 100 == 0:
            print(f"  Processed {stats.total} samples, kept {stats.kept}...")
    
    return kept, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-stage filter for conversations")
    parser.add_argument("--input", type=Path, default=RAW_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--no-semantic", action="store_true", help="Disable semantic similarity check")
    parser.add_argument("--no-tokenizer", action="store_true", help="Disable token counting")
    args = parser.parse_args()
    
    if not args.input.exists():
        raise FileNotFoundError(f"Input file {args.input} not found. Run generate_synthetic.py first.")
    
    samples = list(iter_jsonl(args.input))
    kept, stats = filter_samples(
        samples,
        use_semantic=not args.no_semantic,
        use_tokenizer=not args.no_tokenizer,
    )
    
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for sample in kept:
            f.write(json.dumps(sample) + "\n")
    
    stats.log()
    print(f"\nFiltered dataset saved to {args.output}")


if __name__ == "__main__":
    main()
