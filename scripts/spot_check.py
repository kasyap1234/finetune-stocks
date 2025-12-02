"""Utility to print random conversations for manual evaluation checklist."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_INPUT = DATA_DIR / "filtered_conversations.jsonl"
CHECKLIST = [
    "Factual accuracy",
    "Reasoning quality (chain-of-thought present)",
    "Indian market context/terminology",
    "Actionable insight / balanced tone",
    "Risk disclosures / uncertainty mentioned",
]


def load_samples(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def format_sample(sample: dict, idx: int) -> str:
    lines = [f"Sample #{idx}", "-" * 40]
    for turn in sample.get("conversations", []):
        role = "USER" if turn.get("from") == "human" else "ASSISTANT"
        lines.append(f"{role}: {turn.get('value','').strip()}")
        lines.append("")
    lines.append("Checklist:")
    for item in CHECKLIST:
        lines.append(f"[ ] {item}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spot-check synthetic dataset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Dataset {args.input} not found")

    rows = load_samples(args.input)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    subset = rows[: args.samples]

    for idx, sample in enumerate(subset, start=1):
        print(format_sample(sample, idx))
        print("=" * 60)


if __name__ == "__main__":
    main()
