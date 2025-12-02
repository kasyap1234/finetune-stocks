"""Generate synthetic conversations in parallel via Groq, Cerebras, or Gemini free-tier APIs."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
PROMPT_DIR = BASE_DIR / "prompts"
SYSTEM_PROMPT_FILE = PROMPT_DIR / "system_prompt.txt"
CATEGORY_DIR = PROMPT_DIR / "category_prompts"
SEED_FILE = DATA_DIR / "seed_data.json"
OUTPUT_FILE = DATA_DIR / "raw_conversations.jsonl"

CATEGORY_FILES = {
    "analytical_reasoning": CATEGORY_DIR / "analytical_reasoning.md",
    "comparative_analysis": CATEGORY_DIR / "comparative_analysis.md",
    "sector_macro": CATEGORY_DIR / "sector_macro.md",
    "edge_cases": CATEGORY_DIR / "edge_cases.md",
    "stock_recommendations": CATEGORY_DIR / "stock_recommendations.md",
}

CATEGORY_TASKS = {
    "analytical_reasoning": [
        "The human asks whether {name} is overvalued today. Provide valuation steps and conclusion.",
        "User wants to know if {name} deserves its current premium vs sector; show math.",
        "Explain how {name}'s growth and profitability justify (or not) its multiples.",
    ],
    "comparative_analysis": [
        "Compare {name} with a peer from the same sector on valuation, growth, risks.",
        "Investor asks to choose between {name} and its closest rival; explain trade-offs.",
        "Human wants a quick table comparing {name} vs sector leader; recommend investor profile.",
    ],
    "sector_macro": [
        "User asks how upcoming RBI action impacts the {sector} sector and {name} in particular.",
        "Explain how macro drivers (crude, INR, budget) affect {sector} companies like {name}.",
        "Discuss near-term vs medium-term outlook for the {sector} space citing {name} as example.",
    ],
    "edge_cases": [
        "Human worries about governance/pledged shares in {name}; draft a risk checklist.",
        "Respond to question: '{name} crashed 20% this week, should I average down?'",
        "Explain bull/base/bear scenarios for {name} given current controversy.",
    ],
    "stock_recommendations": [
        "User asks: 'Should I buy {name} at current price?' Provide specific BUY/HOLD/SELL recommendation with target price and entry levels.",
        "Investor wants investment recommendation for {name} with 12-month horizon. Include specific target price, entry strategy, and risk management.",
        "User asks: 'What's your recommendation on {name}?' Provide actionable investment thesis with concrete numbers, not generic advice.",
        "Investor asks if {name} is a good investment now. Give specific recommendation with valuation justification and price targets.",
    ],
}

PROVIDER_ENDPOINTS = {
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "moonshotai/kimi-k2-instruct-0905",
        "key_env": "GROQ_API_KEY",
    },
    "cerebras": {
        "url": "https://api.cerebras.ai/v1/chat/completions",
        "model": "qwen-3-235b-a22b-instruct-2507",
        "key_env": "CEREBRAS_API_KEY",
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        "model": "gemini-2.5-flash",
        "key_env": "GEMINI_API_KEY",
    },
}

HEADERS_TEMPLATE = {
    "groq": lambda key: {"Authorization": f"Bearer {key}"},
    "cerebras": lambda key: {"Authorization": f"Bearer {key}"},
    "gemini": lambda key: {"Content-Type": "application/json"},
}


@dataclass
class GenerationTask:
    """A single generation task."""

    stock: Dict[str, Any]
    category: str
    category_text: str
    sector_snapshots: Dict[str, Any]
    system_prompt: str
    task_index: int
    total_tasks: int


def load_text(path: Path) -> str:
    with path.open() as f:
        return f.read().strip()


def load_seed_data() -> Dict[str, Any]:
    if not SEED_FILE.exists():
        raise FileNotFoundError(
            f"Seed file {SEED_FILE} not found. Run generate_seed_data.py first."
        )
    with SEED_FILE.open() as f:
        return json.load(f)


def make_task(stock: Dict[str, Any], category: str) -> str:
    template = random.choice(CATEGORY_TASKS[category])
    return template.format(name=stock["name"], sector=stock.get("sector", "the sector"))


def build_user_prompt(
    stock: Dict[str, Any],
    sector_snapshots: Dict[str, Any],
    category_text: str,
    task: str,
) -> str:
    sector = stock.get("sector")
    sector_snapshot = sector_snapshots.get(sector, {})
    return (
        "# Stock Profile\n"
        + json.dumps(stock, indent=2)
        + "\n\n# Sector Snapshot\n"
        + json.dumps(sector_snapshot, indent=2)
        + "\n\n# Category Guidance\n"
        + category_text
        + "\n\n# Task\n"
        + task
        + "\n\nReturn a ShareGPT conversation as described in the system prompt."
    )


def call_provider(provider: str, system_prompt: str, user_prompt: str) -> str:
    cfg = PROVIDER_ENDPOINTS[provider]
    api_key = os.getenv(cfg["key_env"])
    if not api_key:
        raise RuntimeError(f"Missing API key: set {cfg['key_env']} to use {provider}.")

    headers = HEADERS_TEMPLATE[provider](api_key)

    if provider == "gemini":
        url = f"{cfg['url']}?key={api_key}"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": f"System:\n{system_prompt}"},
                        {"text": f"User:\n{user_prompt}"},
                    ],
                }
            ]
        }
    else:
        url = cfg["url"]
        payload = {
            "model": cfg["model"],
            "temperature": 0.8,
            "max_tokens": 800,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

    for attempt in range(5):
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        if response.status_code == 200:
            data = response.json()
            if provider == "gemini":
                return data["candidates"][0]["content"]["parts"][0]["text"]
            return data["choices"][0]["message"]["content"]
        if response.status_code in {429, 500, 503}:
            sleep = 2**attempt + random.random()
            time.sleep(sleep)
            continue
        raise RuntimeError(f"{provider} error {response.status_code}: {response.text}")
    raise RuntimeError(f"{provider} failed after retries")


def extract_json(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in response")
    snippet = text[start : end + 1]
    return json.loads(snippet)


def rotation(providers: List[str]) -> Iterable[str]:
    idx = 0
    while True:
        yield providers[idx % len(providers)]
        idx += 1


def process_task(
    task: GenerationTask,
    provider_cycle,
    lock=None,
) -> tuple[Dict[str, Any] | None, str]:
    """Process a single generation task and return (result, error_msg)."""
    try:
        task_desc = f"[{task.task_index}/{task.total_tasks}] {task.stock['ticker']} :: {task.category}"
        user_prompt = build_user_prompt(
            task.stock,
            task.sector_snapshots,
            task.category_text,
            make_task(task.stock, task.category),
        )
        provider = next(provider_cycle)
        print(f"{task_desc} via {provider}")

        raw = call_provider(provider, task.system_prompt, user_prompt)
        payload = extract_json(raw)
        payload.setdefault("provider", provider)
        payload.setdefault("stock", task.stock["ticker"])
        payload.setdefault("category", task.category)

        return payload, None
    except Exception as exc:
        return None, f"{task_desc}: {str(exc)}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic conversations in parallel"
    )
    parser.add_argument(
        "--samples", type=int, default=100, help="Total conversations to generate"
    )
    parser.add_argument(
        "--providers",
        type=str,
        default="groq,cerebras,gemini",
        help="Comma-separated provider list",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of parallel workers"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Skip API calls; preview prompts only"
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing output file instead of overwriting",
    )
    args = parser.parse_args()

    system_prompt = load_text(SYSTEM_PROMPT_FILE)
    category_texts = {key: load_text(path) for key, path in CATEGORY_FILES.items()}
    seed_data = load_seed_data()
    stock_profiles = [s for s in seed_data["stock_profiles"] if not s.get("error")]
    sector_snapshots = seed_data.get("sector_snapshots", {})

    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    provider_cycle = rotation(providers)

    random.shuffle(stock_profiles)
    samples = min(args.samples, len(stock_profiles) * len(CATEGORY_FILES))

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Check if we should append
    append_mode = args.append and args.output.exists()
    if append_mode:
        print(f"Appending to existing file: {args.output}")

    # Build task queue
    tasks: List[GenerationTask] = []
    task_index = 0
    for stock in stock_profiles:
        for category in CATEGORY_FILES.keys():
            if task_index >= samples:
                break
            tasks.append(
                GenerationTask(
                    stock=stock,
                    category=category,
                    category_text=category_texts[category],
                    sector_snapshots=sector_snapshots,
                    system_prompt=system_prompt,
                    task_index=task_index + 1,
                    total_tasks=samples,
                )
            )
            task_index += 1
        if task_index >= samples:
            break

    print(f"Queued {len(tasks)} tasks")
    print(f"Workers: {args.workers}")
    print(f"Providers: {', '.join(providers)}")
    print()

    if args.dry_run:
        # Dry run: just show what would be done
        mode = "a" if append_mode else "w"
        with args.output.open(mode) as writer:
            for task in tasks:
                writer.write(
                    json.dumps(
                        {
                            "stock": task.stock["ticker"],
                            "category": task.category,
                            "prompt_preview": f"Task for {task.stock['name']} - {task.category}",
                        }
                    )
                    + "\n"
                )
        print(f"Dry-run: {len(tasks)} tasks would be generated")
        print(f"Output: {args.output}")
        return

    # Execute tasks in parallel
    generated = 0
    skipped = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(process_task, task, provider_cycle): task for task in tasks
        }

        # Write results as they complete (append or write mode)
        mode = "a" if append_mode else "w"
        with args.output.open(mode) as writer:
            for future in as_completed(futures):
                result, error = future.result()
                if error:
                    print(f"  -> Skipped ({error})")
                    skipped += 1
                else:
                    writer.write(json.dumps(result) + "\n")
                    generated += 1

    print(f"\nGenerated {generated} conversations -> {args.output}")
    print(f"Skipped {skipped} conversations")


if __name__ == "__main__":
    main()
