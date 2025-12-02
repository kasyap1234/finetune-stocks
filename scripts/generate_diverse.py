#!/usr/bin/env python3
"""Generate diverse, high-quality synthetic conversations with balanced coverage.

This script ensures:
1. All Nifty50 stocks are covered
2. Balanced distribution across all categories
3. Proper sector representation
4. No duplicates with existing data
5. Appends to existing raw_conversations.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

import requests


# Load environment variables from .env file
def load_dotenv(env_path: Path) -> None:
    """Load environment variables from .env file."""
    if not env_path.exists():
        return
    with env_path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and value:
                os.environ.setdefault(key, value)


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
PROMPT_DIR = BASE_DIR / "prompts"
SYSTEM_PROMPT_FILE = PROMPT_DIR / "system_prompt.txt"
CATEGORY_DIR = PROMPT_DIR / "category_prompts"
SEED_FILE = DATA_DIR / "seed_data.json"
TICKERS_FILE = DATA_DIR / "nifty50_tickers.json"
OUTPUT_FILE = DATA_DIR / "raw_conversations.jsonl"
ENV_FILE = BASE_DIR / ".env"

# Load .env
load_dotenv(ENV_FILE)

CATEGORY_FILES = {
    "analytical_reasoning": CATEGORY_DIR / "analytical_reasoning.md",
    "comparative_analysis": CATEGORY_DIR / "comparative_analysis.md",
    "sector_macro": CATEGORY_DIR / "sector_macro.md",
    "edge_cases": CATEGORY_DIR / "edge_cases.md",
    "stock_recommendations": CATEGORY_DIR / "stock_recommendations.md",
}

# Diverse task templates for each category
CATEGORY_TASKS = {
    "analytical_reasoning": [
        "The human asks whether {name} is overvalued today. Provide valuation steps and conclusion with specific price targets.",
        "User wants to know if {name} deserves its current premium vs sector; show detailed math with P/E, P/B comparisons.",
        "Explain how {name}'s growth and profitability justify (or not) its multiples. Give specific BUY/HOLD/SELL recommendation.",
        "Investor asks for a DCF-based fair value estimate for {name}. Walk through assumptions and arrive at target price.",
        "User wants a quick valuation check on {name} before earnings. Provide key metrics to watch and actionable levels.",
        "Analyze {name}'s balance sheet strength and its impact on valuation. Include debt-to-equity and interest coverage.",
        "Compare {name}'s current valuation to its 5-year historical average. Is it cheap or expensive?",
        "User asks if {name} is a value trap or genuine opportunity at current levels. Provide specific entry/exit points.",
    ],
    "comparative_analysis": [
        "Compare {name} with a peer from the same {sector} sector on valuation, growth, and risks. Recommend which to buy.",
        "Investor asks to choose between {name} and its closest rival; explain trade-offs with specific metrics.",
        "Human wants a quick table comparing {name} vs sector leader on key financial metrics; recommend for which investor profile.",
        "User asks: '{name} or {peer}?' for a 3-year investment horizon. Provide detailed comparative analysis.",
        "Compare operating margins and ROE of {name} vs top 3 peers. Which offers best risk-reward?",
        "Investor is confused between {name} and its competitor. Explain differences in business model and growth trajectory.",
        "Which is better for dividend income: {name} or its peer? Compare yields, payout ratios, and sustainability.",
        "User wants to know which {sector} stock is best positioned for the next bull run. Compare {name} with alternatives.",
    ],
    "sector_macro": [
        "User asks how upcoming RBI action impacts the {sector} sector and {name} in particular. Quantify the impact.",
        "Explain how macro drivers (crude, INR, budget) affect {sector} companies like {name}. Provide specific scenarios.",
        "Discuss near-term vs medium-term outlook for the {sector} space citing {name} as example. Include sector rotation view.",
        "How will rising interest rates affect {name} and the broader {sector} sector? Provide investment strategy.",
        "Explain the impact of government policy changes on {sector} sector. How should investors position in {name}?",
        "User asks about FPI/DII flow trends in {sector} and implications for {name}. What's the smart money doing?",
        "Discuss seasonal patterns in {sector} sector performance. When is the best time to buy {name}?",
        "How do global commodity prices affect {name} and {sector} profitability? Provide hedging strategies.",
        "User asks about China+1 opportunity for {sector}. How is {name} positioned to benefit?",
        "Explain supply chain dynamics in {sector} post-pandemic. What's the outlook for {name}?",
    ],
    "edge_cases": [
        "Human worries about governance/pledged shares in {name}; draft a comprehensive risk checklist.",
        "Respond to question: '{name} crashed 20% this week, should I average down?' Provide specific levels and strategy.",
        "Explain bull/base/bear scenarios for {name} given current market conditions. Include probability-weighted targets.",
        "User has large concentrated position in {name}. How to manage risk without selling? Options strategies?",
        "What happens to {name} if there's a major regulatory crackdown on {sector}? Stress test the investment.",
        "Investor inherited {name} shares at much higher price. Tax-loss harvesting strategy or hold?",
        "User asks about {name}'s exposure to ESG risks. How might this affect institutional flows?",
        "Analyze {name}'s dependency on key customers/suppliers. What's the concentration risk?",
        "What if {name}'s promoter sells stake? Impact analysis and what investors should do.",
        "User panicking about {name} after negative news. Calm assessment: temporary noise or structural issue?",
    ],
    "stock_recommendations": [
        "User asks: 'Should I buy {name} at current price?' Provide specific BUY/HOLD/SELL recommendation with target price and entry levels.",
        "Investor wants investment recommendation for {name} with 12-month horizon. Include specific target price, entry strategy, and stop-loss.",
        "User asks: 'What's your recommendation on {name}?' Provide actionable investment thesis with concrete numbers.",
        "Investor asks if {name} is a good investment now. Give specific recommendation with valuation justification and price targets.",
        "User has Rs 5 lakh to invest. How much should go to {name}? Provide position sizing and portfolio context.",
        "Create a complete investment note for {name}: rating, target price, key catalysts, risks, and timeline.",
        "User wants to start SIP in {name}. Is it a good candidate for systematic investing? Entry strategy?",
        "Investor asks for {name} swing trade setup. Provide technical levels, targets, and risk-reward.",
        "Should a conservative investor own {name}? Risk assessment and appropriate allocation percentage.",
        "User planning retirement portfolio asks about {name}. Suitability analysis with income and growth perspective.",
    ],
}

# Peer mappings for comparative analysis
SECTOR_PEERS = {
    "IT": ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS"],
    "Financials": [
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "KOTAKBANK.NS",
        "AXISBANK.NS",
        "SBIN.NS",
        "BAJAJFINSV.NS",
    ],
    "Consumer": [
        "HINDUNILVR.NS",
        "ITC.NS",
        "NESTLEIND.NS",
        "TITAN.NS",
        "ASIANPAINT.NS",
        "BRITANNIA.NS",
    ],
    "Energy": ["RELIANCE.NS", "IOC.NS", "BPCL.NS", "COALINDIA.NS"],
    "Pharma": ["SUNPHARMA.NS", "DRREDDY.NS", "CIPLA.NS", "LUPIN.NS"],
    "Automobile": [
        "MARUTI.NS",
        "BAJAJAUT.NS",
        "HEROMOTOCO.NS",
        "M&M.NS",
        "EICHERMOT.NS",
    ],
    "Metals": ["TATASTEEL.NS", "HINDALCO.NS", "NMDC.NS"],
    "Utilities": ["NTPC.NS", "POWERGRID.NS"],
    "Healthcare": ["APOLLOHOSP.NS", "MAXHEALTH.NS"],
    "Materials": ["ULTRACEMCO.NS", "GRASIM.NS"],
    "Capital Goods": ["LT.NS", "BOSCHIND.NS"],
    "Telecom": ["BHARTIARTL.NS"],
    "Chemicals": ["PIDILITIND.NS"],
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


@dataclass
class GenerationTask:
    """A single generation task."""

    stock: Dict[str, Any]
    category: str
    task_template: str
    system_prompt: str
    category_text: str
    sector_snapshots: Dict[str, Any]
    task_index: int
    total_tasks: int
    peer: str = ""


def load_text(path: Path) -> str:
    """Load text from file."""
    if not path.exists():
        return ""
    with path.open() as f:
        return f.read().strip()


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


def load_seed_data() -> Dict[str, Any]:
    """Load seed data with stock profiles."""
    if not SEED_FILE.exists():
        raise FileNotFoundError(
            f"Seed file {SEED_FILE} not found. Run generate_seed_data.py first."
        )
    with SEED_FILE.open() as f:
        return json.load(f)


def load_tickers() -> List[Dict]:
    """Load ticker list."""
    if not TICKERS_FILE.exists():
        return []
    with TICKERS_FILE.open() as f:
        data = json.load(f)
        return data.get("nifty50_stocks", [])


def compute_hash(text: str) -> str:
    """Compute hash for deduplication."""
    normalized = " ".join(text.lower().split())
    return hashlib.md5(normalized.encode()).hexdigest()


def extract_conversation_text(sample: Dict) -> str:
    """Extract text from conversation for hashing."""
    if "text" in sample:
        return sample["text"]
    conversations = sample.get("conversations", [])
    return "\n".join(turn.get("value", "") for turn in conversations)


def get_existing_hashes(existing_data: List[Dict]) -> Set[str]:
    """Build hash set from existing data."""
    hashes = set()
    for sample in existing_data:
        text = extract_conversation_text(sample)
        if text:
            hashes.add(compute_hash(text))
    return hashes


def analyze_coverage(existing_data: List[Dict]) -> Dict[str, Dict[str, int]]:
    """Analyze existing coverage by stock, category, sector."""
    coverage = {
        "stocks": defaultdict(int),
        "categories": defaultdict(int),
        "sectors": defaultdict(int),
    }

    for sample in existing_data:
        stock = sample.get("stock", sample.get("_metadata", {}).get("stock", "unknown"))
        category = sample.get(
            "category", sample.get("_metadata", {}).get("category", "unknown")
        )
        sector = sample.get("_metadata", {}).get("sector", "unknown")

        coverage["stocks"][stock] += 1
        coverage["categories"][category] += 1
        coverage["sectors"][sector] += 1

    return coverage


def get_peer_for_stock(ticker: str, sector: str) -> str:
    """Get a peer stock for comparative analysis."""
    peers = SECTOR_PEERS.get(sector, [])
    available_peers = [p for p in peers if p != ticker]
    if available_peers:
        return random.choice(available_peers)
    return ""


def make_task_prompt(stock: Dict, category: str, task_template: str) -> str:
    """Create task prompt from template."""
    name = stock.get("name", stock.get("ticker", "the company"))
    sector = stock.get("sector", "the sector")
    ticker = stock.get("ticker", "")
    peer = get_peer_for_stock(ticker, sector)

    return task_template.format(
        name=name,
        sector=sector,
        ticker=ticker,
        peer=peer if peer else "a competitor",
    )


def build_user_prompt(
    stock: Dict,
    sector_snapshots: Dict[str, Any],
    category_text: str,
    task: str,
) -> str:
    """Build the user prompt for API call."""
    sector = stock.get("sector", "")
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
        + "\n\nReturn a ShareGPT conversation as described in the system prompt. "
        + "Ensure the response includes specific numbers, price targets, and actionable recommendations."
    )


def call_provider(provider: str, system_prompt: str, user_prompt: str) -> str:
    """Call API provider and return response."""
    cfg = PROVIDER_ENDPOINTS[provider]
    api_key = os.getenv(cfg["key_env"])

    if not api_key:
        raise RuntimeError(f"Missing API key: set {cfg['key_env']} to use {provider}.")

    if provider == "gemini":
        url = f"{cfg['url']}?key={api_key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": f"System:\n{system_prompt}"},
                        {"text": f"User:\n{user_prompt}"},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.8,
                "maxOutputTokens": 2048,
            },
        }
    else:
        url = cfg["url"]
        headers = {"Authorization": f"Bearer {api_key}"}
        payload = {
            "model": cfg["model"],
            "temperature": 0.8,
            "max_tokens": 2048,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

    for attempt in range(5):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)

            if response.status_code == 200:
                data = response.json()
                if provider == "gemini":
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                return data["choices"][0]["message"]["content"]

            if response.status_code in {429, 500, 503, 529}:
                sleep_time = (2**attempt) + random.random() * 2
                print(f"    Rate limited, sleeping {sleep_time:.1f}s...")
                time.sleep(sleep_time)
                continue

            raise RuntimeError(
                f"{provider} error {response.status_code}: {response.text[:200]}"
            )

        except requests.exceptions.Timeout:
            sleep_time = (2**attempt) + random.random()
            time.sleep(sleep_time)
            continue
        except requests.exceptions.RequestException as e:
            if attempt < 4:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"{provider} request failed: {e}")

    raise RuntimeError(f"{provider} failed after retries")


def extract_json(text: str) -> Dict[str, Any]:
    """Extract JSON from response text."""
    # Try to find JSON object
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No JSON object found in response")

    snippet = text[start : end + 1]

    # Clean up common issues
    snippet = snippet.replace("\n", "\\n").replace("\r", "")
    snippet = snippet.replace("\\n", "\n")  # Restore actual newlines

    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        # Try with more aggressive cleaning
        import re

        # Remove control characters except newlines and tabs
        snippet = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text[start : end + 1])
        return json.loads(snippet)


def process_task(
    task: GenerationTask,
    provider: str,
    existing_hashes: Set[str],
) -> Tuple[Dict[str, Any] | None, str]:
    """Process a single generation task."""
    task_desc = f"[{task.task_index}/{task.total_tasks}] {task.stock.get('ticker', 'unknown')} :: {task.category}"

    try:
        task_prompt = make_task_prompt(task.stock, task.category, task.task_template)
        user_prompt = build_user_prompt(
            task.stock,
            task.sector_snapshots,
            task.category_text,
            task_prompt,
        )

        print(f"{task_desc} via {provider}")

        raw = call_provider(provider, task.system_prompt, user_prompt)
        payload = extract_json(raw)

        # Validate and enrich
        if "conversations" not in payload:
            raise ValueError("Missing 'conversations' key in response")

        if not payload["conversations"]:
            raise ValueError("Empty conversations array")

        # Check for duplicate
        conv_text = "\n".join(
            turn.get("value", "") for turn in payload.get("conversations", [])
        )
        conv_hash = compute_hash(conv_text)

        if conv_hash in existing_hashes:
            return None, f"Duplicate conversation detected"

        # Add to hash set
        existing_hashes.add(conv_hash)

        # Enrich with metadata
        payload["provider"] = provider
        payload["stock"] = task.stock.get("ticker", "unknown")
        payload["category"] = task.category
        payload["_source"] = "synthetic"
        payload["_metadata"] = {
            "stock": task.stock.get("ticker", "unknown"),
            "category": task.category,
            "sector": task.stock.get("sector", "unknown"),
            "name": task.stock.get("name", "unknown"),
        }

        return payload, ""

    except Exception as exc:
        return None, f"{task_desc}: {str(exc)[:100]}"


def create_balanced_task_list(
    stock_profiles: List[Dict],
    category_texts: Dict[str, str],
    system_prompt: str,
    sector_snapshots: Dict[str, Any],
    existing_coverage: Dict[str, Dict[str, int]],
    target_samples: int,
) -> List[GenerationTask]:
    """Create balanced list of generation tasks."""
    tasks = []
    categories = list(CATEGORY_TASKS.keys())

    # Calculate target per stock per category for balanced coverage
    num_stocks = len(stock_profiles)
    num_categories = len(categories)
    samples_per_combo = max(1, target_samples // (num_stocks * num_categories))

    # Prioritize under-represented combinations
    stock_category_counts = defaultdict(lambda: defaultdict(int))
    for stock in existing_coverage["stocks"]:
        for cat in existing_coverage["categories"]:
            # Rough estimate - actual tracking would need more data
            stock_category_counts[stock][cat] = (
                existing_coverage["stocks"].get(stock, 0) // num_categories
            )

    task_index = 0

    # First pass: ensure every stock has at least one sample per category
    for stock in stock_profiles:
        ticker = stock.get("ticker", "unknown")
        sector = stock.get("sector", "unknown")

        for category in categories:
            current_count = stock_category_counts[ticker][category]

            # Prioritize combinations with fewer samples
            num_samples = (
                samples_per_combo
                if current_count < 2
                else max(1, samples_per_combo - current_count)
            )

            # Get diverse task templates
            available_templates = CATEGORY_TASKS[category]
            selected_templates = random.sample(
                available_templates, min(num_samples, len(available_templates))
            )

            for template in selected_templates:
                task_index += 1
                tasks.append(
                    GenerationTask(
                        stock=stock,
                        category=category,
                        task_template=template,
                        system_prompt=system_prompt,
                        category_text=category_texts.get(category, ""),
                        sector_snapshots=sector_snapshots,
                        task_index=task_index,
                        total_tasks=0,  # Will be set later
                    )
                )

    # Shuffle and limit
    random.shuffle(tasks)
    tasks = tasks[:target_samples]

    # Update task indices
    for i, task in enumerate(tasks):
        task.task_index = i + 1
        task.total_tasks = len(tasks)

    return tasks


def provider_rotation(providers: List[str]) -> Iterable[str]:
    """Rotate through providers."""
    idx = 0
    while True:
        yield providers[idx % len(providers)]
        idx += 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate diverse synthetic conversations with balanced coverage"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="Target number of new conversations to generate",
    )
    parser.add_argument(
        "--providers",
        type=str,
        default="groq,cerebras,gemini",
        help="Comma-separated provider list",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_FILE, help="Output file path"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of parallel workers"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip API calls; show what would be generated",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("DIVERSE CONVERSATION GENERATOR")
    print("=" * 70)
    print()

    # Load resources
    print("Loading resources...")
    system_prompt = load_text(SYSTEM_PROMPT_FILE)
    if not system_prompt:
        raise FileNotFoundError(f"System prompt not found at {SYSTEM_PROMPT_FILE}")

    category_texts = {key: load_text(path) for key, path in CATEGORY_FILES.items()}

    seed_data = load_seed_data()
    stock_profiles = [
        s for s in seed_data.get("stock_profiles", []) if not s.get("error")
    ]
    sector_snapshots = seed_data.get("sector_snapshots", {})

    if not stock_profiles:
        # Fall back to tickers file
        tickers = load_tickers()
        stock_profiles = tickers if tickers else []

    print(f"  Loaded {len(stock_profiles)} stock profiles")
    print(f"  Loaded {len(category_texts)} category prompts")
    print()

    # Load existing data for deduplication
    print("Analyzing existing data...")
    existing_data = load_jsonl(args.output)
    existing_hashes = get_existing_hashes(existing_data)
    existing_coverage = analyze_coverage(existing_data)

    print(f"  Existing samples: {len(existing_data)}")
    print(f"  Unique hashes: {len(existing_hashes)}")
    print(f"  Stocks covered: {len(existing_coverage['stocks'])}")
    print(f"  Categories covered: {len(existing_coverage['categories'])}")
    print()

    # Parse providers
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]

    # Validate API keys
    valid_providers = []
    for provider in providers:
        if provider not in PROVIDER_ENDPOINTS:
            print(f"  Warning: Unknown provider '{provider}', skipping")
            continue
        key_env = PROVIDER_ENDPOINTS[provider]["key_env"]
        if os.getenv(key_env):
            valid_providers.append(provider)
            print(f"  ✓ {provider} configured")
        else:
            print(f"  ✗ {provider} missing API key ({key_env})")

    if not valid_providers:
        raise RuntimeError("No valid providers configured. Set API keys in .env file.")

    providers = valid_providers
    print()

    # Create balanced task list
    print("Creating balanced task list...")
    tasks = create_balanced_task_list(
        stock_profiles=stock_profiles,
        category_texts=category_texts,
        system_prompt=system_prompt,
        sector_snapshots=sector_snapshots,
        existing_coverage=existing_coverage,
        target_samples=args.samples,
    )

    # Show distribution
    task_by_category = defaultdict(int)
    task_by_sector = defaultdict(int)
    for task in tasks:
        task_by_category[task.category] += 1
        task_by_sector[task.stock.get("sector", "unknown")] += 1

    print(f"\nTask distribution by category:")
    for cat, count in sorted(task_by_category.items()):
        print(f"  {cat}: {count}")

    print(f"\nTask distribution by sector:")
    for sector, count in sorted(task_by_sector.items(), key=lambda x: -x[1]):
        print(f"  {sector}: {count}")

    print(f"\nTotal tasks queued: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Providers: {', '.join(providers)}")
    print()

    if args.dry_run:
        print("DRY RUN - No API calls made")
        print(f"Would generate {len(tasks)} conversations")
        return

    # Generate conversations
    generated = 0
    skipped = 0
    errors = []

    provider_gen = provider_rotation(providers)

    # Open file for appending
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Submit tasks with rotating providers
        futures = {}
        for task in tasks:
            provider = next(provider_gen)
            future = executor.submit(process_task, task, provider, existing_hashes)
            futures[future] = (task, provider)

        # Process results as they complete
        with args.output.open("a") as writer:
            for future in as_completed(futures):
                task, provider = futures[future]
                result, error = future.result()

                if error:
                    print(f"  -> Skipped: {error[:80]}")
                    skipped += 1
                    errors.append(error)
                elif result:
                    writer.write(json.dumps(result) + "\n")
                    writer.flush()
                    generated += 1

                    if generated % 50 == 0:
                        print(
                            f"\n  Progress: {generated} generated, {skipped} skipped\n"
                        )

    # Summary
    print()
    print("=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)
    print()
    print(f"Generated: {generated} conversations")
    print(f"Skipped: {skipped}")
    print(f"Output: {args.output}")
    print()

    # Final counts
    final_data = load_jsonl(args.output)
    print(f"Total samples in file: {len(final_data)}")

    if errors:
        print(f"\nFirst 5 errors:")
        for err in errors[:5]:
            print(f"  - {err[:100]}")


if __name__ == "__main__":
    main()
