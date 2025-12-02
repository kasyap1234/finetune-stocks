"""
Data inspection utility to analyze the generated dataset.
Useful for verifying data quality before fine-tuning.
"""

import json
from pathlib import Path
from collections import defaultdict, Counter
import statistics

# Setup paths
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR.parent / "data"
CONVERSATIONS_FILE = DATA_DIR / "conversations.jsonl"
TICKERS_FILE = DATA_DIR / "nifty50_tickers.json"


def load_conversations(file_path: Path) -> list:
    """Load conversations from JSONL file."""
    conversations = []
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip():
                conversations.append(json.loads(line))
    return conversations


def load_tickers(file_path: Path) -> dict:
    """Load ticker information."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return {stock['ticker']: stock for stock in data['nifty50_stocks']}


def analyze_conversations(conversations: list) -> dict:
    """Analyze conversation dataset."""
    stats = {
        'total_conversations': len(conversations),
        'total_turns': 0,
        'total_tokens': 0,
        'turn_counts': defaultdict(int),
        'turn_lengths': [],
        'conversation_lengths': [],
        'stocks_mentioned': Counter(),
        'sectors_mentioned': Counter(),
        'topics': Counter(),
    }
    
    for conv in conversations:
        turns = conv.get('conversations', [])
        stats['total_turns'] += len(turns)
        stats['turn_counts'][len(turns)] += 1
        stats['conversation_lengths'].append(len(turns))
        
        for turn in turns:
            value = turn.get('value', '')
            word_count = len(value.split())
            stats['turn_lengths'].append(word_count)
            stats['total_tokens'] += word_count
            
            # Extract mentions
            value_lower = value.lower()
            for ticker_symbol in ['tcs', 'infosys', 'wipro', 'reliance', 'hdfc', 'icici', 
                                   'hdfc bank', 'axis', 'sbi', 'kotak', 'bajaj']:
                if ticker_symbol in value_lower:
                    stats['stocks_mentioned'][ticker_symbol] += 1
            
            # Topic detection (simple keyword matching)
            if any(word in value_lower for word in ['valuation', 'p/e', 'pe ratio', 'fair value']):
                stats['topics']['Valuation'] += 1
            elif any(word in value_lower for word in ['sector', 'compare', 'peer']):
                stats['topics']['Sector Analysis'] += 1
            elif any(word in value_lower for word in ['performance', 'historical', 'trend']):
                stats['topics']['Historical Analysis'] += 1
            elif any(word in value_lower for word in ['profit', 'revenue', 'roe', 'fundamental']):
                stats['topics']['Fundamentals'] += 1
            else:
                stats['topics']['Other'] += 1
    
    return stats


def print_analysis(stats: dict):
    """Print analysis results."""
    print("=" * 70)
    print("Dataset Analysis Report")
    print("=" * 70)
    print()
    
    print("📊 Overview Statistics")
    print("-" * 70)
    print(f"Total conversations:        {stats['total_conversations']:,}")
    print(f"Total turns/exchanges:      {stats['total_turns']:,}")
    print(f"Estimated tokens:           {stats['total_tokens']:,}")
    print(f"Avg turns per conversation: {stats['total_turns'] / stats['total_conversations']:.2f}")
    print()
    
    print("📈 Conversation Structure")
    print("-" * 70)
    if stats['turn_counts']:
        for num_turns in sorted(stats['turn_counts'].keys()):
            count = stats['turn_counts'][num_turns]
            percentage = (count / stats['total_conversations']) * 100
            print(f"  {num_turns}-turn conversations: {count:,} ({percentage:.1f}%)")
    print()
    
    print("💬 Turn Lengths (words per turn)")
    print("-" * 70)
    if stats['turn_lengths']:
        avg_length = statistics.mean(stats['turn_lengths'])
        min_length = min(stats['turn_lengths'])
        max_length = max(stats['turn_lengths'])
        median_length = statistics.median(stats['turn_lengths'])
        print(f"  Average words per turn:   {avg_length:.0f}")
        print(f"  Median words per turn:    {median_length:.0f}")
        print(f"  Min words per turn:       {min_length}")
        print(f"  Max words per turn:       {max_length}")
    print()
    
    print("📍 Top Mentioned Stocks")
    print("-" * 70)
    for stock, count in stats['stocks_mentioned'].most_common(10):
        print(f"  {stock.upper():20} {count:4} mentions")
    print()
    
    print("🏷️  Topic Distribution")
    print("-" * 70)
    total_topics = sum(stats['topics'].values())
    for topic in sorted(stats['topics'].keys(), key=lambda x: stats['topics'][x], reverse=True):
        count = stats['topics'][topic]
        percentage = (count / total_topics) * 100
        bar = "█" * int(percentage / 5)
        print(f"  {topic:20} {count:5} ({percentage:5.1f}%) {bar}")
    print()
    
    print("✅ Quality Checks")
    print("-" * 70)
    
    # Check 1: Diversity
    unique_stocks = len(stats['stocks_mentioned'])
    if unique_stocks > 20:
        print("  ✓ Good diversity of stocks mentioned")
    else:
        print("  ⚠ Low diversity - could use more stock variety")
    
    # Check 2: Length distribution
    if stats['turn_lengths']:
        short_turns = sum(1 for l in stats['turn_lengths'] if l < 20)
        long_turns = sum(1 for l in stats['turn_lengths'] if l > 200)
        short_pct = (short_turns / len(stats['turn_lengths'])) * 100
        long_pct = (long_turns / len(stats['turn_lengths'])) * 100
        
        if short_pct > 5 and long_pct > 5:
            print("  ✓ Good variation in response lengths")
        else:
            print("  ⚠ Limited variation in response lengths")
    
    # Check 3: Topic balance
    topic_counts = list(stats['topics'].values())
    if len(topic_counts) > 1:
        topic_std = statistics.stdev(topic_counts) if len(topic_counts) > 1 else 0
        topic_mean = statistics.mean(topic_counts)
        if topic_std / topic_mean < 0.5:
            print("  ✓ Balanced topic distribution")
        else:
            print("  ⚠ Unbalanced topics - some topics over-represented")
    
    print()
    print("=" * 70)
    print("Recommendations for Fine-tuning")
    print("=" * 70)
    
    if stats['total_conversations'] < 1000:
        print("⚠️  Dataset size is small. Consider generating more conversations")
        print("   for better training results.")
    elif stats['total_conversations'] < 5000:
        print("✓ Dataset size is reasonable for fine-tuning.")
    else:
        print("✓ Dataset size is good for comprehensive fine-tuning.")
    
    if stats['total_tokens'] < 500000:
        print("⚠️  Total tokens is lower than typical (~500K-1M recommended).")
    else:
        print("✓ Token count is sufficient for fine-tuning.")
    
    print()


def sample_conversations(conversations: list, num_samples: int = 5):
    """Print sample conversations."""
    print("=" * 70)
    print(f"Sample Conversations (showing {min(num_samples, len(conversations))} of {len(conversations)})")
    print("=" * 70)
    print()
    
    import random
    samples = random.sample(conversations, min(num_samples, len(conversations)))
    
    for i, conv in enumerate(samples, 1):
        print(f"Sample {i}:")
        print("-" * 70)
        for turn in conv.get('conversations', []):
            role = "User: " if turn.get('from') == 'human' else "Assistant: "
            value = turn.get('value', '')
            
            # Truncate long responses for readability
            if len(value) > 300:
                value = value[:300] + "..."
            
            print(f"{role}{value}")
            print()
        print()


def main():
    """Main inspection function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Inspect and analyze conversation dataset")
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of sample conversations to show"
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=CONVERSATIONS_FILE,
        help="Path to conversations JSONL file"
    )
    
    args = parser.parse_args()
    
    # Check if file exists
    if not args.file.exists():
        print(f"Error: Dataset file not found: {args.file}")
        print("\nPlease run generate_conversations.py first:")
        print("  python3 scripts/generate_conversations.py")
        return
    
    print()
    
    # Load and analyze
    print(f"Loading conversations from {args.file}...")
    conversations = load_conversations(args.file)
    
    print(f"Loaded {len(conversations)} conversations\n")
    
    # Analyze
    stats = analyze_conversations(conversations)
    print_analysis(stats)
    
    # Show samples
    if args.samples > 0:
        sample_conversations(conversations, args.samples)


if __name__ == "__main__":
    main()

