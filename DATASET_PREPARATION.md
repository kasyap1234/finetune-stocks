# Dataset Preparation Guide for ERNIE Indian Stock Fine-tuning

## Overview

This guide walks you through preparing the complete dataset for fine-tuning the ERNIE 4.5 model on Indian stock market fundamentals.

## Prerequisites

- Python 3.8+
- Virtual environment (venv)
- API keys from at least one provider (Groq, Cerebras, or Gemini)

## Step 1: API Key Setup

### Supported Providers

| Provider | Model | Cost | Speed | Notes |
|----------|-------|------|-------|-------|
| **Groq** | llama-3.3-70b-versatile | Free | ⚡ Very Fast | **Recommended** |
| **Cerebras** | llama3.1-70b | Free Tier | ⚡ Very Fast | Good alternative |
| **Gemini** | gemini-1.5-flash | Free | ⚡ Fast | Google's free tier |

### Get Your API Keys

**Groq (Recommended):**
1. Visit https://console.groq.com
2. Sign up for free
3. Navigate to API keys section
4. Copy your API key

**Cerebras:**
1. Visit https://www.cerebras.ai
2. Sign up
3. Get your API key from dashboard

**Gemini:**
1. Visit https://aistudio.google.com/apikey
2. Create new API key
3. Copy the key

## Step 2: Environment Setup

Run the automated setup script:

```bash
cd fine-tuning
chmod +x setup_env.sh
./setup_env.sh
```

The script will:
- Prompt you for API keys
- Create `.env` file with your credentials
- Create Python virtual environment
- Display next steps

### Manual Setup (Alternative)

Create a `.env` file in the `fine-tuning` directory:

```bash
cat > .env << 'EOF'
GROQ_API_KEY=your_groq_key_here
CEREBRAS_API_KEY=your_cerebras_key_here
GEMINI_API_KEY=your_gemini_key_here
EOF
```

Then activate the environment:

```bash
source venv/bin/activate
pip install -r ../requirements.txt
```

## Step 3: Dataset Generation Pipeline

### Stage 1: Fetch Stock Fundamentals

Fetches real market data for Nifty 50 stocks:

```bash
python3 scripts/fetch_fundamentals.py
```

**Output:** `data/raw_fundamentals/` directory with stock data
**Time:** 2-3 minutes

### Stage 2: Generate Conversation Templates

Creates base conversations from stock data:

```bash
python3 scripts/generate_conversations.py
```

**Output:** `data/conversations.jsonl` (~500-1000 conversations)
**Time:** < 1 minute

### Stage 3: Generate Synthetic Data

Uses LLM APIs to create diverse, high-quality conversations:

```bash
# Generate 500 conversations (recommended starting point)
python3 scripts/generate_synthetic.py --samples 500

# Or generate more for better model quality
python3 scripts/generate_synthetic.py --samples 2000 --providers groq,cerebras
```

**Parameters:**
- `--samples N`: Number of conversations to generate (default: 100)
- `--providers P1,P2,P3`: Comma-separated provider list (rotates between them)
- `--output FILE`: Output file path
- `--dry-run`: Preview prompts without API calls

**Output:** `data/raw_conversations.jsonl`
**Time:** Depends on sample count (roughly 10-15 seconds per conversation with free APIs)

**Estimated times:**
- 100 samples: ~15-30 minutes
- 500 samples: ~1-2 hours
- 1000+ samples: 3+ hours

### Stage 4: Filter & Validate Data (Multi-Stage Filtering)

Enhanced multi-stage filtering pipeline:

```bash
python3 scripts/quality_filter.py
```

**Multi-Stage Filters:**

1. **Schema Validation**: Validates ShareGPT format
2. **Quality Filtering**:
   - Minimum 120 words
   - Maximum token count (4096 tokens to prevent overflow)
   - Investment advice quality checks (no absolute guarantees)
   - Indian market terminology validation
3. **Diversity Filtering**:
   - Semantic similarity detection (removes near-duplicates)
   - Cosine similarity threshold: 0.85
4. **Factual Validation**:
   - Indian market context keywords (NSE, BSE, RBI, etc.)
   - Reasoning structure (steps, conclusions)
   - Numerical data format validation
   - Financial terminology checks

**Output:** `data/filtered_conversations.jsonl`
**Sample output:**
```
=== Filter Summary ===
Total              : 500
Kept               : 425
Dropped - Schema   : 5
Dropped - Short    : 20
Dropped - Tokens   : 10
Dropped - Keywords : 15
Dropped - Guarantees: 8
Dropped - Similarity: 12
Dropped - Factual  : 5
Dropped - Duplicates: 5
```

**Options:**
- `--no-semantic`: Disable semantic similarity (faster, less thorough)
- `--no-tokenizer`: Disable token counting (uses word estimate)

### Stage 5: Merge Datasets

Combine template and synthetic conversations:

```bash
python3 scripts/merge_datasets.py --generate-sample
```

**Features:**
- Merges `data/conversations.jsonl` (templates) and `data/filtered_conversations.jsonl` (synthetic)
- Deduplicates across both sources
- Adds metadata tags (`_source: "template"` or `"synthetic"`)
- Generates `data/sample_100.jsonl` for human review (if `--generate-sample` flag used)

**Output:** `data/merged_conversations.jsonl`

### Stage 6: Balance Dataset

Ensure balanced coverage across stocks, sectors, and categories:

```bash
python3 scripts/balance_dataset.py
```

**Balancing Strategy:**
- Stock coverage: Minimum samples per stock
- Sector balance: Balanced across sectors (IT, Financials, Consumer, etc.)
- Category balance: Balanced across conversation types
- Source balance: Maintains template/synthetic ratio

**Output:** `data/balanced_conversations.jsonl` and `data/balance_stats.json`

**Parameters:**
- `--min-stock N`: Minimum samples per stock (default: 2)
- `--min-sector N`: Minimum samples per sector (default: 10)
- `--min-category N`: Minimum samples per category (default: 20)

### Stage 7: Generate Dataset Statistics

Comprehensive dataset analysis:

```bash
python3 scripts/dataset_stats.py
```

**Statistics Generated:**
- Volume metrics (total samples, tokens, average length)
- Distribution (by stock, sector, category, source)
- Coverage metrics (stocks/sectors/categories covered)
- Training readiness (samples within token limit)

**Output:**
- `data/dataset_stats.json`: Detailed statistics in JSON
- `data/dataset_report.md`: Human-readable markdown report

### Stage 8: Prepare Training Dataset

Final preparation with stratified split and statistics:

```bash
python3 scripts/prepare_dataset.py --val-ratio 0.1
```

**Features:**
- Token limit filtering (removes samples exceeding 4096 tokens)
- Stratified train/val split (maintains category balance)
- Comprehensive statistics generation
- Early format standardization

**Parameters:**
- `--val-ratio N`: Validation split ratio (default: 0.1)
- `--seed N`: Random seed for reproducibility (default: 42)
- `--max-samples N`: Cap total samples (useful for testing)

**Output:**
- `data/train.jsonl`: Training set (~90% of balanced data)
- `data/val.jsonl`: Validation set (~10% of balanced data)
- `data/preparation_stats.json`: Preparation statistics

**Format:**
```json
{"text": "User: What is the valuation of TCS?\nAssistant: TCS trades at...\n</s>"}
```

## Complete Pipeline Script

Run all steps automatically:

```bash
cd fine-tuning
./quickstart.sh
```

This will:
1. ✓ Install dependencies
2. ✓ Fetch fundamentals (2-3 min)
3. ✓ Generate conversations (< 1 min)
4. ✓ Ask if you want to start fine-tuning

## Dataset Quality Checks

### Inspect Generated Data

Check a sample of the generated conversations:

```bash
python3 scripts/inspect_data.py
```

This shows:
- Sample conversations
- Distribution statistics
- Average conversation length
- Keyword frequency

### Spot Check Quality

Manually review quality:

```bash
python3 scripts/spot_check.py
```

Shows random samples from each stage for manual review.

## Dataset Configuration

Edit `config.yaml` to customize:

```yaml
data:
  dataset_file: "data/conversations.jsonl"
  text_field: "text"
  val_split_ratio: 0.1      # 10% validation
  max_samples: null          # Use all samples
```

## Troubleshooting

### API Errors

**Rate Limit Error (429):**
- Script auto-retries with exponential backoff
- Use multiple providers: `--providers groq,cerebras,gemini`
- Reduce `--samples` or increase wait time

**Invalid API Key:**
```
RuntimeError: Missing API key: set GROQ_API_KEY to use groq
```
- Verify key is correct: `echo $GROQ_API_KEY`
- Check it's in `.env` file
- Source the file: `source .env`

**No data generated:**
- Check internet connectivity
- Verify API key permissions
- Try a single sample first: `--samples 1 --dry-run`

### Data Issues

**Very low quality filter rate:**
- API provider may be generating low-quality data
- Try different provider: `--providers cerebras`
- Check system prompt: `cat prompts/system_prompt.txt`

**Too few samples after filtering:**
- Generate more raw conversations
- Relax filtering criteria in `quality_filter.py`
- Review filtered_conversations.jsonl for patterns

## Performance Tips

1. **Use multiple providers** to avoid rate limits:
   ```bash
   python3 scripts/generate_synthetic.py --samples 1000 --providers groq,cerebras,gemini
   ```

2. **Start small**: Generate 100 samples first, verify quality, then scale up

3. **Parallel generation**: Run script in background:
   ```bash
   nohup python3 scripts/generate_synthetic.py --samples 2000 > generation.log 2>&1 &
   ```

4. **Check progress**:
   ```bash
   tail -f generation.log
   wc -l data/raw_conversations.jsonl
   ```

## Dataset Specifications for Fine-tuning

**Recommended dataset size:**
- **Minimum:** 500 conversations (25,000-50,000 tokens)
- **Recommended:** 1000-2000 conversations (50,000-150,000 tokens)
- **For high quality:** 2000+ conversations

**Data format:** JSONL (JSON Lines)
```json
{"text": "User: <query>\nAssistant: <response>\n</s>"}
{"text": "User: <query>\nAssistant: <response>\n</s>"}
```

**Train/Val split:** 90/10 (can adjust in `prepare_dataset.py`)

## Next Steps

After dataset preparation:

1. **Fine-tune model:**
   ```bash
   python3 scripts/finetune.py
   ```

2. **Evaluate model:**
   ```bash
   python3 scripts/evaluate_model.py
   ```

3. **Test inference:**
   ```bash
   python3 scripts/inference.py --prompt "Analyze TCS stock"
   ```

## File Structure

```
fine-tuning/
├── data/
│   ├── nifty50_tickers.json           # Nifty 50 stock list
│   ├── raw_fundamentals/              # Fetched stock data
│   ├── seed_data.json                 # Generated by generate_seed_data.py
│   ├── conversations.jsonl            # Template conversations (Stage 2)
│   ├── raw_conversations.jsonl        # LLM-generated raw data (Stage 3)
│   ├── filtered_conversations.jsonl   # After quality filter (Stage 4)
│   ├── merged_conversations.jsonl     # Merged template + synthetic (Stage 5)
│   ├── sample_100.jsonl               # Sample for human review
│   ├── balanced_conversations.jsonl   # Balanced dataset (Stage 6)
│   ├── balance_stats.json             # Balancing statistics
│   ├── dataset_stats.json             # Comprehensive statistics (Stage 7)
│   ├── dataset_report.md              # Statistics report
│   ├── train.jsonl                    # Final training set (Stage 8)
│   ├── val.jsonl                      # Final validation set (Stage 8)
│   └── preparation_stats.json         # Preparation statistics
│
├── scripts/
│   ├── fetch_fundamentals.py          # Stage 1
│   ├── generate_conversations.py      # Stage 2
│   ├── generate_seed_data.py          # Seed data generation
│   ├── generate_synthetic.py          # Stage 3
│   ├── quality_filter.py              # Stage 4 (Enhanced)
│   ├── merge_datasets.py              # Stage 5 (NEW)
│   ├── balance_dataset.py             # Stage 6 (NEW)
│   ├── dataset_stats.py               # Stage 7 (NEW)
│   ├── prepare_dataset.py             # Stage 8 (Enhanced)
│   ├── inspect_data.py                # Data inspection
│   └── spot_check.py                  # Quality review
│
├── prompts/
│   ├── system_prompt.txt              # LLM system prompt
│   └── category_prompts/              # Category-specific guidance
│
├── config.yaml                        # Configuration
├── setup_env.sh                       # This script
└── DATASET_PREPARATION.md             # This guide
```

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the script docstrings
3. Inspect intermediate files in `data/` directory
4. Check system_prompt.txt for expected output format

---

**Last Updated:** 2024
**ERNIE Version:** 4.5-21B-A3B-Thinking

