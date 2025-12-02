# Quick Start Commands Reference

## Pre-flight Checklist

- [ ] API keys obtained from provider(s)
- [ ] Python 3.8+ installed
- [ ] `.env` file created with API keys
- [ ] Virtual environment ready

## One-Command Quick Start

```bash
cd fine-tuning
./quickstart.sh
```

This runs the complete pipeline and asks if you want to start fine-tuning.

## Step-by-Step Commands

### 1️⃣ Setup (First Time Only)

```bash
cd fine-tuning

# Option A: Automated setup (interactive)
chmod +x setup_env.sh
./setup_env.sh

# Option B: Manual setup
python3 -m venv venv
source venv/bin/activate
pip install -r ../requirements.txt

# Create .env file with your API keys
cat > .env << 'EOF'
GROQ_API_KEY=your_key_here
CEREBRAS_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
EOF
```

### 2️⃣ Fetch Stock Fundamentals

```bash
cd fine-tuning
source venv/bin/activate
python3 scripts/fetch_fundamentals.py
```

**Output:** Stock data in `data/raw_fundamentals/`  
**Time:** 2-3 minutes

### 3️⃣ Generate Conversation Templates

```bash
python3 scripts/generate_conversations.py
```

**Output:** `data/conversations.jsonl` (basic conversations)  
**Time:** < 1 minute

### 4️⃣ Generate Synthetic Data (Using APIs)

```bash
# Quick test (10 conversations)
python3 scripts/generate_synthetic.py --samples 10

# Recommended size (500 conversations)
python3 scripts/generate_synthetic.py --samples 500

# Large dataset (2000+ conversations for better quality)
python3 scripts/generate_synthetic.py --samples 2000 --providers groq,cerebras

# With multiple providers (avoid rate limits)
python3 scripts/generate_synthetic.py --samples 1000 --providers groq,cerebras,gemini

# Preview mode (no API calls)
python3 scripts/generate_synthetic.py --samples 10 --dry-run
```

**Parameters:**
- `--samples N`: Number of conversations (default: 100)
- `--providers P1,P2,P3`: Comma-separated list of providers
- `--output FILE`: Custom output path
- `--dry-run`: Show prompts without API calls

### 5️⃣ Filter & Validate (Multi-Stage)

```bash
# Full filtering with semantic similarity and token counting
python3 scripts/quality_filter.py

# Faster filtering (skip semantic similarity)
python3 scripts/quality_filter.py --no-semantic

# Skip tokenizer (uses word estimate)
python3 scripts/quality_filter.py --no-tokenizer
```

**Output:** `data/filtered_conversations.jsonl` (high-quality data)  
**Shows:** Multi-stage filter statistics (schema, quality, diversity, factual)

### 6️⃣ Merge Datasets

```bash
# Merge template + synthetic, generate sample for review
python3 scripts/merge_datasets.py --generate-sample

# Merge without sample generation
python3 scripts/merge_datasets.py
```

**Output:** 
- `data/merged_conversations.jsonl` (merged dataset)
- `data/sample_100.jsonl` (sample for review, if `--generate-sample` used)

### 7️⃣ Balance Dataset

```bash
# Standard balancing
python3 scripts/balance_dataset.py

# Custom minimums
python3 scripts/balance_dataset.py --min-stock 3 --min-sector 15 --min-category 25
```

**Output:** 
- `data/balanced_conversations.jsonl` (balanced dataset)
- `data/balance_stats.json` (balancing statistics)

### 8️⃣ Generate Statistics

```bash
python3 scripts/dataset_stats.py
```

**Output:**
- `data/dataset_stats.json` (detailed statistics)
- `data/dataset_report.md` (human-readable report)

### 9️⃣ Prepare Training Dataset

```bash
# Standard split (90% train, 10% val) with stratified sampling
python3 scripts/prepare_dataset.py

# Custom validation ratio
python3 scripts/prepare_dataset.py --val-ratio 0.15

# Limit samples for testing
python3 scripts/prepare_dataset.py --max-samples 100
```

**Output:** 
- `data/train.jsonl` (training set)
- `data/val.jsonl` (validation set)
- `data/preparation_stats.json` (preparation statistics)

## Data Inspection Commands

### View Sample Conversations

```bash
# Inspect final prepared dataset
python3 scripts/inspect_data.py

# Spot check quality
python3 scripts/spot_check.py

# Count samples at each stage
wc -l data/conversations.jsonl
wc -l data/raw_conversations.jsonl
wc -l data/filtered_conversations.jsonl
wc -l data/train.jsonl
wc -l data/val.jsonl
```

### Manual Inspection

```bash
# Look at first conversation
head -1 data/conversations.jsonl | python3 -m json.tool

# Count total tokens (approximate)
python3 -c "import json; convs = [json.loads(l) for l in open('data/train.jsonl')]; \
print(f'Train samples: {len(convs)}'); \
print(f'Est. tokens: {sum(len(c[\"text\"].split()) for c in convs) * 1.3}')"
```

## Next Steps: Fine-tuning

After dataset is ready:

```bash
# Run fine-tuning (will take 8-12 hours)
python3 scripts/finetune.py

# Monitor training (in another terminal)
tail -f outputs/ernie-indian-stocks/training.log

# Evaluate model
python3 scripts/evaluate_model.py

# Test inference
python3 scripts/inference.py --prompt "Analyze TCS stock"

# Start interactive chat
python3 scripts/inference.py
```

## Common Workflows

### Minimal Dataset (Quick Testing)
```bash
# ~30 minutes total
python3 scripts/fetch_fundamentals.py
python3 scripts/generate_conversations.py
python3 scripts/generate_synthetic.py --samples 100
python3 scripts/quality_filter.py
python3 scripts/prepare_dataset.py
```

### Production Quality (Full Dataset)
```bash
# ~2-3 hours total
python3 scripts/fetch_fundamentals.py
python3 scripts/generate_conversations.py
python3 scripts/generate_synthetic.py --samples 2000 --providers groq,cerebras,gemini
python3 scripts/quality_filter.py
python3 scripts/prepare_dataset.py
```

### Resume from Filtered Data
```bash
# If you already have filtered_conversations.jsonl
python3 scripts/prepare_dataset.py

# Then proceed to fine-tuning
python3 scripts/finetune.py
```

## Troubleshooting Commands

### Check API Keys
```bash
source .env
echo "Groq: $GROQ_API_KEY"
echo "Cerebras: $CEREBRAS_API_KEY"
echo "Gemini: $GEMINI_API_KEY"
```

### Test Single API Call
```bash
# Test Groq (no data generation, just API test)
python3 scripts/generate_synthetic.py --samples 1 --providers groq
```

### Check Venv Activation
```bash
# Should show path in venv
which python3
# Should be: /root/finetuning/fine-tuning/venv/bin/python3
```

### View Generation Logs
```bash
# If running in background
tail -f generation.log

# Count generated conversations
wc -l data/raw_conversations.jsonl
```

### Reset Data (Start Over)
```bash
# Remove generated data files
rm -f data/conversations.jsonl
rm -f data/raw_conversations.jsonl
rm -f data/filtered_conversations.jsonl
rm -f data/train.jsonl
rm -f data/val.jsonl

# Restart from step 2
python3 scripts/generate_conversations.py
```

## Environment Variables

### View Current Setup
```bash
env | grep -E "(GROQ|CEREBRAS|GEMINI|CUDA|DEVICE)"
```

### Temporary Overrides
```bash
# Use different provider
GROQ_API_KEY="" python3 scripts/generate_synthetic.py --providers cerebras

# Set device
DEVICE=cpu python3 scripts/generate_synthetic.py

# Use specific seed
python3 scripts/prepare_dataset.py --seed 123
```

## Performance Tips

### Speed Up Generation
```bash
# Use multiple providers to rotate API calls
python3 scripts/generate_synthetic.py --samples 1000 --providers groq,cerebras,gemini

# Run in background
nohup python3 scripts/generate_synthetic.py --samples 2000 > gen.log 2>&1 &

# Monitor progress
watch -n 5 'wc -l data/raw_conversations.jsonl'
```

### Parallel Processing
```bash
# In one terminal: generate data
python3 scripts/generate_synthetic.py --samples 2000 --providers groq

# In another terminal: monitor
tail -f gen.log

# When done, process in parallel
python3 scripts/quality_filter.py &
python3 scripts/inspect_data.py &
```

## Expected Output

```
Stage 1: Fetch Fundamentals
✓ Loaded fundamentals for 50 stocks
Output: data/raw_fundamentals/fundamentals_2024-12-02.json

Stage 2: Generate Conversations
✓ Generated 600 conversations (12 per stock)
Output: data/conversations.jsonl

Stage 3: Generate Synthetic (500 samples)
[450/500] TCS :: analytical_reasoning via groq
[451/500] INFY :: comparative_analysis via cerebras
✓ Generated 500 conversations
Output: data/raw_conversations.jsonl

Stage 4: Filter & Validate
=== Filter Summary ===
Total        : 500
Kept         : 425
Short        : 45
Schema       : 15
Keywords     : 10
Duplicates   : 5
Output: data/filtered_conversations.jsonl

Stage 5: Prepare Dataset
Total samples : 425
Train samples : 382 -> data/train.jsonl
Val samples   : 43 -> data/val.jsonl

✓ Dataset ready for fine-tuning!
```

## Need Help?

See full documentation:
- **API Setup:** [API_SETUP.md](API_SETUP.md)
- **Detailed Guide:** [DATASET_PREPARATION.md](DATASET_PREPARATION.md)
- **Configuration:** [config.yaml](config.yaml)
- **System Prompt:** [prompts/system_prompt.txt](prompts/system_prompt.txt)

---

**Total time:** 2-3 hours for complete dataset
**API cost:** FREE (using free tier APIs)

