# 🎯 Dataset Preparation for ERNIE Indian Stock Market Fine-tuning

Welcome! This guide will help you prepare a high-quality dataset for fine-tuning ERNIE 4.5 on Indian stock market fundamentals.

## 📋 What You'll Need

### API Keys (Choose at least ONE)
- **Groq** (⭐ Recommended) - Free, fast, no credit card
- **Cerebras** - Free, good alternative  
- **Google Gemini** - Free tier available

### Hardware & Software
- Python 3.8+
- Virtual environment (we'll create it)
- Optional: GPU for faster training (NVIDIA 24GB+ VRAM recommended)

## 🚀 Quick Start (5 Minutes)

### 1. Get Your First API Key

Choose ONE (Groq recommended):

**Groq:**
1. Go to https://console.groq.com
2. Sign up → Create API key → Copy it
3. Save somewhere safe

### 2. Setup Environment

```bash
cd /root/finetuning/fine-tuning

# Run interactive setup
chmod +x setup_env.sh
./setup_env.sh
```

The script will:
- ✓ Ask for your API key
- ✓ Create `.env` file
- ✓ Setup Python environment
- ✓ Show next steps

### 3. Choose Your Dataset Size

```bash
# Small (quick test - 15-30 min)
python3 scripts/generate_synthetic.py --samples 100

# Medium (recommended - 1-2 hours) ⭐
python3 scripts/generate_synthetic.py --samples 500

# Large (high quality - 3+ hours)
python3 scripts/generate_synthetic.py --samples 2000 --providers groq,cerebras
```

### 4. Run Full Pipeline

```bash
./quickstart.sh
```

This will:
1. Fetch stock fundamentals (2-3 min)
2. Generate base conversations (< 1 min)
3. Ask if you want to start fine-tuning

## 📚 Complete Documentation

### **Start Here** → [API_SETUP.md](API_SETUP.md)
- How to get API keys
- How to configure environment variables
- Troubleshooting API issues

### **Implementation Guide** → [DATASET_PREPARATION.md](DATASET_PREPARATION.md)
- Complete pipeline explanation
- Stage-by-stage walkthrough
- Quality checks and validation
- Troubleshooting all issues

### **Command Reference** → [QUICK_START_COMMANDS.md](QUICK_START_COMMANDS.md)
- Copy-paste commands for each step
- Workflow examples
- Performance optimization tips

### **Verification** → [DATASET_CHECKLIST.md](DATASET_CHECKLIST.md)
- Track your progress
- Verify each stage
- Quality assurance checks
- Pre-training verification

## 🔄 The Pipeline (5 Stages)

```
Stage 1: Fetch Fundamentals
   ↓ (Stock market data)
   │
Stage 2: Generate Conversations  
   ↓ (Template Q&As)
   │
Stage 3: Generate Synthetic Data ← API KEYS USED HERE
   ↓ (LLM-generated conversations)
   │
Stage 4: Filter & Validate
   ↓ (Remove duplicates, ensure quality)
   │
Stage 5: Prepare Training Dataset
   ↓
✅ Ready for Fine-tuning!
```

### Estimated Timeline

| Stage | Time | Input | Output |
|-------|------|-------|--------|
| 1. Fundamentals | 2-3 min | Nifty 50 tickers | Stock data |
| 2. Conversations | < 1 min | Stock data | Template Q&As |
| 3. Synthetic* | 1-3 hrs | API calls | Raw conversations |
| 4. Filter | < 1 min | Raw data | Validated data |
| 5. Prepare | < 1 min | Validated | Train/Val sets |

\* Depends on sample count and API speed

## 💰 Cost Analysis

| Provider | Cost | Best For |
|----------|------|----------|
| Groq | **FREE** | Primary choice |
| Cerebras | **FREE** | Fallback/rotation |
| Gemini | **FREE** | Limited backup |

**Total cost: $0** 🎉 (using free tiers)

## 📊 Dataset Specifications

After preparation, you'll have:

```
data/
├── train.jsonl    ← 90% of data (use for fine-tuning)
├── val.jsonl      ← 10% of data (validation during training)
└── [intermediate files for reference]

Recommended sizes:
- Small (testing):    100-500 conversations
- Production:         1000-2000 conversations  
- Best quality:       2000-5000 conversations
```

## ✅ Validation Checklist

Before running Stage 3 (Synthetic data generation):

- [ ] API key obtained and tested
- [ ] `.env` file created
- [ ] Virtual environment activated: `source venv/bin/activate`
- [ ] Dependencies installed: `pip install -r ../requirements.txt`

Before fine-tuning:

- [ ] Train dataset created: `data/train.jsonl`
- [ ] Validation dataset created: `data/val.jsonl`
- [ ] Datasets are not empty (check with `wc -l`)
- [ ] Sample format is valid JSON

## 🔍 Quality Metrics

Your dataset quality will be measured by:

1. **Schema Validity** - Proper JSON format ✓
2. **Content Length** - Min 120 words per conversation ✓
3. **Indian Context** - References to NSE, RBI, sectors, etc. ✓
4. **Reasoning Quality** - Shows analysis steps, conclusions ✓
5. **Uniqueness** - No exact duplicates ✓

Typical filter results:
- Input: 500 raw conversations
- Output: 425 high-quality conversations
- Keep rate: **85%**

## ⚠️ Common Issues & Solutions

### "API Key Not Found"
```bash
# Check your .env file exists
cat .env

# Check key is set
echo $GROQ_API_KEY

# Should show your key, not blank
```

### "Rate Limit Error"
```bash
# Use multiple providers to rotate
python3 scripts/generate_synthetic.py --samples 500 --providers groq,cerebras,gemini

# Script auto-retries with backoff
```

### "Very Low Keep Rate"
- Check internet (some API responses may be truncated)
- Review sample: `head -1 data/raw_conversations.jsonl | python3 -m json.tool`
- Try different provider: `--providers cerebras`

### "Running Out of Space"
- Each 500 conversations ≈ 50 MB
- Delete intermediate files after each stage
- See [DATASET_PREPARATION.md](DATASET_PREPARATION.md#troubleshooting)

## 🎓 Learning Resources

### Understanding the Pipeline

1. **Stock Fundamentals** - Real market data for 50 stocks
2. **Conversation Templates** - Basic Q&A patterns
3. **Synthetic Generation** - LLMs create diverse conversations
4. **Quality Filtering** - Ensures high-quality training data
5. **Dataset Split** - Train/validation for model evaluation

### Key Files

- `system_prompt.txt` - Instructions for LLM on format expectations
- `category_prompts/` - Guidance for different conversation types
- `config.yaml` - Fine-tuning hyperparameters
- `nifty50_tickers.json` - List of stocks to include

## 📞 Getting Help

### Documentation
1. [API_SETUP.md](API_SETUP.md) - API configuration
2. [DATASET_PREPARATION.md](DATASET_PREPARATION.md) - Complete guide
3. [QUICK_START_COMMANDS.md](QUICK_START_COMMANDS.md) - Command reference
4. [DATASET_CHECKLIST.md](DATASET_CHECKLIST.md) - Progress tracking

### Verification Tools
```bash
# Inspect generated data
python3 scripts/inspect_data.py

# Spot check quality
python3 scripts/spot_check.py

# View filter summary
python3 scripts/quality_filter.py
```

### Debug Commands
```bash
# Check environment
source .env
echo $GROQ_API_KEY

# Verify files
ls -lh data/*.jsonl

# Count samples
wc -l data/*.jsonl

# Test API
python3 scripts/generate_synthetic.py --samples 1 --dry-run
```

## 🎯 Success Criteria

Your dataset is ready when:

✅ **Data Files**
- [ ] `data/train.jsonl` exists and is not empty
- [ ] `data/val.jsonl` exists and is not empty
- [ ] File sizes: train > 1 MB, val > 100 KB

✅ **Data Quality**
- [ ] Filter keep rate > 80%
- [ ] Average conversation > 200 words
- [ ] Contains Indian market context
- [ ] Spot check shows realistic content

✅ **Configuration**
- [ ] `config.yaml` is properly configured
- [ ] Model path is correct
- [ ] Hardware is ready (GPU recommended)

## 🚀 Next Steps After Dataset

Once your dataset is ready:

1. **Fine-tune the model:**
   ```bash
   python3 scripts/finetune.py
   ```
   (Takes 8-12 hours with GPU)

2. **Monitor training:**
   ```bash
   tensorboard --logdir outputs/
   ```

3. **Test inference:**
   ```bash
   python3 scripts/inference.py --prompt "Analyze TCS stock"
   ```

4. **Evaluate results:**
   ```bash
   python3 scripts/evaluate_model.py
   ```

## 📊 Expected Output

After completing all stages:

```
=== Dataset Preparation Complete ===

Stage 1: Fundamentals
✓ Loaded 50 stocks from Nifty 50

Stage 2: Conversations  
✓ Generated 600 template conversations

Stage 3: Synthetic Data
✓ Generated 500 conversations (via API)

Stage 4: Quality Filter
Total        : 500
Kept         : 425
Dropped      : 75
Keep Rate    : 85%

Stage 5: Dataset Split
Train samples: 382 (90%)
Val samples  : 43 (10%)

📊 Dataset Statistics:
- Total samples: 425
- Avg length: 325 words
- Est. tokens: ~185,000
- Quality: Excellent

✅ Ready for fine-tuning!
```

## 🎓 Tips for Best Results

1. **Use multiple providers** - Reduces API rate limits
2. **Start with 500 samples** - Good balance of quality and time
3. **Review quality samples** - Spot check before fine-tuning
4. **Monitor filter rate** - Should be 80%+ keep rate
5. **Backup your dataset** - Keep copies of `train.jsonl` and `val.jsonl`

## 📝 Summary

This repository provides everything needed to:
- Generate synthetic training data for Indian stock market analysis
- Validate data quality automatically
- Prepare data for fine-tuning ERNIE 4.5
- Track progress throughout the pipeline

**Time required:** 2-3 hours for complete dataset  
**Cost:** $0 (free API tier)  
**Quality:** Production-ready  

---

## 🎬 Ready to Start?

```bash
# 1. Navigate to project
cd /root/finetuning/fine-tuning

# 2. Run setup
chmod +x setup_env.sh
./setup_env.sh

# 3. Enter your API key when prompted

# 4. Follow the next steps shown
```

**That's it!** The setup script will guide you through everything.

---

**Questions?** Check the documentation files above or review the inline comments in Python scripts.

**Happy fine-tuning! 🚀**

