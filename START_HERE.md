# 🚀 START HERE - Dataset Preparation for ERNIE Fine-tuning

## What is This?

This is a **complete dataset preparation system** for fine-tuning ERNIE 4.5 (an advanced LLM) on **Indian stock market analysis**.

After completing this process, you'll have:
- ✅ 500-2000 high-quality training conversations
- ✅ Proper train/validation splits
- ✅ Ready-to-use dataset for fine-tuning
- ✅ Complete in 2-3 hours
- ✅ **Zero cost** (using free API tiers)

## ⏱️ Super Quick Start (5 Minutes)

### Step 1: Get an API Key (Choose ONE)

| Provider | Time | Instructions |
|----------|------|--------------|
| **Groq** ⭐ | 2 min | Go to https://console.groq.com → Sign up → Create API key |
| **Cerebras** | 2 min | Go to https://www.cerebras.ai → Sign up → Create API key |
| **Gemini** | 2 min | Go to https://aistudio.google.com/apikey → Create API key |

**Recommendation:** Use Groq (fastest, most reliable, free tier is generous)

### Step 2: Run Setup Script (Automated)

```bash
cd /root/finetuning/fine-tuning
chmod +x setup_env.sh
./setup_env.sh
```

The script will:
1. Ask for your API key
2. Create `.env` file
3. Setup Python environment
4. Show you what to do next

**That's it!** Everything else is automated.

## 📚 Documentation Files (Read as Needed)

### 🔴 **CRITICAL - Start with ONE of these:**

1. **[README_DATASET_SETUP.md](README_DATASET_SETUP.md)** ← Best Overview
   - What you need
   - How the system works
   - Common issues
   - Next steps after dataset preparation

2. **[API_SETUP.md](API_SETUP.md)** ← If Getting API Keys
   - Step-by-step guide for each provider
   - Environment variable setup
   - Testing your setup

3. **[QUICK_START_COMMANDS.md](QUICK_START_COMMANDS.md)** ← If You Like Copy-Paste
   - Ready-to-use commands
   - Workflow examples
   - Performance optimization

### 🟡 **REFERENCE - Check as You Go:**

4. **[DATASET_PREPARATION.md](DATASET_PREPARATION.md)** ← Complete Reference
   - Detailed walkthrough of all 5 stages
   - Configuration options
   - Advanced troubleshooting
   - Quality metrics

5. **[DATASET_CHECKLIST.md](DATASET_CHECKLIST.md)** ← Track Progress
   - Checkbox for each step
   - Quality verification
   - Pre-training checklist

6. **[WORKFLOW_GUIDE.txt](WORKFLOW_GUIDE.txt)** ← Visual Guide
   - ASCII flowchart of pipeline
   - Timeline estimates
   - Command reference

## 🎯 The 5-Stage Pipeline

```
┌──────────────────┐
│ 1. Fetch Data    │  (2-3 min)
│                  │  Gets stock fundamentals
└────────┬─────────┘
         ↓
┌──────────────────┐
│ 2. Templates     │  (< 1 min)
│                  │  Creates basic Q&A patterns
└────────┬─────────┘
         ↓
┌──────────────────┐
│ 3. Synthetic *   │  (1-3 hours) ← Uses your API key
│                  │  LLM generates diverse conversations
└────────┬─────────┘
         ↓
┌──────────────────┐
│ 4. Filter        │  (< 1 min)
│                  │  Removes duplicates & validates
└────────┬─────────┘
         ↓
┌──────────────────┐
│ 5. Prepare       │  (< 1 min)
│                  │  Splits train/validation
└────────┬─────────┘
         ↓
    ✅ READY!
```

## 📋 Your Next Actions

### Immediate (Now)

- [ ] Choose API provider (Groq recommended)
- [ ] Get API key (5 min)
- [ ] Run `setup_env.sh` (5 min)
- [ ] Choose dataset size

### Dataset Size Options

| Size | Time | Use Case |
|------|------|----------|
| **100 samples** | 15-30 min | Quick test |
| **500 samples** ⭐ | 1-2 hours | **Recommended** |
| **2000 samples** | 3-5 hours | Best quality |

### Short Term (Today)

Pick based on your time availability:

**If you have 30 minutes:**
```bash
python3 scripts/generate_synthetic.py --samples 100
```

**If you have 2 hours:**
```bash
python3 scripts/generate_synthetic.py --samples 500 --providers groq,cerebras
```

**If you have 4 hours:**
```bash
python3 scripts/generate_synthetic.py --samples 2000 --providers groq,cerebras,gemini
```

### Full Automation (Optional)

```bash
./quickstart.sh
```

This runs all stages and shows you the result.

## ✅ Checklist Before Starting

- [ ] Python 3.8+ installed
- [ ] API key obtained (from one provider)
- [ ] 2-3 hours available
- [ ] Read **ONE** of the documentation files above
- [ ] Ready to run setup script

## 💡 Key Concepts

### What is This Dataset?

- **Input:** Nifty 50 stock fundamentals + market data
- **Processing:** LLMs generate realistic Q&A conversations
- **Output:** Training data for fine-tuning
- **Quality:** Automated filtering ensures high quality

### Why Use Multiple Providers?

Each API provider has rate limits:
- **Groq:** ~30 requests/min (very generous)
- **Cerebras:** ~10 requests/min
- **Gemini:** ~2 requests/min (very limited)

Using all three together provides:
- ✅ Fast generation (rotates between providers)
- ✅ Avoids rate limits
- ✅ Reliable (one fails, others continue)
- ✅ Diverse data (different LLM perspectives)

### What Happens at Each Stage?

**Stage 1 & 2:** Automatic - fetch real data and create templates  
**Stage 3:** Uses your API key - generates synthetic conversations  
**Stage 4:** Automatic - validates and deduplicates  
**Stage 5:** Automatic - splits for training  

Only Stage 3 uses your API key and takes time.

## 🔍 Quality Expectations

After Stage 4 (filtering), expect:
- **Keep Rate:** 80-90% (80%+ is excellent)
- **Avg Length:** 250-400 words per conversation
- **Quality:** Production-ready for fine-tuning

Example results from 500 raw conversations:
```
Total:        500
Kept:         425 (85% keep rate ✓)
Final Train:  382 samples
Final Val:    43 samples
```

## ⚙️ What You Need

### Software
- Python 3.8+
- Linux/Mac/Windows (with WSL)
- ~5 GB disk space

### Hardware (Optional)
- GPU recommended for fine-tuning (not for dataset prep)
- NVIDIA 24GB+ VRAM recommended for fine-tuning
- CPU mode available but slower

### API Keys
- **Free** API keys from one or more providers
- No credit card required
- No costs incurred

## 🚨 Troubleshooting

### Q: "I don't have an API key"
A: Get one (free, 5 minutes)
   - Groq: https://console.groq.com
   - Cerebras: https://www.cerebras.ai
   - Gemini: https://aistudio.google.com/apikey

### Q: "Where do I enter my API key?"
A: The `setup_env.sh` script asks for it interactively

### Q: "How long does it take?"
A: 
- Setup: 10 minutes
- Stage 1-2: < 5 minutes
- Stage 3: 15 min to 5 hours (depends on sample count)
- Stage 4-5: < 2 minutes

### Q: "What if I run out of API quota?"
A: Use multiple providers (script rotates between them)

### Q: "Can I start fine-tuning before I'm ready?"
A: No, you need the train.jsonl file first. But you only need ~100 samples minimum.

See [API_SETUP.md](API_SETUP.md) or [DATASET_PREPARATION.md](DATASET_PREPARATION.md) for more troubleshooting.

## 📊 What You'll Get

### Output Files

```
data/
├── train.jsonl     ← Use this for fine-tuning! (90% of data)
└── val.jsonl       ← Use this for validation (10% of data)
```

### File Format
```json
{"text": "User: Analyze TCS stock\nAssistant: TCS is...\n</s>"}
{"text": "User: What sectors are growing?\nAssistant: Based on...\n</s>"}
```

### Statistics
- **Sample count:** 400-2000 conversations
- **Average length:** 250-400 words
- **Estimated tokens:** 100K-200K+
- **File size:** 50-150 MB

## 🎓 Learning Path

### Option 1: "Just Tell Me What to Do"
1. Run `setup_env.sh`
2. Follow the prompts
3. Done

### Option 2: "I Want to Understand Everything"
1. Read [README_DATASET_SETUP.md](README_DATASET_SETUP.md)
2. Read [DATASET_PREPARATION.md](DATASET_PREPARATION.md)
3. Run commands from [QUICK_START_COMMANDS.md](QUICK_START_COMMANDS.md)

### Option 3: "Show Me a Workflow"
1. Read [WORKFLOW_GUIDE.txt](WORKFLOW_GUIDE.txt)
2. Run the step-by-step commands
3. Check progress with [DATASET_CHECKLIST.md](DATASET_CHECKLIST.md)

## 🚀 After Dataset Preparation

Once you have `train.jsonl` and `val.jsonl`:

```bash
# Fine-tune the model (8-12 hours)
python3 scripts/finetune.py

# Test your model
python3 scripts/inference.py --prompt "Analyze TCS stock"

# Evaluate results
python3 scripts/evaluate_model.py
```

## 📞 Need Help?

### For API Issues
→ See [API_SETUP.md](API_SETUP.md)

### For Detailed Process
→ See [DATASET_PREPARATION.md](DATASET_PREPARATION.md)

### For Commands
→ See [QUICK_START_COMMANDS.md](QUICK_START_COMMANDS.md)

### For Progress Tracking
→ See [DATASET_CHECKLIST.md](DATASET_CHECKLIST.md)

### For Complete Overview
→ See [WORKFLOW_GUIDE.txt](WORKFLOW_GUIDE.txt)

## ⚡ Quick Start Command

```bash
# Setup everything
cd /root/finetuning/fine-tuning
chmod +x setup_env.sh
./setup_env.sh

# Then follow the prompts
```

That's it! The script handles everything else.

## 🎉 Success Criteria

You're done when:
- ✅ `data/train.jsonl` exists (>1 MB)
- ✅ `data/val.jsonl` exists (>100 KB)
- ✅ You've verified a few samples manually
- ✅ Quality looks good (spot check passed)
- ✅ You're ready to fine-tune

## 📈 Timeline

| Activity | Time |
|----------|------|
| Get API key | 5 min |
| Run setup | 5 min |
| Stage 1-2 | 5 min |
| Stage 3 (main wait) | 1-3 hours |
| Stage 4-5 | 2 min |
| Verification | 10 min |
| **TOTAL** | **2-3 hours** |

## 💰 Cost

**$0** (free tier APIs only)

No credit card required. All providers used have generous free tiers that easily cover this dataset size.

## 📝 Summary

1. **Get API key** (5 min) → https://console.groq.com
2. **Run setup** (5 min) → `./setup_env.sh`
3. **Generate data** (2-3 hours) → Script handles it
4. **Verify** (10 min) → Check output files
5. **Fine-tune** → Ready for next stage

---

## 🎬 Ready? Start Here

```bash
cd /root/finetuning/fine-tuning
chmod +x setup_env.sh
./setup_env.sh
```

Questions? Check the **README_DATASET_SETUP.md** file for more details.

**Let's go! 🚀**

