# Dataset Preparation Checklist

Complete this checklist as you prepare your dataset for fine-tuning.

## Phase 1: API Setup ✅

### Obtain API Keys
- [ ] **Groq** (Recommended)
  - [ ] Sign up at https://console.groq.com
  - [ ] Create API key
  - [ ] Copy key: `gsk_...`
  
- [ ] **Cerebras** (Alternative)
  - [ ] Sign up at https://www.cerebras.ai
  - [ ] Create API key
  - [ ] Copy key: `cerebras_...`
  
- [ ] **Google Gemini** (Free Tier)
  - [ ] Go to https://aistudio.google.com/apikey
  - [ ] Create API key
  - [ ] Copy key: `AIzaSy...`

### Configure Environment
- [ ] Created `.env` file in `fine-tuning/` directory
- [ ] Added at least ONE API key to `.env`
- [ ] Verified `.env` is NOT committed to git (add to `.gitignore`)
- [ ] Loaded environment: `source .env`
- [ ] Tested API key: `echo $GROQ_API_KEY` (should show key)

### Virtual Environment
- [ ] Created venv: `python3 -m venv venv`
- [ ] Activated venv: `source venv/bin/activate`
- [ ] Installed dependencies: `pip install -r ../requirements.txt`
- [ ] Verified Python version: `python3 --version` (should be 3.8+)

## Phase 2: Data Generation 🎯

### Step 1: Fetch Fundamentals
- [ ] Run: `python3 scripts/fetch_fundamentals.py`
- [ ] Check output: `ls data/raw_fundamentals/`
- [ ] Verify files created: Should have JSON file with stock data
- [ ] Estimated time: 2-3 minutes
- [ ] Completion time: ________

### Step 2: Generate Conversations
- [ ] Run: `python3 scripts/generate_conversations.py`
- [ ] Check output: `data/conversations.jsonl` created
- [ ] Count samples: `wc -l data/conversations.jsonl` (should be ~500-1000)
- [ ] Estimated time: < 1 minute
- [ ] Completion time: ________

### Step 3: Generate Synthetic Data
- [ ] **Choose sample size:**
  - [ ] Small (100 samples): ~15-30 min, ~5-10 MB
  - [ ] Medium (500 samples): ~1-2 hours, ~25-50 MB
  - [ ] Large (1000+ samples): 3+ hours, 50+ MB
  
- [ ] **Test run (optional):**
  - [ ] Run: `python3 scripts/generate_synthetic.py --samples 10`
  - [ ] Check: `wc -l data/raw_conversations.jsonl`
  
- [ ] **Production run:**
  - [ ] Run: `python3 scripts/generate_synthetic.py --samples 500 --providers groq,cerebras`
  - [ ] Monitor: `wc -l data/raw_conversations.jsonl` (should increment)
  - [ ] Estimated time: ________ (note how long it takes)
  - [ ] Completion time: ________
  - [ ] Final count: ________ conversations

- [ ] **Verify output:**
  - [ ] File exists: `ls -lh data/raw_conversations.jsonl`
  - [ ] File not empty: Should be > 1 MB for 500 samples
  - [ ] Sample is valid JSON: `head -1 data/raw_conversations.jsonl | python3 -m json.tool`

### Step 4: Filter & Quality Check
- [ ] Run: `python3 scripts/quality_filter.py`
- [ ] Record filter statistics:
  - [ ] Total: ________
  - [ ] Kept: ________
  - [ ] Dropped (short): ________
  - [ ] Dropped (schema): ________
  - [ ] Dropped (keywords): ________
  - [ ] Dropped (duplicates): ________
  - [ ] **Keep rate: _____%** (Kept / Total * 100)

- [ ] Check output: `data/filtered_conversations.jsonl` created
- [ ] Verify count: `wc -l data/filtered_conversations.jsonl`
- [ ] Expected: Should be 80-95% of raw count
- [ ] Estimated time: < 1 minute
- [ ] Completion time: ________

### Step 5: Prepare Training Dataset
- [ ] Run: `python3 scripts/prepare_dataset.py --val-ratio 0.1`
- [ ] Check outputs created:
  - [ ] `data/train.jsonl` exists
  - [ ] `data/val.jsonl` exists
  
- [ ] Record sizes:
  - [ ] Train samples: ________ (should be ~90%)
  - [ ] Val samples: ________ (should be ~10%)
  - [ ] Total: ________
  
- [ ] Verify data format:
  - [ ] `head -1 data/train.jsonl | python3 -m json.tool`
  - [ ] Contains "text" field
  - [ ] Text starts with "User:" and ends with "</s>"
  
- [ ] Estimated time: < 1 minute
- [ ] Completion time: ________

## Phase 3: Quality Assurance 🔍

### Data Inspection
- [ ] Run inspection: `python3 scripts/inspect_data.py`
- [ ] Record statistics:
  - [ ] Average conversation length: ________ words
  - [ ] Min length: ________ words
  - [ ] Max length: ________ words
  
- [ ] Review sample conversations (at least 5):
  - [ ] Sample 1: Contains real stock fundamentals? [ ] Yes [ ] No
  - [ ] Sample 2: Proper Indian market context? [ ] Yes [ ] No
  - [ ] Sample 3: Structured reasoning shown? [ ] Yes [ ] No
  - [ ] Sample 4: Realistic Q&A format? [ ] Yes [ ] No
  - [ ] Sample 5: High quality content? [ ] Yes [ ] No

### Spot Checks
- [ ] Run: `python3 scripts/spot_check.py`
- [ ] Manually verify 3-5 random samples
- [ ] Do they look good for training? [ ] Yes [ ] No [ ] Maybe - needs review

### Data Diversity
- [ ] Check coverage of stock sectors:
  - [ ] IT: [ ] Present [ ] Missing
  - [ ] Financials: [ ] Present [ ] Missing
  - [ ] Consumer: [ ] Present [ ] Missing
  - [ ] Energy: [ ] Present [ ] Missing
  - [ ] Pharma: [ ] Present [ ] Missing
  - [ ] Auto: [ ] Present [ ] Missing

- [ ] Check variety of topics:
  - [ ] Valuation analysis: [ ] Present
  - [ ] Sector comparison: [ ] Present
  - [ ] Macro factors: [ ] Present
  - [ ] Historical performance: [ ] Present
  - [ ] Risk assessment: [ ] Present

## Phase 4: Pre-Fine-tuning Verification ✔️

### Configuration Review
- [ ] Check `config.yaml`:
  - [ ] `data.dataset_file: "data/conversations.jsonl"` ← Should be "train.jsonl"
  - [ ] `data.text_field: "text"` ✓
  - [ ] `data.val_split_ratio` is reasonable
  - [ ] Model name is correct: `"unsloth/ERNIE-4.5-21B-A3B-Thinking"`
  - [ ] LoRA rank (r) is appropriate for your GPU memory

- [ ] Hardware readiness:
  - [ ] GPU available: `nvidia-smi`
  - [ ] VRAM available: ________ GB (need 24GB+)
  - [ ] CUDA available: [ ] Yes [ ] No

### Files Checklist
- [ ] All required files present:
  - [ ] ✓ `data/train.jsonl`
  - [ ] ✓ `data/val.jsonl`
  - [ ] ✓ `prompts/system_prompt.txt`
  - [ ] ✓ `config.yaml`
  - [ ] ✓ `scripts/finetune.py`

- [ ] Intermediate files (for reference):
  - [ ] `data/raw_fundamentals/` (can delete after to save space)
  - [ ] `data/conversations.jsonl` (can delete)
  - [ ] `data/raw_conversations.jsonl` (can delete after filtering)
  - [ ] `data/filtered_conversations.jsonl` (can delete)

### Final Statistics
- [ ] Dataset Summary:
  - [ ] Train set size: ________ samples
  - [ ] Val set size: ________ samples
  - [ ] Estimated tokens: ________ (multiply samples × avg_length × 1.3)
  - [ ] Filter success rate: ______%
  - [ ] Data quality: [ ] Good [ ] Acceptable [ ] Need improvement

## Phase 5: Ready for Fine-tuning 🚀

### Final Checklist
- [ ] API keys configured ✓
- [ ] Dataset prepared ✓
- [ ] Quality verified ✓
- [ ] Configuration set ✓
- [ ] GPU ready ✓
- [ ] 8-12 hours available ✓

### Next Steps
- [ ] Back up `data/train.jsonl` and `data/val.jsonl` to safe location
- [ ] Set up monitoring (optional but recommended):
  - [ ] TensorBoard: `pip install tensorboard`
  - [ ] Weights & Biases: `pip install wandb`
  
- [ ] Ready to run: `python3 scripts/finetune.py`

---

## Troubleshooting Reference

If you encounter issues:

### API Key Problems
- [ ] Verify key format matches provider (no extra spaces/newlines)
- [ ] Check provider dashboard that key is active
- [ ] Try different provider if one fails
- [ ] See [API_SETUP.md](API_SETUP.md) for detailed help

### Low Keep Rate After Filtering
- [ ] Review `quality_filter.py` for filtering criteria
- [ ] Check system prompt format expectations
- [ ] Try generating more raw samples to compensate
- [ ] See [DATASET_PREPARATION.md](DATASET_PREPARATION.md)

### File Size Issues
- [ ] Each conversation should be 200-1000 words
- [ ] Raw file too small: increase --samples
- [ ] After filtering too few: relax filter criteria
- [ ] Use multiple providers to generate more diverse data

### Dataset Quality Concerns
- [ ] Run `python3 scripts/spot_check.py` for manual review
- [ ] Read 5-10 samples from `filtered_conversations.jsonl`
- [ ] Verify they contain Indian market context
- [ ] Check for proper Q&A formatting

### Out of Memory
- [ ] Reduce model size in `config.yaml`
- [ ] Increase `gradient_accumulation_steps`
- [ ] Use CPU (`DEVICE=cpu`) for testing (slower)

## Notes Section

### Generation Phase Notes
```


```

### Quality Check Notes
```


```

### Issues Encountered & Solutions
```


```

### Final Observations
```


```

---

**Dataset Preparation Started:** __________  
**Dataset Preparation Completed:** __________  
**Total Time Spent:** __________  
**Issues Encountered:** 0  ✓ 

**Status:** ✅ READY FOR FINE-TUNING

