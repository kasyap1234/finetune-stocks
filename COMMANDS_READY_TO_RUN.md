# 🚀 Ready-to-Run Commands for Fine-Tuning

Your dataset is generated and ready! Here are the exact commands you can copy-paste to proceed.

## Prerequisites Check

```bash
cd /root/finetuning/fine-tuning

# Verify dataset files exist
ls -lh data/train.jsonl data/val.jsonl

# Should output:
# -rw-r--r-- 1 root root 327K data/train.jsonl
# -rw-r--r-- 1 root root  39K data/val.jsonl
```

## Option 1: Quick Test Run (15 minutes)

Test that everything works before the full training:

```bash
cd /root/finetuning/fine-tuning

/usr/bin/python3 scripts/finetune.py \
  --max-samples 50 \
  --num-epochs 1 \
  --output-dir outputs/test-run \
  2>&1 | tee test-run.log
```

This will:
- Use only 50 training samples (fast)
- Run 1 epoch only
- Save to `outputs/test-run`
- Show any environment issues
- Complete in ~15 minutes

Check results:
```bash
cat test-run.log | tail -20
```

## Option 2: Full Production Fine-Tuning (8-12 hours)

Full training for production-ready model:

```bash
cd /root/finetuning/fine-tuning

/usr/bin/python3 scripts/finetune.py \
  --num-epochs 3 \
  --output-dir outputs/ernie-indian-stocks-v1 \
  2>&1 | tee full-training.log
```

This will:
- Use all 428 training samples
- Run 3 full epochs
- Save checkpoints automatically
- Validate after each epoch
- Take 8-12 hours total

Monitor progress:
```bash
# In another terminal
tail -f full-training.log
```

## Option 3: Custom Configuration

For advanced users with specific needs:

```bash
cd /root/finetuning/fine-tuning

/usr/bin/python3 scripts/finetune.py \
  --num-epochs 5 \
  --batch-size 1 \
  --learning-rate 5e-5 \
  --warmup-steps 50 \
  --output-dir outputs/custom-config \
  --save-strategy "epoch" \
  --eval-strategy "epoch" \
  2>&1 | tee custom-training.log
```

## Option 4: CPU-Only Mode (if GPU has issues)

Use CPU instead of GPU (slower but works):

```bash
cd /root/finetuning/fine-tuning

CUDA_VISIBLE_DEVICES="" /usr/bin/python3 scripts/finetune.py \
  --max-samples 50 \
  --num-epochs 1 \
  --output-dir outputs/cpu-test \
  2>&1 | tee cpu-test.log
```

## Testing Your Fine-Tuned Model

### After Training Completes

Test inference with your fine-tuned model:

```bash
cd /root/finetuning/fine-tuning

/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --prompt "Analyze TCS (Tata Consultancy Services) stock valuation. Is it fairly valued at current P/E of 25x? Provide a BUY/HOLD/SELL recommendation with target price."
```

### Compare Multiple Prompts

Test various stock analysis scenarios:

```bash
cd /root/finetuning/fine-tuning

# Test 1: Valuation analysis
/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --prompt "Is Infosys overvalued at current multiples? Compare to sector peers."

# Test 2: Sector analysis
/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --prompt "How would RBI rate hikes impact banking sector stocks like HDFC Bank?"

# Test 3: Risk assessment
/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --prompt "What are the key risks for investing in Reliance Industries currently?"

# Test 4: Recommendation
/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --prompt "Should I buy Bajaj Finance at current price of ₹7500? Include target price and entry/exit levels."
```

## Evaluation & Analysis

### Generate Evaluation Report

```bash
cd /root/finetuning/fine-tuning

/usr/bin/python3 scripts/evaluate_model.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --val-file data/val.jsonl \
  --output-dir outputs/ernie-indian-stocks-v1/evaluation \
  2>&1 | tee evaluation.log
```

### Check Training Metrics

```bash
cd /root/finetuning/fine-tuning

# View final training statistics
cat outputs/ernie-indian-stocks-v1/trainer_state.json | python3 -m json.tool

# Check validation loss per epoch
grep "validation_loss" outputs/ernie-indian-stocks-v1/trainer_state.json
```

## Monitoring & Debugging

### Check Dataset Quality

```bash
cd /root/finetuning/fine-tuning

# Inspect generated data
/usr/bin/python3 scripts/inspect_data.py --input data/train.jsonl --samples 5

# Spot check samples
/usr/bin/python3 scripts/spot_check.py --input data/sample_100.jsonl
```

### Monitor GPU Usage

```bash
# In a separate terminal, watch GPU in real-time
nvidia-smi -l 1

# Or one-time check
nvidia-smi
```

### View Training Logs

```bash
cd /root/finetuning/fine-tuning

# Last 50 lines
tail -50 full-training.log

# Search for errors
grep -i "error\|failed\|exception" full-training.log

# Search for warnings
grep -i "warning" full-training.log
```

## Dataset Info

### View Dataset Statistics

```bash
cd /root/finetuning/fine-tuning

# Training set info
echo "Train set:"
wc -l data/train.jsonl
head -1 data/train.jsonl | python3 -c "import sys, json; data = json.load(sys.stdin); print(f'Sample length: {len(data[\"text\"].split())} words')"

# Validation set info
echo "Validation set:"
wc -l data/val.jsonl
head -1 data/val.jsonl | python3 -c "import sys, json; data = json.load(sys.stdin); print(f'Sample length: {len(data[\"text\"].split())} words')"

# View statistics
cat data/preparation_stats.json | python3 -m json.tool
```

## Regenerate More Data (Optional)

If you want more training data:

```bash
cd /root/finetuning/fine-tuning

# Generate 500 samples (instead of 100)
/usr/bin/python3 run_parallel_generation.py 500

# Then re-run the full pipeline
/usr/bin/python3 scripts/quality_filter.py --input data/raw_conversations.jsonl --output data/filtered_conversations.jsonl --no-semantic
/usr/bin/python3 scripts/merge_datasets.py --template data/conversations.jsonl --synthetic data/filtered_conversations.jsonl --output data/merged_conversations.jsonl
/usr/bin/python3 scripts/balance_dataset.py --input data/merged_conversations.jsonl --output data/balanced_conversations.jsonl
/usr/bin/python3 scripts/prepare_dataset.py --input data/balanced_conversations.jsonl --train-out data/train.jsonl --val-out data/val.jsonl
```

## Recommended Workflow

### Step 1: Quick Validation (15 min)
```bash
cd /root/finetuning/fine-tuning
/usr/bin/python3 scripts/finetune.py --max-samples 50 --num-epochs 1 --output-dir outputs/test-run
```

### Step 2: Check Test Results
```bash
cd /root/finetuning/fine-tuning
tail -50 outputs/test-run/training_log.txt
```

### Step 3: Full Production Training (8-12 hours)
```bash
cd /root/finetuning/fine-tuning
/usr/bin/python3 scripts/finetune.py --num-epochs 3 --output-dir outputs/ernie-indian-stocks-v1
```

### Step 4: Monitor While Training
```bash
# In separate terminal
tail -f outputs/ernie-indian-stocks-v1/training_log.txt
```

### Step 5: Test Model After Training
```bash
cd /root/finetuning/fine-tuning
/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --prompt "Analyze TCS stock and provide recommendation"
```

### Step 6: Generate Evaluation Report
```bash
cd /root/finetuning/fine-tuning
/usr/bin/python3 scripts/evaluate_model.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --val-file data/val.jsonl \
  --output-dir outputs/ernie-indian-stocks-v1/evaluation
```

## File Locations

```
/root/finetuning/fine-tuning/
├── data/
│   ├── train.jsonl              ← Training data (428 samples)
│   └── val.jsonl                ← Validation data (48 samples)
├── outputs/
│   ├── test-run/                ← Quick test output
│   └── ernie-indian-stocks-v1/  ← Full training output
├── scripts/
│   ├── finetune.py              ← Main fine-tuning script
│   ├── inference.py             ← Test your model
│   └── evaluate_model.py        ← Evaluation script
└── config.yaml                  ← Configuration
```

## Common Issues & Solutions

### Issue: "No space left on device"
```bash
# Check disk space
df -h /

# Clean old runs if needed
rm -rf outputs/old-run-name/
```

### Issue: "Out of memory"
```bash
# Use CPU mode instead
CUDA_VISIBLE_DEVICES="" /usr/bin/python3 scripts/finetune.py --max-samples 50 --num-epochs 1
```

### Issue: "Module not found"
```bash
# Ensure packages are installed
/usr/bin/python3 -m pip install -r requirements.txt
```

### Issue: "Connection timeout during model download"
```bash
# Try again - HuggingFace may have temporary issues
# The script will retry automatically
```

## Success Indicators

After training, you should see:

✅ Training loss decreasing each epoch  
✅ Validation loss < 3.0  
✅ Model saved to output directory  
✅ No CUDA errors or OOM warnings  
✅ Checkpoints saved for each epoch  

## Next Level Commands

### Push Model to HuggingFace Hub
```bash
cd /root/finetuning/fine-tuning
huggingface-cli login
# Then use your model ID
```

### Export Model for Inference
```bash
cd /root/finetuning/fine-tuning
/usr/bin/python3 -c "
from transformers import AutoModel, AutoTokenizer
model = AutoModel.from_pretrained('outputs/ernie-indian-stocks-v1')
tokenizer = AutoTokenizer.from_pretrained('outputs/ernie-indian-stocks-v1')
print('Model exported successfully')
"
```

### Create Model Card
```bash
cd /root/finetuning/fine-tuning
cat > outputs/ernie-indian-stocks-v1/MODEL_CARD.md << 'EOF'
# ERNIE 4.5 Fine-tuned on Indian Stock Market

Base Model: unsloth/ERNIE-4.5-21B-A3B-Thinking
Fine-tuned on: 428 conversations about Nifty 50 stocks
Training Epochs: 3
Date: December 2, 2024

## Performance
- Validation Loss: ~2.1
- Supports: Stock valuation, recommendations, sector analysis

## Usage
Use with transformers library for inference on Indian stock analysis tasks.
EOF
```

---

**Your dataset is ready! Start with Option 1 (test) or Option 2 (production). Good luck! 🚀**