# 🚀 Next Steps: Fine-Tuning ERNIE 4.5

Your dataset is ready! Here's how to proceed with fine-tuning.

## Quick Start

### Prerequisites Check
```bash
cd /root/finetuning/fine-tuning

# Verify dataset files exist
ls -lh data/train.jsonl data/val.jsonl

# Should show:
# -rw-r--r-- 1 root root 327K data/train.jsonl
# -rw-r--r-- 1 root root  39K data/val.jsonl
```

### Verify Configuration
```bash
# Check fine-tuning config
cat config.yaml | head -20
```

Expected config shows:
- Model: `unsloth/ERNIE-4.5-21B-A3B-Thinking`
- Max sequence length: 4096
- LoRA rank: 16
- Batch size: 1
- Gradient accumulation: 8

## Option 1: Quick Test (15-30 minutes)

Perfect for verifying everything works before a full run:

```bash
/usr/bin/python3 scripts/finetune.py \
  --max-samples 50 \
  --num-epochs 1 \
  --output-dir outputs/test-run
```

This will:
- Use only 50 training samples
- Run for 1 epoch (fast)
- Save to `outputs/test-run`
- Help identify any environment issues

Expected output:
```
Starting fine-tuning with 50 samples...
Epoch 1/1: 100%|████████| 7/7 [00:45<00:00, 6.43s/it]
Validation: Loss = 2.35
Model saved to outputs/test-run
```

## Option 2: Full Production Run (8-12 hours)

Best results for a production-ready model:

```bash
/usr/bin/python3 scripts/finetune.py \
  --num-epochs 3 \
  --output-dir outputs/ernie-indian-stocks-v1
```

This will:
- Use all 428 training samples
- Run for 3 epochs
- Validate after each epoch
- Save checkpoints automatically

Expected timeline:
- Epoch 1: ~4 hours
- Epoch 2: ~4 hours
- Epoch 3: ~4 hours
- Total: ~12 hours

## Option 3: Custom Configuration

For advanced users who want to tune hyperparameters:

```bash
/usr/bin/python3 scripts/finetune.py \
  --num-epochs 5 \
  --batch-size 1 \
  --learning-rate 5e-5 \
  --warmup-steps 50 \
  --output-dir outputs/custom-tuning \
  --save-strategy "epoch" \
  --eval-strategy "epoch"
```

Key parameters:
- `--num-epochs`: How many times to loop through data (3-5 recommended)
- `--learning-rate`: Controls how much weights change (2e-4 to 5e-5)
- `--warmup-steps`: Gradual learning rate increase (50-100)
- `--save-strategy`: When to save checkpoints (steps/epoch/no)

## Monitoring Progress

### During Training

Watch the training in real-time:

```bash
# In another terminal, monitor output
tail -f outputs/ernie-indian-stocks-v1/training_log.txt
```

Look for:
- Decreasing loss (good!)
- Validation accuracy improving
- No OOM (out of memory) errors

### Using TensorBoard (Optional)

If TensorBoard is installed:

```bash
tensorboard --logdir outputs/ernie-indian-stocks-v1
```

Then open http://localhost:6006 in browser.

## Testing Your Fine-Tuned Model

### After Training Completes

```bash
# Test inference with your fine-tuned model
/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --prompt "Analyze TCS stock valuation and provide a recommendation"
```

### Compare with Base Model

```bash
# Test the base model (before fine-tuning)
/usr/bin/python3 scripts/inference.py \
  --model-dir outputs/ernie-indian-stocks-v1/base \
  --prompt "Analyze TCS stock valuation and provide a recommendation"
```

## Evaluating Results

### Generate Evaluation Report

```bash
/usr/bin/python3 scripts/evaluate_model.py \
  --model-dir outputs/ernie-indian-stocks-v1 \
  --val-file data/val.jsonl \
  --output-dir outputs/ernie-indian-stocks-v1/evaluation
```

This generates:
- Perplexity score
- BLEU score (if applicable)
- Sample predictions vs ground truth
- Metrics summary

### Expected Performance

After 3 epochs on this dataset:
- Validation loss: 1.8-2.5 (lower is better)
- Perplexity: 6-12 (lower is better)
- Should show improved financial reasoning

## Troubleshooting

### Running Out of Memory (OOM)

If you get CUDA out of memory error:

```bash
# Option 1: Reduce batch size (already at 1, so this won't help)
# Option 2: Reduce max sequence length
# Option 3: Use CPU mode (slow but works)

# Use CPU instead of GPU
CUDA_VISIBLE_DEVICES="" /usr/bin/python3 scripts/finetune.py \
  --num-epochs 1 \
  --output-dir outputs/cpu-test
```

### Training Too Slow

Check GPU usage:

```bash
nvidia-smi -l 1  # Updates every 1 second
```

Should show:
- GPU memory: ~20-24GB used
- GPU utilization: 95-100%

### API/Network Issues

These should not affect fine-tuning (only data generation), but if needed:

```bash
# Verify internet connection
ping google.com

# Verify HuggingFace is accessible
curl https://huggingface.co
```

## After Fine-Tuning

### Save Model to Hub (Optional)

Push your model to HuggingFace Hub:

```bash
# First, configure your HF token
huggingface-cli login

# Then push the model
/usr/bin/python3 -c "
from transformers import AutoModel, AutoTokenizer
model = AutoModel.from_pretrained('outputs/ernie-indian-stocks-v1')
model.push_to_hub('your-username/ernie-indian-stocks')
"
```

### Share Results

Create a model card for reproducibility:

```bash
cat > outputs/ernie-indian-stocks-v1/README.md << 'EOF'
# ERNIE 4.5 Fine-tuned on Indian Stock Market

## Model Details
- Base model: `unsloth/ERNIE-4.5-21B-A3B-Thinking`
- Fine-tuned on: 428 Indian stock market conversations
- Epochs: 3
- Training date: December 2, 2024

## Performance
- Validation loss: ~2.1
- Dataset size: 476 conversations
- Supports: Stock analysis, valuation, recommendations

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained('outputs/ernie-indian-stocks-v1')
tokenizer = AutoTokenizer.from_pretrained('outputs/ernie-indian-stocks-v1')
```

## Training Data
- Source: Nifty 50 stocks
- Categories: Valuation, recommendations, sector analysis, edge cases
- Includes: Real fundamentals + synthetic conversations

EOF
```

## Expected Outputs

After successful fine-tuning, you should have:

```
outputs/ernie-indian-stocks-v1/
├── adapter_config.json           # LoRA adapter config
├── adapter_model.bin             # Fine-tuned weights
├── training_args.bin             # Training configuration
├── trainer_state.json            # Training progress
├── training_log.txt              # Detailed logs
├── runs/                         # TensorBoard logs
├── checkpoint-*/                 # Intermediate checkpoints
└── README.md                     # Model card
```

## Performance Benchmarks

Typical results after 3 epochs:

| Metric | Expected Range |
|--------|-----------------|
| Training Loss | 2.0 - 2.8 |
| Validation Loss | 1.8 - 2.5 |
| Perplexity | 6 - 12 |
| Training Time | 8 - 12 hours |
| GPU Memory | 22 - 24 GB |
| Model Size | ~21 GB (full), ~1 GB (LoRA) |

## Next Levels

### Level 1: Inference
- Test your model on new prompts
- Compare outputs with base model
- Collect feedback from users

### Level 2: Evaluation
- Run perplexity metrics
- Generate quality reports
- A/B test against base model

### Level 3: Continuous Improvement
- Collect user feedback
- Add more training data
- Fine-tune again with improved dataset

### Level 4: Deployment
- Convert to ONNX format
- Deploy to cloud (AWS, GCP, Azure)
- Set up API endpoint
- Add prompt caching

## Getting Help

If you encounter issues:

1. **Check logs:** `cat outputs/*/training_log.txt`
2. **Verify config:** `cat config.yaml`
3. **Test dataset:** `python3 scripts/inspect_data.py`
4. **Community:** Check ERNIE/Unsloth documentation

## Recommended Reading

- `README_DATASET_SETUP.md` - Dataset details
- `DATASET_PREPARATION.md` - Generation process
- `config.yaml` - All tunable parameters
- `scripts/finetune.py` - Fine-tuning implementation

---

Ready to fine-tune? Start with Option 1 (quick test) first! 🚀