# Quick API Setup Guide

## What You Need

To generate the training dataset, you need API keys from **at least ONE** of these providers:

## Option 1: Groq ⭐ (Recommended)

**Why:** Free, fast, no credit card required, rate-friendly

1. Go to https://console.groq.com
2. Click "Sign Up" (or login if you have account)
3. Complete email verification
4. Navigate to **API Keys** section (usually in left sidebar or account settings)
5. Click **Create API Key**
6. Copy the key
7. Save it securely

**Add to your .env file:**
```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

## Option 2: Cerebras

**Why:** Fast, good alternative if Groq is rate-limited

1. Go to https://www.cerebras.ai
2. Click **Sign Up**
3. Verify email
4. Go to API dashboard
5. Create new API key
6. Copy it

**Add to your .env file:**
```
CEREBRAS_API_KEY=cebras_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

## Option 3: Google Gemini (Free Tier)

**Why:** Google's free tier, reliable

1. Go to https://aistudio.google.com/apikey
2. Click **Create API Key**
3. Select/create project
4. Copy the key
5. You may need a Google account

**Add to your .env file:**
```
GEMINI_API_KEY=AIzaSyDxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

## Setting Up Environment Variables

### Method 1: Using the Setup Script (Easiest)

```bash
cd fine-tuning
chmod +x setup_env.sh
./setup_env.sh
```

The script will:
- Prompt you for each API key
- Create `.env` file automatically
- Validate your setup

### Method 2: Manual Setup

Create `.env` file in `fine-tuning/` directory:

```bash
# Create the file
nano .env
```

Add your keys:
```
# API Keys for synthetic data generation
GROQ_API_KEY=your_groq_key_here
CEREBRAS_API_KEY=your_cerebras_key_here
GEMINI_API_KEY=your_gemini_key_here
```

Save and exit (Ctrl+X, then Y, then Enter in nano)

### Method 3: Set Environment Variables Directly

```bash
# In your shell (temporary - lost on restart)
export GROQ_API_KEY=your_key_here
export CEREBRAS_API_KEY=your_key_here
export GEMINI_API_KEY=your_key_here
```

Or add to `~/.bashrc` for permanent setup:
```bash
echo 'export GROQ_API_KEY=your_key_here' >> ~/.bashrc
source ~/.bashrc
```

## Verify Setup

Test your setup:

```bash
# Test Groq
python3 -c "import os; print('Groq:', 'SET' if os.getenv('GROQ_API_KEY') else 'NOT SET')"

# Test Cerebras
python3 -c "import os; print('Cerebras:', 'SET' if os.getenv('CEREBRAS_API_KEY') else 'NOT SET')"

# Test Gemini
python3 -c "import os; print('Gemini:', 'SET' if os.getenv('GEMINI_API_KEY') else 'NOT SET')"
```

Or do a dry run with the generation script:
```bash
cd fine-tuning
python3 scripts/generate_synthetic.py --samples 1 --dry-run
```

## Using Multiple Providers

For best results, use multiple providers to rotate API calls:

```bash
# Rotate between Groq and Cerebras to avoid rate limits
python3 scripts/generate_synthetic.py --samples 1000 --providers groq,cerebras

# Use all three providers
python3 scripts/generate_synthetic.py --samples 2000 --providers groq,cerebras,gemini
```

## Troubleshooting

### "API key not found" error

**Solution:**
1. Check that `.env` file exists in `fine-tuning/` directory
2. Verify key is in correct format: `KEY_NAME=value`
3. Source the environment: `source .env`
4. Verify: `echo $GROQ_API_KEY` (should show your key, not blank)

### "Invalid API key" error

**Solution:**
1. Double-check key is copied correctly (no extra spaces)
2. Log into provider's dashboard to verify key is active
3. Try generating a new key from the provider
4. Some providers require specific scopes - check provider docs

### "Rate limit exceeded" (429 error)

**Solution:**
1. Use multiple providers: `--providers groq,cerebras,gemini`
2. The script auto-retries with backoff - let it continue
3. Wait a few minutes before retrying
4. For Groq: free tier has generous limits, usually fine

### "Connection timeout"

**Solution:**
1. Check internet connection
2. Try switching provider: `--providers cerebras` or `--providers gemini`
3. Wait a moment and retry

## Cost Analysis

| Provider | Cost | Rate Limits | Notes |
|----------|------|------------|-------|
| Groq | Free | ~30req/min | **Best choice** |
| Cerebras | Free (Limited) | ~10req/min | Good fallback |
| Gemini | Free | ~2req/min | Very limited |

**Recommendation:** Use Groq + Cerebras for optimal speed and reliability

## Sample .env File

Here's a complete example:

```env
# ERNIE Indian Stock Market Fine-tuning
# API Keys for Dataset Generation

# Groq (Recommended - Free & Fast)
GROQ_API_KEY=gsk_1234567890abcdefghijklmnopqrstu

# Cerebras (Alternative - Free & Fast)  
CEREBRAS_API_KEY=

# Google Gemini (Free Tier)
GEMINI_API_KEY=

# Hardware Configuration (Optional)
DEVICE=cuda
MIXED_PRECISION=auto
```

## Next Steps

Once you have your API keys set up:

1. **Generate dataset:**
   ```bash
   cd fine-tuning
   python3 scripts/generate_synthetic.py --samples 500
   ```

2. **Follow the complete pipeline:**
   See [DATASET_PREPARATION.md](DATASET_PREPARATION.md) for full guide

3. **Questions?**
   Check the troubleshooting section above or review the provider's documentation

---

**Ready to generate your dataset?** 🚀

```bash
cd fine-tuning
source .env  # Load your API keys
python3 scripts/generate_synthetic.py --samples 500
```

