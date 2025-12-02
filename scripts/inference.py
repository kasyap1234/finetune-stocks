"""
Inference script for the fine-tuned ERNIE model.
Allows testing the model on Indian stock market queries.
"""

import torch
from pathlib import Path
from typing import Optional
from unsloth import FastLanguageModel
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Setup paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
OUTPUT_DIR = SCRIPT_DIR.parent / "outputs" / "ernie-indian-stocks"
MERGED_MODEL_PATH = OUTPUT_DIR / "merged_16bit"
LORA_ADAPTERS_PATH = OUTPUT_DIR / "lora_adapters"


def load_model(model_path: Optional[Path] = None, use_lora: bool = False):
    """Load fine-tuned model for inference."""
    
    if model_path is None:
        if use_lora:
            model_path = LORA_ADAPTERS_PATH
        else:
            model_path = MERGED_MODEL_PATH
    
    logger.info(f"Loading model from: {model_path}")
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Please run fine-tuning first (finetune.py)"
        )
    
    try:
        if use_lora:
            # Load base model and LoRA adapters
            logger.info("Loading ERNIE base model...")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name="unsloth/ERNIE-4.5-21B-A3B-Thinking",
                load_in_4bit=True,
                max_seq_length=4096,
            )
            
            logger.info("Loading LoRA adapters...")
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(model_path))
        else:
            # Load merged model
            logger.info("Loading merged model...")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(model_path),
                load_in_4bit=True,
                max_seq_length=4096,
            )
        
        # Prepare for inference
        FastLanguageModel.for_inference(model)
        logger.info("Model loaded successfully and optimized for inference")
        
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Generate response for given prompt."""
    
    logger.debug(f"Generating response for: {prompt}")
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return response


def interactive_chat(model, tokenizer):
    """Interactive chat with the model."""
    print("=" * 70)
    print("ERNIE Indian Stock Market Analyst")
    print("=" * 70)
    print("\nType your questions about Nifty 50 stocks or 'quit' to exit.")
    print("Examples:")
    print("  - Analyze TCS fundamentals")
    print("  - Compare HDFC Bank with ICICI Bank")
    print("  - What is the IT sector outlook?")
    print("  - Is Reliance overvalued?")
    print("-" * 70)
    print()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            print("\nGenerating response...\n")
            
            # Prepare prompt
            prompt = f"User: {user_input}\nAssistant:"
            
            # Generate response
            response = generate_response(model, tokenizer, prompt)
            
            # Extract just the assistant's response
            if "Assistant:" in response:
                response = response.split("Assistant:", 1)[1].strip()
            
            print(f"Assistant: {response}\n")
            print("-" * 70)
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            print(f"Error: {e}\n")


def batch_inference(model, tokenizer, prompts: list) -> list:
    """Run inference on multiple prompts."""
    results = []
    
    for i, prompt in enumerate(prompts, 1):
        logger.info(f"Processing prompt {i}/{len(prompts)}")
        try:
            response = generate_response(model, tokenizer, prompt)
            results.append({
                "prompt": prompt,
                "response": response,
                "success": True
            })
        except Exception as e:
            logger.error(f"Error processing prompt {i}: {e}")
            results.append({
                "prompt": prompt,
                "error": str(e),
                "success": False
            })
    
    return results


def main():
    """Main inference function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run inference on fine-tuned ERNIE model"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--use-lora",
        action="store_true",
        help="Load model with LoRA adapters instead of merged model"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Single prompt to process"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for generation"
    )
    
    args = parser.parse_args()
    
    # Load model
    try:
        model, tokenizer = load_model(args.model_path, args.use_lora)
    except FileNotFoundError as e:
        logger.error(str(e))
        print("\nTo get started:")
        print("1. Run: python scripts/fetch_fundamentals.py")
        print("2. Run: python scripts/generate_conversations.py")
        print("3. Run: python scripts/finetune.py")
        return
    
    print()
    
    # Single prompt inference
    if args.prompt:
        logger.info(f"Processing prompt: {args.prompt}")
        response = generate_response(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature
        )
        print(f"Prompt: {args.prompt}")
        print(f"\nResponse:\n{response}")
    
    # Interactive chat
    else:
        interactive_chat(model, tokenizer)


if __name__ == "__main__":
    main()

