"""
Model evaluation script for testing fine-tuned ERNIE on various stock market queries.
Provides metrics and sample outputs for model quality assessment.
"""

import json
from pathlib import Path
from typing import List, Dict
import time
from unsloth import FastLanguageModel
import torch

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
OUTPUT_DIR = SCRIPT_DIR.parent / "outputs" / "ernie-indian-stocks"
MERGED_MODEL_PATH = OUTPUT_DIR / "merged_16bit"

# Test queries covering different aspects
TEST_QUERIES = {
    "fundamental_analysis": [
        "What are the key financial metrics of Infosys?",
        "Can you analyze the profitability of HDFC Bank?",
        "What is the revenue growth trend for TCS?",
    ],
    "valuation": [
        "Is Reliance Industries fairly valued at current prices?",
        "How does the P/E ratio of ITC compare with FMCG peers?",
        "What is your assessment of Wipro's valuation?",
    ],
    "sector_analysis": [
        "How does the IT sector perform during economic slowdown?",
        "What are the dynamics of the banking sector in India?",
        "Explain the pharma sector's investment potential.",
    ],
    "comparison": [
        "Compare the fundamentals of TCS and Infosys.",
        "How does Axis Bank compare with HDFC Bank?",
        "Which IT company is better positioned: Wipro or Infosys?",
    ],
    "market_context": [
        "How do RBI interest rate hikes affect banking stocks?",
        "What impact does monsoon have on Indian agriculture-related stocks?",
        "How do FPI flows influence Nifty 50 valuations?",
    ],
}


def load_model(model_path: Path = MERGED_MODEL_PATH):
    """Load fine-tuned model."""
    print(f"Loading model from {model_path}...")
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_path),
        load_in_4bit=True,
        max_seq_length=4096,
    )
    
    FastLanguageModel.for_inference(model)
    print("✓ Model loaded and optimized for inference\n")
    
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str, max_tokens: int = 256) -> str:
    """Generate response with timing."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )
    elapsed_time = time.time() - start_time
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return response, elapsed_time


def evaluate_model():
    """Run evaluation tests."""
    print("=" * 70)
    print("ERNIE Model Evaluation")
    print("=" * 70)
    print()
    
    # Load model
    try:
        model, tokenizer = load_model()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nPlease run fine-tuning first:")
        print("  python3 scripts/finetune.py")
        return
    
    results = {
        "model_path": str(MERGED_MODEL_PATH),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "categories": {}
    }
    
    # Test each category
    for category, queries in TEST_QUERIES.items():
        print(f"Testing {category.replace('_', ' ').title()}")
        print("-" * 70)
        
        category_results = []
        total_time = 0
        
        for i, query in enumerate(queries, 1):
            print(f"\n  Query {i}: {query}")
            
            prompt = f"User: {query}\nAssistant:"
            
            try:
                response, elapsed_time = generate_response(model, tokenizer, prompt)
                total_time += elapsed_time
                
                # Extract just the assistant's response
                if "Assistant:" in response:
                    response = response.split("Assistant:", 1)[1].strip()
                
                # Truncate for display
                display_response = response[:200] + "..." if len(response) > 200 else response
                print(f"    Response: {display_response}")
                print(f"    Time: {elapsed_time:.2f}s")
                
                category_results.append({
                    "query": query,
                    "response": response,
                    "time": elapsed_time,
                    "success": True
                })
                
            except Exception as e:
                print(f"    Error: {e}")
                category_results.append({
                    "query": query,
                    "error": str(e),
                    "success": False
                })
        
        results["categories"][category] = {
            "queries_tested": len(queries),
            "successful": sum(1 for r in category_results if r.get("success")),
            "avg_response_time": total_time / len(queries),
            "results": category_results
        }
        
        print()
    
    # Print summary
    print("=" * 70)
    print("Evaluation Summary")
    print("=" * 70)
    print()
    
    total_tests = sum(len(queries) for queries in TEST_QUERIES.values())
    total_successful = sum(
        results["categories"][cat]["successful"] 
        for cat in results["categories"]
    )
    
    print(f"Total queries tested:    {total_tests}")
    print(f"Successful responses:    {total_successful}/{total_tests}")
    print(f"Success rate:            {(total_successful/total_tests)*100:.1f}%")
    print()
    
    print("Performance by Category:")
    print("-" * 70)
    for category, cat_results in results["categories"].items():
        avg_time = cat_results["avg_response_time"]
        success = cat_results["successful"]
        total = cat_results["queries_tested"]
        print(f"  {category:25} {success}/{total} | Avg Time: {avg_time:.2f}s")
    
    print()
    
    # Quality assessment
    print("Quality Assessment:")
    print("-" * 70)
    
    # Check response lengths
    all_responses = []
    for category_data in results["categories"].values():
        for result in category_data["results"]:
            if result.get("success"):
                all_responses.append(result["response"])
    
    if all_responses:
        avg_length = sum(len(r.split()) for r in all_responses) / len(all_responses)
        print(f"  Average response length: {avg_length:.0f} words")
        
        # Check for Indian market terminology
        indian_terms = ["nifty", "nse", "bse", "sebi", "rbi", "rupee", "india"]
        responses_with_terms = sum(
            1 for r in all_responses 
            if any(term in r.lower() for term in indian_terms)
        )
        print(f"  Responses with Indian market context: {responses_with_terms}/{len(all_responses)}")
        
        if responses_with_terms / len(all_responses) > 0.5:
            print("  ✓ Good understanding of Indian market context")
        else:
            print("  ⚠ Limited Indian market terminology - consider more training data")
    
    print()
    
    # Save results
    results_file = OUTPUT_DIR / "evaluation_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"Detailed results saved to: {results_file}")
    print()
    print("=" * 70)


def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned ERNIE model")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MERGED_MODEL_PATH,
        help="Path to fine-tuned model"
    )
    
    args = parser.parse_args()
    
    evaluate_model()


if __name__ == "__main__":
    main()

