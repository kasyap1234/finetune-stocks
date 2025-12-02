"""
Fine-tuning script for ERNIE 4.5 on Indian stock market data using Unsloth.
Uses LoRA adapters for efficient fine-tuning.

Optimized for high GPU utilization on L40S (46GB VRAM).
Includes detailed logging to verify training progress and GPU utilization.

Based on Unsloth documentation best practices:
https://docs.unsloth.ai/get-started/fine-tuning-llms-guide
"""

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

import torch

# Unsloth MUST be imported first before other ML libraries
import unsloth
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

# Setup logging with more detail
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(name)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Setup paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = SCRIPT_DIR.parent / "data"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "outputs" / "ernie-indian-stocks"

# Configuration
MODEL_NAME = "unsloth/ERNIE-4.5-21B-A3B-Thinking"
MAX_SEQ_LENGTH = 4096  # Increased for better context handling
LOAD_IN_4BIT = True
DTYPE = None  # Auto-detect (will use bfloat16 on L40S)

# LoRA Configuration (following Unsloth best practices)
LORA_R = 32  # Increased from 16 for better capacity
LORA_ALPHA = 64  # 2x rank as recommended
LORA_DROPOUT = 0.0
LORA_BIAS = "none"
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Training Configuration - Optimized for L40S 46GB VRAM
DEFAULT_BATCH_SIZE = 8  # Increased significantly for high GPU utilization
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch = 32
DEFAULT_WARMUP_RATIO = 0.03  # Use ratio instead of fixed steps
DEFAULT_NUM_TRAIN_EPOCHS = 3
DEFAULT_LEARNING_RATE = 2e-4  # Unsloth recommended default
DEFAULT_LOGGING_STEPS = 1
DEFAULT_SAVE_STEPS = 50
DEFAULT_EVAL_STEPS = 50
DEFAULT_MAX_STEPS = -1  # -1 means use epochs instead

TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"


class GPUMonitor:
    """Background thread to monitor GPU utilization during training."""

    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self.running = False
        self.thread = None
        self.gpu_utilizations = []
        self.memory_utilizations = []

    def _monitor_loop(self):
        """Background monitoring loop."""
        try:
            import subprocess

            while self.running:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0:
                    parts = result.stdout.strip().split(",")
                    if len(parts) >= 4:
                        gpu_util = float(parts[0].strip())
                        mem_util = float(parts[1].strip())
                        mem_used = float(parts[2].strip())
                        mem_total = float(parts[3].strip())
                        self.gpu_utilizations.append(gpu_util)
                        self.memory_utilizations.append(mem_util)
                        logger.info(
                            f"[GPU Monitor] GPU Util: {gpu_util:.1f}% | "
                            f"Memory: {mem_used:.0f}/{mem_total:.0f} MB ({mem_util:.1f}%)"
                        )
                time.sleep(self.interval)
        except Exception as e:
            logger.warning(f"GPU monitoring error: {e}")

    def start(self):
        """Start the GPU monitor."""
        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        logger.info("[GPU Monitor] Started background GPU monitoring")

    def stop(self):
        """Stop the GPU monitor and return statistics."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)

        if self.gpu_utilizations:
            avg_gpu = sum(self.gpu_utilizations) / len(self.gpu_utilizations)
            max_gpu = max(self.gpu_utilizations)
            avg_mem = sum(self.memory_utilizations) / len(self.memory_utilizations)
            logger.info(
                f"[GPU Monitor] Session Stats - Avg GPU: {avg_gpu:.1f}%, Max GPU: {max_gpu:.1f}%, Avg Mem: {avg_mem:.1f}%"
            )
            return {"avg_gpu": avg_gpu, "max_gpu": max_gpu, "avg_mem": avg_mem}
        return None


class TrainingProgressCallback(TrainerCallback):
    """Custom callback to log detailed training progress."""

    def __init__(self):
        self.start_time = None
        self.step_times = []
        self.last_step_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        logger.info("=" * 70)
        logger.info("🚀 TRAINING STARTED")
        logger.info("=" * 70)
        logger.info(f"  Total epochs: {args.num_train_epochs}")
        logger.info(f"  Batch size per device: {args.per_device_train_batch_size}")
        logger.info(
            f"  Gradient accumulation steps: {args.gradient_accumulation_steps}"
        )
        logger.info(
            f"  Effective batch size: {args.per_device_train_batch_size * args.gradient_accumulation_steps}"
        )
        logger.info(f"  Learning rate: {args.learning_rate}")
        logger.info(
            f"  Max steps: {args.max_steps if args.max_steps > 0 else 'Using epochs'}"
        )
        logger.info("=" * 70)

    def on_step_begin(self, args, state, control, **kwargs):
        self.last_step_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.last_step_time:
            step_duration = time.time() - self.last_step_time
            self.step_times.append(step_duration)

            # Log every step for visibility
            if state.global_step % args.logging_steps == 0:
                avg_step_time = sum(self.step_times[-10:]) / min(
                    len(self.step_times), 10
                )
                samples_per_sec = (
                    args.per_device_train_batch_size / avg_step_time
                    if avg_step_time > 0
                    else 0
                )

                # Get current GPU memory
                if torch.cuda.is_available():
                    mem_used = torch.cuda.memory_allocated() / 1024**3
                    mem_reserved = torch.cuda.memory_reserved() / 1024**3
                    gpu_mem_info = f"GPU Mem: {mem_used:.2f}GB allocated, {mem_reserved:.2f}GB reserved"
                else:
                    gpu_mem_info = "No GPU"

                logger.info(
                    f"[Step {state.global_step}/{state.max_steps if state.max_steps else '?'}] "
                    f"Loss: {state.log_history[-1].get('loss', 'N/A') if state.log_history else 'N/A'} | "
                    f"Step time: {step_duration:.2f}s | "
                    f"Samples/sec: {samples_per_sec:.2f} | "
                    f"{gpu_mem_info}"
                )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            log_str = " | ".join(
                [
                    f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                    for k, v in logs.items()
                ]
            )
            logger.info(f"[Training Log] {log_str}")

    def on_epoch_begin(self, args, state, control, **kwargs):
        logger.info("=" * 50)
        logger.info(
            f"📚 Starting Epoch {state.epoch + 1 if state.epoch else 1}/{args.num_train_epochs}"
        )
        logger.info("=" * 50)

    def on_epoch_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self.start_time
        logger.info(
            f"✅ Epoch {state.epoch:.0f} completed in {elapsed / 60:.2f} minutes"
        )

    def on_train_end(self, args, state, control, **kwargs):
        total_time = time.time() - self.start_time
        logger.info("=" * 70)
        logger.info("🎉 TRAINING COMPLETED")
        logger.info("=" * 70)
        logger.info(f"  Total training time: {total_time / 60:.2f} minutes")
        logger.info(f"  Total steps: {state.global_step}")
        if self.step_times:
            logger.info(
                f"  Average step time: {sum(self.step_times) / len(self.step_times):.2f}s"
            )
            logger.info(
                f"  Samples processed per second: {len(self.step_times) * args.per_device_train_batch_size / total_time:.2f}"
            )
        logger.info("=" * 70)


def conversation_to_text(conversations):
    """Convert conversation format to text for training."""
    lines = []
    for turn in conversations:
        role = "User" if turn.get("from") == "human" else "Assistant"
        value = turn.get("value", "").strip()
        lines.append(f"{role}: {value}")
    lines.append("</s>")
    return "\n".join(lines)


def load_conversation_dataset(
    data_file: Path, max_samples: Optional[int] = None
) -> Dataset:
    """
    Load conversation dataset from JSONL file.
    Format: {conversations: [{from: 'human/gpt', value: 'text'}, ...]}
    """
    logger.info(f"Loading dataset from {data_file}")

    if not data_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_file}")

    records = []
    with open(data_file, "r") as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            if not line.strip():
                continue
            item = json.loads(line)
            if "text" in item:
                records.append(item["text"])
            elif "conversations" in item:
                records.append(conversation_to_text(item["conversations"]))

    logger.info(
        f"✓ Loaded {len(records)} samples"
        + (f" (limited to {max_samples})" if max_samples else "")
    )

    # Log sample lengths for debugging
    if records:
        lengths = [len(r) for r in records]
        logger.info(
            f"  Sample lengths - Min: {min(lengths)}, Max: {max(lengths)}, Avg: {sum(lengths) / len(lengths):.0f} chars"
        )

    dataset = Dataset.from_dict({"text": records})

    return dataset


def setup_model_and_tokenizer(max_seq_length: int = MAX_SEQ_LENGTH):
    """Setup model and tokenizer using Unsloth."""
    logger.info("=" * 50)
    logger.info("Loading Model and Tokenizer")
    logger.info("=" * 50)
    logger.info(f"  Model: {MODEL_NAME}")
    logger.info(f"  Max sequence length: {max_seq_length}")
    logger.info(f"  Load in 4-bit: {LOAD_IN_4BIT}")

    # Log GPU state before loading
    if torch.cuda.is_available():
        logger.info(
            f"  GPU before load: {torch.cuda.memory_allocated() / 1024**3:.2f}GB allocated"
        )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=max_seq_length,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )

    # Log GPU state after loading
    if torch.cuda.is_available():
        logger.info(
            f"  GPU after model load: {torch.cuda.memory_allocated() / 1024**3:.2f}GB allocated"
        )

    logger.info("✓ Model loaded successfully")

    # Setup LoRA adapters
    logger.info("Configuring LoRA adapters...")
    logger.info(f"  LoRA rank (r): {LORA_R}")
    logger.info(f"  LoRA alpha: {LORA_ALPHA}")
    logger.info(f"  LoRA dropout: {LORA_DROPOUT}")
    logger.info(f"  Target modules: {LORA_TARGET_MODULES}")

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias=LORA_BIAS,
        use_gradient_checkpointing="unsloth",  # Reduces VRAM usage while allowing larger batches
        target_modules=LORA_TARGET_MODULES,
        random_state=3407,
    )

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"✓ LoRA adapters configured")
    logger.info(
        f"  Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)"
    )
    logger.info(f"  Total parameters: {total_params:,}")

    if torch.cuda.is_available():
        logger.info(
            f"  GPU after LoRA: {torch.cuda.memory_allocated() / 1024**3:.2f}GB allocated"
        )

    return model, tokenizer


def setup_trainer(
    model,
    tokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    output_dir: Path,
    batch_size: int,
    gradient_accumulation_steps: int,
    num_epochs: int,
    learning_rate: float,
    max_steps: int,
    max_seq_length: int,
):
    """Setup SFT trainer for fine-tuning with high GPU utilization."""
    logger.info("=" * 50)
    logger.info("Setting up SFT Trainer")
    logger.info("=" * 50)
    logger.info(f"  Output directory: {output_dir}")
    logger.info(f"  Batch size per device: {batch_size}")
    logger.info(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
    logger.info(f"  Effective batch size: {batch_size * gradient_accumulation_steps}")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Number of epochs: {num_epochs}")
    logger.info(f"  Max sequence length: {max_seq_length}")
    if max_steps > 0:
        logger.info(f"  Max steps: {max_steps}")

    # Determine dtype for training - L40S supports bf16
    fp16 = not torch.cuda.is_bf16_supported()
    bf16 = torch.cuda.is_bf16_supported()

    logger.info(f"  Using BF16: {bf16}, FP16: {fp16}")
    logger.info(f"  Packing: ENABLED (critical for GPU utilization)")

    # Build training arguments optimized for GPU utilization
    training_args = {
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "warmup_ratio": DEFAULT_WARMUP_RATIO,
        "num_train_epochs": num_epochs,
        "learning_rate": learning_rate,
        "fp16": fp16,
        "bf16": bf16,
        "logging_steps": DEFAULT_LOGGING_STEPS,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",  # Cosine often works better than linear
        "seed": 3407,
        "output_dir": str(output_dir),
        "save_strategy": "steps",
        "save_steps": DEFAULT_SAVE_STEPS,
        "remove_unused_columns": True,
        "report_to": "none",
        "dataset_text_field": "text",
        "packing": False,  # Disabled to train on all 897 individual samples
        "max_seq_length": max_seq_length,
        "dataset_num_proc": 4,  # Parallel data processing
        "dataloader_num_workers": 4,  # Parallel data loading
        "dataloader_pin_memory": True,  # Faster GPU transfer
        "group_by_length": False,  # Disable when using packing
        "neftune_noise_alpha": 5,  # NEFTune for better generalization
    }

    # Override with max_steps if specified
    if max_steps > 0:
        training_args["max_steps"] = max_steps

    # Add evaluation if we have a validation set
    if eval_dataset is not None and len(eval_dataset) > 0:
        training_args["eval_strategy"] = "steps"
        training_args["eval_steps"] = DEFAULT_EVAL_STEPS
        training_args["per_device_eval_batch_size"] = batch_size
        training_args["load_best_model_at_end"] = True
        training_args["metric_for_best_model"] = "eval_loss"

    # Add custom callback for detailed logging
    progress_callback = TrainingProgressCallback()

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(**training_args),
        callbacks=[progress_callback],
    )

    logger.info("✓ Trainer configured with progress monitoring callback")
    return trainer


def save_model(model, tokenizer, output_dir: Path):
    """Save the fine-tuned model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving model to {output_dir}")

    try:
        # Save LoRA adapters first (always works)
        logger.info("Saving LoRA adapters...")
        model.save_pretrained(str(output_dir / "lora_adapters"))
        tokenizer.save_pretrained(str(output_dir / "lora_adapters"))
        logger.info("✓ LoRA adapters saved")
    except Exception as e:
        logger.warning(f"Could not save LoRA adapters: {e}")

    try:
        # Save as merged 16-bit model
        logger.info("Saving as merged 16-bit model...")
        model.save_pretrained_merged(
            str(output_dir / "merged_16bit"), tokenizer, save_method="merged_16bit"
        )
        logger.info("✓ Merged 16-bit model saved")
    except Exception as e:
        logger.warning(f"Could not save merged model: {e}")

    logger.info(f"✓ Model saved to {output_dir}")


def main(
    train_file: Optional[Path] = None,
    val_file: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    max_samples: Optional[int] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    gradient_accumulation_steps: int = DEFAULT_GRADIENT_ACCUMULATION_STEPS,
    num_epochs: int = DEFAULT_NUM_TRAIN_EPOCHS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_seq_length: int = MAX_SEQ_LENGTH,
):
    """Main fine-tuning execution."""
    print()
    print("=" * 70)
    print("🔥 ERNIE 4.5 Fine-tuning on Indian Stock Market Data")
    print("   Using Unsloth for 2x faster training")
    print("   Optimized for L40S 46GB VRAM - High GPU Utilization Mode")
    print("=" * 70)
    print()

    # Determine data files and output directory
    if train_file is None:
        train_file = TRAIN_FILE
    if val_file is None:
        val_file = VAL_FILE
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting fine-tuning process")
    logger.info(f"  Model: {MODEL_NAME}")
    logger.info(f"  Output directory: {output_dir}")
    if max_samples:
        logger.info(f"  Max samples: {max_samples}")

    # Log GPU info
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logger.info(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")

        # Initial GPU state
        logger.info(
            f"  Initial GPU memory: {torch.cuda.memory_allocated() / 1024**3:.2f}GB allocated"
        )
    else:
        logger.warning("⚠️ No GPU detected! Training will be very slow on CPU.")

    # Start GPU monitoring
    gpu_monitor = GPUMonitor(interval=5.0)
    gpu_monitor.start()

    # Step 1: Load dataset
    logger.info("\n" + "=" * 50)
    logger.info("Step 1: Loading Dataset")
    logger.info("=" * 50)
    try:
        train_dataset = load_conversation_dataset(train_file, max_samples)

        # For quick tests, use fewer validation samples too
        val_max = min(max_samples, 10) if max_samples else None
        eval_dataset = load_conversation_dataset(val_file, val_max)
    except FileNotFoundError as e:
        logger.error(f"Error loading dataset: {e}")
        logger.info("Please run prepare_dataset.py first")
        gpu_monitor.stop()
        return

    # Step 2: Setup model
    logger.info("\n" + "=" * 50)
    logger.info("Step 2: Setting up Model")
    logger.info("=" * 50)
    model, tokenizer = setup_model_and_tokenizer(max_seq_length)

    # Step 3: Setup trainer
    logger.info("\n" + "=" * 50)
    logger.info("Step 3: Configuring Trainer")
    logger.info("=" * 50)
    trainer = setup_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=output_dir,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        max_steps=max_steps,
        max_seq_length=max_seq_length,
    )

    # Step 4: Train
    logger.info("\n" + "=" * 50)
    logger.info("Step 4: Starting Training")
    logger.info("=" * 50)
    logger.info(f"  Training samples: {len(train_dataset)}")
    logger.info(f"  Validation samples: {len(eval_dataset)}")
    logger.info(f"  Epochs: {num_epochs}")
    logger.info(f"  Effective batch size: {batch_size * gradient_accumulation_steps}")

    # Calculate expected steps
    steps_per_epoch = max(
        1, len(train_dataset) // (batch_size * gradient_accumulation_steps)
    )
    total_steps = steps_per_epoch * num_epochs if max_steps <= 0 else max_steps
    logger.info(f"  Estimated steps per epoch: {steps_per_epoch}")
    logger.info(f"  Estimated total steps: {total_steps}")

    print()
    logger.info("🚀 Starting training loop...")
    print()

    try:
        trainer_stats = trainer.train()
        logger.info("\n✅ Training completed successfully!")
        logger.info(f"  Final training loss: {trainer_stats.training_loss:.4f}")
    except KeyboardInterrupt:
        logger.warning("\n⚠️ Training interrupted by user")
    except Exception as e:
        logger.error(f"\n❌ Training failed with error: {e}")
        import traceback

        traceback.print_exc()
        raise
    finally:
        # Stop GPU monitoring and get stats
        gpu_stats = gpu_monitor.stop()
        if gpu_stats:
            logger.info(f"\n📊 GPU Utilization Summary:")
            logger.info(f"  Average GPU utilization: {gpu_stats['avg_gpu']:.1f}%")
            logger.info(f"  Peak GPU utilization: {gpu_stats['max_gpu']:.1f}%")
            logger.info(f"  Average memory utilization: {gpu_stats['avg_mem']:.1f}%")

    # Step 5: Save model
    logger.info("\n" + "=" * 50)
    logger.info("Step 5: Saving Model")
    logger.info("=" * 50)
    save_model(model, tokenizer, output_dir)

    print()
    print("=" * 70)
    logger.info("🎉 Fine-tuning process completed!")
    print("=" * 70)
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Fine-tune ERNIE 4.5 on Indian stock market data using Unsloth",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data arguments
    parser.add_argument(
        "--train-file", type=Path, default=None, help="Path to train.jsonl file"
    )
    parser.add_argument(
        "--val-file", type=Path, default=None, help="Path to val.jsonl file"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of training samples (for quick testing)",
    )

    # Output arguments
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Output directory for saved model"
    )

    # Training arguments
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Per-device training batch size",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=DEFAULT_GRADIENT_ACCUMULATION_STEPS,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=DEFAULT_NUM_TRAIN_EPOCHS,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Alias for --num-epochs"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum training steps (-1 to use epochs)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Learning rate",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=MAX_SEQ_LENGTH,
        help="Maximum sequence length",
    )

    args = parser.parse_args()

    # Handle --epochs alias
    num_epochs = args.epochs if args.epochs is not None else args.num_epochs

    main(
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_epochs=num_epochs,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        max_seq_length=args.max_seq_length,
    )
