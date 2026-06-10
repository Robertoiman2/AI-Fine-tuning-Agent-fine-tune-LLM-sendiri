"""Demo: fine-tune a tiny model on a small sample set, then test inference."""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from datasets import Dataset

# ── Override config for a tiny, fast demo ──────────────────────────────
import config as cfg
cfg.BASE_MODEL_ID = "microsoft/phi-2"
cfg.USE_4BIT = True
cfg.LORA_R = 8
cfg.LORA_ALPHA = 16
cfg.NUM_TRAIN_EPOCHS = 1
cfg.PER_DEVICE_TRAIN_BATCH_SIZE = 2
cfg.GRADIENT_ACCUMULATION_STEPS = 2
cfg.MAX_SEQ_LENGTH = 512
cfg.MAX_STEPS = 10  # just 10 steps
cfg.LOGGING_STEPS = 2
cfg.SAVE_TOTAL_LIMIT = 1
cfg.ADAPTER_PATH = "./adapters/demo_adapter"
cfg.OUTPUT_DIR = "./output/demo"
cfg.REPORT_TO = "none"

from fine_tune import train
from inference import load_fine_tuned_model, generate


def create_dummy_dataset() -> Dataset:
    """A tiny instruction-following dataset for demo purposes."""
    data = {
        "text": [
            "### Instruction: What is 2+2?\n### Response: 2+2 equals 4.",
            "### Instruction: What is the capital of France?\n### Response: The capital of France is Paris.",
            "### Instruction: Explain gravity in one sentence.\n### Response: Gravity is the force that attracts objects with mass toward each other.",
            "### Instruction: What is PEFT?\n### Response: PEFT (Parameter-Efficient Fine-Tuning) is a method that fine-tunes only a small subset of model parameters.",
            "### Instruction: Name a color of the sky.\n### Response: The sky appears blue during a clear day.",
        ]
    }
    return Dataset.from_dict(data)


def main():
    print("=" * 60)
    print("AI Fine-tuning Agent — Demo")
    print("=" * 60)
    print(f"Device: {cfg.DEVICE}")
    print(f"Base model: {cfg.BASE_MODEL_ID}")
    print()

    # ── Step 1: Load dummy dataset ────────────────────────────────────
    print("[1/3] Creating demo dataset ...")
    dataset = create_dummy_dataset()
    print(f"       Dataset size: {len(dataset)} samples")

    # ── Step 2: Fine-tune ─────────────────────────────────────────────
    print("[2/3] Starting QLoRA fine-tuning ...")
    adapter_path = train(dataset=dataset)
    print(f"       Adapter saved to: {adapter_path}")

    # ── Step 3: Inference ─────────────────────────────────────────────
    print("[3/3] Loading fine-tuned model and testing inference ...")
    model, tokenizer = load_fine_tuned_model(adapter_path)

    test_prompts = [
        "### Instruction: What is 2+2?\n### Response:",
        "### Instruction: What is the capital of France?\n### Response:",
    ]
    for prompt in test_prompts:
        output = generate(prompt, model, tokenizer, max_new_tokens=32, temperature=0.1)
        print(f"\nPrompt: {prompt}")
        print(f"Output: {output}")

    print("\n=== Demo completed successfully! ===")


if __name__ == "__main__":
    main()
