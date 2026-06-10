"""Configuration for AI Fine-tuning Agent."""

import os
import torch
from dotenv import load_dotenv

load_dotenv()

# ── Model ─────────────────────────────────────────────────────────────
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "microsoft/phi-2")  # tiny default for demo
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "./adapters/lora_adapter")

# ── QLoRA params ──────────────────────────────────────────────────────
LORA_R = int(os.getenv("LORA_R", "16"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "32"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0.05"))
TARGET_MODULES = os.getenv("TARGET_MODULES", "q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj")
USE_4BIT = os.getenv("USE_4BIT", "true").lower() == "true"
BNB_4BIT_COMPUTE_DTYPE = os.getenv("BNB_4BIT_COMPUTE_DTYPE", "float16")  # float16|bfloat16|float32
BNB_4BIT_QUANT_TYPE = os.getenv("BNB_4BIT_QUANT_TYPE", "nf4")
USE_NESTED_QUANT = os.getenv("USE_NESTED_QUANT", "false").lower() == "true"

# ── Training ──────────────────────────────────────────────────────────
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
NUM_TRAIN_EPOCHS = int(os.getenv("NUM_TRAIN_EPOCHS", "3"))
PER_DEVICE_TRAIN_BATCH_SIZE = int(os.getenv("PER_DEVICE_TRAIN_BATCH_SIZE", "4"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "4"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "-1"))  # -1 = use epochs
WARMUP_RATIO = float(os.getenv("WARMUP_RATIO", "0.03"))
LOGGING_STEPS = int(os.getenv("LOGGING_STEPS", "25"))
SAVE_STEPS = int(os.getenv("SAVE_STEPS", "0"))  # 0 = save at epoch end
SAVE_TOTAL_LIMIT = int(os.getenv("SAVE_TOTAL_LIMIT", "2"))
MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "2048"))
PACKING = os.getenv("PACKING", "false").lower() == "true"
DATASET_TEXT_FIELD = os.getenv("DATASET_TEXT_FIELD", "text")
REPORT_TO = os.getenv("REPORT_TO", "none")

# ── Device ────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_MAP = "auto" if DEVICE == "cuda" else None
