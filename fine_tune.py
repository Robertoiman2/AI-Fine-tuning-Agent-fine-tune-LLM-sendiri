"""Fine-tune an LLM with QLoRA via PEFT + TRL SFTTrainer."""

import sys
import logging
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import Dataset

import config as cfg
from data_prep import load_and_format

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("fine_tune")


def _get_bnb_config() -> Optional[BitsAndBytesConfig]:
    """Build 4-bit quantisation config if USE_4BIT is True."""
    if not cfg.USE_4BIT:
        return None

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    compute_dtype = dtype_map.get(cfg.BNB_4BIT_COMPUTE_DTYPE, torch.float16)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=cfg.BNB_4BIT_QUANT_TYPE,
        bnb_4bit_use_double_quant=cfg.USE_NESTED_QUANT,
    )


def _get_lora_config() -> LoraConfig:
    target_modules = [m.strip() for m in cfg.TARGET_MODULES.split(",")]
    return LoraConfig(
        r=cfg.LORA_R,
        lora_alpha=cfg.LORA_ALPHA,
        lora_dropout=cfg.LORA_DROPOUT,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )


def load_base_model() -> tuple:
    """Load base model + tokenizer with optional 4-bit quantisation."""
    bnb_cfg = _get_bnb_config()

    log.info(f"Loading base model: {cfg.BASE_MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.BASE_MODEL_ID,
        quantization_config=bnb_cfg,
        device_map=cfg.DEVICE_MAP,
        trust_remote_code=True,
        use_cache=False,
    )

    if cfg.USE_4BIT:
        model = prepare_model_for_kbit_training(model)

    # Enable gradient checkpointing for memory saving
    model.gradient_checkpointing_enable()

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.BASE_MODEL_ID,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def train(
    dataset: Optional[Dataset] = None,
    dataset_source: Optional[str] = None,
    resume_from_checkpoint: Optional[str] = None,
) -> str:
    """
    Run QLoRA fine-tuning. Provide either a pre-loaded `dataset`
    or a `dataset_source` string (path or HF ID).
    Returns the output directory path.
    """
    model, tokenizer = load_base_model()
    lora_cfg = _get_lora_config()

    # ── Dataset ────────────────────────────────────────────────────
    if dataset is None:
        if dataset_source is None:
            raise ValueError("Provide either `dataset` or `dataset_source`.")
        log.info(f"Loading dataset from: {dataset_source}")
        dataset = load_and_format(
            source=dataset_source,
            tokenizer=tokenizer,
            text_field=cfg.DATASET_TEXT_FIELD,
            format_type="text",
        )

    log.info(f"Dataset size: {len(dataset)}")

    # ── Training arguments ─────────────────────────────────────────
    max_steps_arg = cfg.MAX_STEPS if cfg.MAX_STEPS > 0 else -1

    training_args = TrainingArguments(
        output_dir=cfg.OUTPUT_DIR,
        num_train_epochs=cfg.NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=cfg.PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=cfg.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=cfg.LEARNING_RATE,
        warmup_ratio=cfg.WARMUP_RATIO,
        logging_steps=cfg.LOGGING_STEPS,
        save_steps=cfg.SAVE_STEPS if cfg.SAVE_STEPS > 0 else None,
        save_total_limit=cfg.SAVE_TOTAL_LIMIT,
        max_steps=max_steps_arg,
        fp16=(cfg.DEVICE == "cuda"),
        bf16=False,
        report_to=cfg.REPORT_TO if cfg.REPORT_TO != "none" else None,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False if torch.cuda.device_count() > 1 else None,
    )

    # ── Trainer ────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=lora_cfg,
        max_seq_length=cfg.MAX_SEQ_LENGTH,
        packing=cfg.PACKING,
        dataset_text_field=cfg.DATASET_TEXT_FIELD,
    )

    # ── Train ──────────────────────────────────────────────────────
    log.info("Starting training ...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # ── Save adapter ───────────────────────────────────────────────
    save_path = cfg.ADAPTER_PATH
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    log.info(f"LoRA adapter saved to {save_path}")

    return save_path


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else None
    train(dataset_source=source)
