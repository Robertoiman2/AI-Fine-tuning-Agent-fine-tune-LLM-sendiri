"""Inference with a fine-tuned LoRA adapter + base model."""

import sys
import logging
from typing import Optional, List, Dict

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel

import config as cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("inference")


def load_fine_tuned_model(
    adapter_path: Optional[str] = None,
    base_model_id: Optional[str] = None,
) -> tuple:
    """Load base model + LoRA adapter."""
    base_id = base_model_id or cfg.BASE_MODEL_ID
    adapter = adapter_path or cfg.ADAPTER_PATH

    log.info(f"Loading base model: {base_id}")
    bnb_cfg = None
    if cfg.USE_4BIT:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type=cfg.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_use_double_quant=cfg.USE_NESTED_QUANT,
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        quantization_config=bnb_cfg,
        device_map=cfg.DEVICE_MAP,
        trust_remote_code=True,
    )

    log.info(f"Loading adapter from: {adapter}")
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(adapter, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def generate(
    prompt: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> str:
    """Generate a completion for a given prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # strip the input prompt from the output
    return full[len(prompt):].strip()


def chat(
    messages: List[Dict[str, str]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    **gen_kwargs,
) -> str:
    """Chat-format messages → generate."""
    if tokenizer.chat_template is not None:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    else:
        prompt = f"{messages[-1]['content']}" if messages else ""

    return generate(prompt, model, tokenizer, **gen_kwargs)


# ── CLI helper ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, tokenizer = load_fine_tuned_model()
    prompt = " ".join(sys.argv[1:]) or "Tell me about AI fine-tuning."
    print(f"Prompt: {prompt}\n")
    output = generate(prompt, model, tokenizer)
    print(f"Response: {output}")
