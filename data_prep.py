"""Dataset loading and formatting for fine-tuning."""

import json
import csv
from pathlib import Path
from typing import Optional, Union, List, Dict

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer


def load_hf_dataset(
    path_or_name: str,
    split: str = "train",
    subset: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Dataset:
    """Load a dataset from Hugging Face Hub or local parquet/arrow."""
    ds = load_dataset(path_or_name, subset, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_local_file(path: Union[str, Path]) -> Dataset:
    """Load CSV or JSON[L] file into a HuggingFace Dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix == ".csv":
        return Dataset.from_csv(str(path))
    elif path.suffix == ".json":
        return Dataset.from_json(str(path))
    elif path.suffix == ".jsonl":
        return Dataset.from_json(str(path))
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}. Use .csv, .json, or .jsonl.")


def _get_chat_format(
    messages: List[Dict[str, str]],
    tokenizer: AutoTokenizer,
    add_generation_prompt: bool = False,
) -> str:
    """Apply chat-template if tokenizer has one, else basic format."""
    if tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt,
        )
    # fallback: simple format
    lines = []
    for msg in messages:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def format_chat_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    text_field: str = "text",
    prompt_col: str = "prompt",
    completion_col: str = "completion",
    format_type: str = "text",
    max_length: int = 2048,
) -> Dataset:
    """
    Format a dataset for SFT. Supports three modes:
      - "text": plain text (already in `text_field` column)
      - "prompt-completion": two columns → chat template
      - "messages": list of message dicts in a single column
    """
    def _format_row(row):
        if format_type == "text":
            return {text_field: row[text_field]}
        elif format_type == "prompt-completion":
            messages = [
                {"role": "user", "content": row[prompt_col]},
                {"role": "assistant", "content": row[completion_col]},
            ]
            text = _get_chat_format(messages, tokenizer)
            return {text_field: text}
        elif format_type == "messages":
            text = _get_chat_format(row.get("messages", []), tokenizer)
            return {text_field: text}
        else:
            raise ValueError(f"Unknown format_type: {format_type}")

    return dataset.map(_format_row, remove_columns=dataset.column_names)


def load_and_format(
    source: str,
    tokenizer: AutoTokenizer,
    split: str = "train",
    subset: Optional[str] = None,
    max_samples: Optional[int] = None,
    text_field: str = "text",
    format_type: str = "text",
    prompt_col: str = "prompt",
    completion_col: str = "completion",
    max_length: int = 2048,
) -> Dataset:
    """One-stop: load + format dataset."""
    if source.startswith("hf://"):
        source = source[5:]
        ds = load_hf_dataset(source, split, subset, max_samples)
    else:
        ds = load_local_file(source)
        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

    ds = format_chat_dataset(
        ds, tokenizer, text_field,
        prompt_col, completion_col, format_type, max_length,
    )
    return ds
