# AI Fine-tuning Agent

Fine-tune your own LLMs with **QLoRA** (4-bit quantised LoRA) using PEFT & TRL.  
GPU-accelerated (CUDA), memory-efficient, works on consumer GPUs.

---

## Features

- **QLoRA fine-tuning** — 4-bit NormalFloat quantisation, paged optimisers, gradient checkpointing
- **PEFT + TRL** — `SFTTrainer` with packing, chat-template support, flexible data loading
- **Multiple data sources** — Hugging Face datasets, local CSV/JSON/JSONL
- **Inference** — load adapter + base model for generation
- **Fully configurable** — via `.env` or `config.py`
- **GPU / CPU** — auto-detects device

---

## Requirements

- Python 3.10+
- CUDA-capable GPU with ≥8 GB VRAM (for 4-bit training on 7B models)
- Or CPU only (very slow — for testing only)

## Setup

```bash
# 1. Clone and enter
git clone https://github.com/your-org/AI-Fine-tuning-Agent.git
cd AI-Fine-tuning-Agent

# 2. Run setup (creates venv, installs PyTorch + deps)
chmod +x setup.sh
./setup.sh

# 3. Activate
source .venv/bin/activate
```

## Usage

### Fine-tune a model

```bash
# From a Hugging Face dataset
python fine_tune.py hf://datasets/Abirate/english_quotes

# From a local CSV file
python fine_tune.py ./my_data.csv

# From JSONL
python fine_tune.py ./my_data.jsonl
```

### Configuration

Edit `config.py` or use environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `BASE_MODEL_ID` | `microsoft/phi-2` | Base model (HF Hub ID) |
| `LORA_R` | `16` | LoRA rank |
| `LORA_ALPHA` | `32` | LoRA alpha |
| `USE_4BIT` | `true` | Enable 4-bit QLoRA |
| `NUM_TRAIN_EPOCHS` | `3` | Training epochs |
| `LEARNING_RATE` | `2e-4` | Learning rate |
| `PER_DEVICE_TRAIN_BATCH_SIZE` | `4` | Batch size per device |
| `MAX_SEQ_LENGTH` | `2048` | Max sequence length |

### Inference with fine-tuned adapter

```bash
python inference.py "What is QLoRA?"
```

### Run the demo

```bash
python examples/demo.py
```

---

## GPU Setup Tips

1. **Check CUDA version**: `nvcc --version` or `nvidia-smi`
2. **Install matching PyTorch**: `pip install torch --index-url https://download.pytorch.org/whl/cu118` (adjust for your CUDA)
3. **Monitor VRAM**: `watch -n 1 nvidia-smi`

For 7B models with QLoRA, expect ~6–8 GB VRAM.

---

## Project Structure

```
AI-Fine-tuning-Agent/
├── config.py          # Configuration (model, training, device)
├── fine_tune.py       # QLoRA training loop via SFTTrainer
├── data_prep.py       # Dataset loading & formatting
├── inference.py       # Inference with LoRA adapter
├── requirements.txt   # Python dependencies
├── setup.sh           # Automated setup script
├── .gitignore
├── examples/
│   └── demo.py        # End-to-end demo on tiny dataset
└── README.md
```

---

## License

MIT
