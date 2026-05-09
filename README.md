# VLM QLoRA Fine-Tuning — Document-to-Markdown Generation

> Fine-tuning **Qwen2-VL-2B-Instruct** with QLoRA on Kaggle T4×2 GPUs to convert document images into structured markdown.

🔗 **Live Demo:** [HuggingFace Spaces](https://huggingface.co/spaces/ImranAliNaeem/qwen2vl-document-markdown)

---

## Table of Contents

- [Overview](#overview)
- [Training Results](#training-results)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Key Design Decisions](#key-design-decisions)
- [Deployment](#deployment)
- [Requirements](#requirements)

---

## Overview

| Item | Detail |
|---|---|
| Model | Qwen2-VL-2B-Instruct |
| Fine-tuning method | QLoRA (4-bit NF4 + LoRA adapters) |
| Task | Document image → structured markdown |
| Dataset | Nougat Training Dataset Example (Kaggle) |
| Platform | Kaggle · GPU T4 ×2 |
| Framework | PyTorch + HuggingFace Transformers + PEFT |
| Deployment | Gradio on HuggingFace Spaces |

---

## Training Results

| Epoch | Train Loss | Eval Loss | Saved |
|---|---|---|---|
| 1 | 0.1219 | 0.1044 | ✓ |
| 2 | 0.0732 | 0.0993 | ✓ best |

| Metric | Score |
|---|---|
| ROUGE-1 | 0.9214 |
| ROUGE-2 | 0.9093 |
| ROUGE-L | 0.9188 |
| BLEU | 0.8444 |

---

## Dataset

**Source:** [Nougat Training Dataset Example](https://www.kaggle.com/datasets/zphilip/nougat-training-dataset-example)

**Structure:**
```
0508/
├── astro-ph0508001/
│   ├── 01.png
│   ├── 01.mmd
│   ├── 02.png
│   ├── 02.mmd
│   └── ...
├── astro-ph0508004/
└── ...
```

Each `.png` is a document page image. Each `.mmd` is the paired ground-truth markdown target. No JSONL index — pairing is by matching filename stem within each folder.

**Stats:**

| Metric | Value |
|---|---|
| Total pairs | 14,236 |
| Document folders | 2,229 |
| Image resolution | Fixed 816×1056 px |
| Corrupt images | 0 |
| Avg markdown length | ~3,167 chars (~800–1000 tokens) |
| Usable after filtering | ~14,164 |
| Domain | Scientific papers (astrophysics, math, physics, CS) |

---

## Project Structure

```
project/
├── notebook/
│   └── vlm_qlora_finetune.ipynb     # Full Kaggle training notebook
├── app.py                           # Gradio app (HuggingFace Spaces)
├── requirements.txt                 # Spaces dependencies
├── adapter_config.json              # LoRA adapter config
├── adapter_model.safetensors        # LoRA adapter weights (73.9 MB)
└── processor/
    ├── chat_template.jinja
    ├── processor_config.json
    ├── tokenizer.json
    └── tokenizer_config.json
```

---

## Pipeline

### Part 0 — Environment Setup

```python
!pip install -q transformers peft bitsandbytes datasets accelerate evaluate rouge-score

# Verify dual GPU
print("GPU count:", torch.cuda.device_count())
# → Tesla T4 + Tesla T4

# Global seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
```

---

### Part 1 — Dataset Exploration

- Scanned all 2,229 subfolders using `Path.iterdir()` + `glob("*.png")`
- Matched `.png` to `.mmd` by identical filename stem — no JSONL needed
- Checked image resolution: all fixed at 816×1056 px
- Analyzed markdown length distribution across all 14,236 pairs
- Identified noise: 3 blank, 13 too-short, 56 very-long samples

---

### Part 2 — Data Preparation · ChatML Format

**ChatML format per sample:**

```
system:    "You are an expert at converting document images into structured markdown."
user:      [image pixels] + "Convert this document image into structured markdown."
assistant: <ground-truth markdown>
```

**Critical — use processor not tokenizer:**

```python
# training
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=False
)
# inference
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
```

**Label masking (-100 on prompt tokens):**

```python
labels = input_ids.clone()
labels[:prompt_len] = -100   # model learns only assistant markdown tokens
```

**Filtering rules applied:**

| Rule | Dropped |
|---|---|
| Blank/whitespace markdown | 3 |
| Markdown < 10 chars | 13 |
| Approx tokens > 1536 | ~56 |
| Corrupt images | 0 |

---

### Part 3 — Dataset Split

```
Train : 80%  → ~11,331 samples   (train_data)
Val   : 20%  → ~2,833  samples   (val_data)
random_seed  = 42
```

- Custom `torch.utils.data.Dataset`
- Dynamic padding collate function — pad to longest in batch
- `DataLoader`: `pin_memory=True`, `num_workers=0`

---

### Part 4 — QLoRA Fine-Tuning

**4-bit quantization config:**

```python
BitsAndBytesConfig(
    load_in_4bit              = True,
    bnb_4bit_compute_dtype    = torch.bfloat16,
    bnb_4bit_use_double_quant = True,
    bnb_4bit_quant_type       = "nf4"
)
```

**LoRA adapter config:**

```python
LoraConfig(
    r              = 16,
    lora_alpha     = 32,
    lora_dropout   = 0.05,
    target_modules = ["q_proj","k_proj","v_proj","o_proj",
                      "gate_proj","up_proj","down_proj"],
    bias           = "none",
    task_type      = "CAUSAL_LM"
)
```

**Training hyperparameters:**

| Param | Value |
|---|---|
| per_device_train_batch_size | 2 |
| gradient_accumulation_steps | 4 |
| effective batch size | 8 |
| learning_rate | 2e-4 |
| lr_scheduler | cosine with warmup |
| warmup_ratio | 0.03 |
| epochs | 2 |
| optimizer | paged_adamw_32bit |
| precision | fp16 |
| max_length | 1536 |

**Memory settings:**

```python
model.gradient_checkpointing_enable()
model.config.use_cache = False   # training — T4 auto-enforces this
# model.config.use_cache = True  # re-enable at inference
```

---

### Part 5 — Markdown Generation · Validation Set

```python
model.config.use_cache = True

outputs = model.generate(
    **inputs,
    max_new_tokens = 1024,
    num_beams      = 1,
    eos_token_id   = processor.tokenizer.eos_token_id
)
```

- 50 validation samples evaluated with tqdm progress bar
- BLEU / ROUGE-L computed using HuggingFace `evaluate` library

---

### Part 6 — Testing · 6 Image Outputs

| Test set | Count |
|---|---|
| Training images | 3 |
| Unseen document images | 3 |
| **Total** | **6** |

Unseen images included: IEEE networking paper, ML research paper, resume — all outside training domain. Model generalized well across all document types.

---

### Bonus — Zero-Shot Baseline

Base `Qwen2-VL-2B-Instruct` (no LoRA) run on same 6 test images after Part 6:

```python
del model
torch.cuda.empty_cache()
# load base model without PeftModel
```

3-way comparison: `Input image | Zero-shot output | Fine-tuned output`

**Observation:** Fine-tuned model significantly outperformed zero-shot on heading detection, equation formatting, citation structure, and multi-column layout handling.

---

## Key Design Decisions

**`processor.apply_chat_template()` over tokenizer** — mandatory for Qwen2-VL. Handles image placeholder tokens and vision token sequences the multimodal architecture requires.

**-100 label masking** — model trains only on assistant markdown tokens. Without this loss does not converge to useful output.

**Dynamic padding** — pad each batch to its longest sequence. Saves significant VRAM vs global max padding for variable-length markdown outputs.

**Extended LoRA target modules** — `gate_proj`, `up_proj`, `down_proj` (MLP FFN) alongside attention projections improves structured output generation for document tasks.

**`use_cache=False` during training** — required pair with gradient checkpointing. Re-enable to `True` at inference time.

**Greedy decoding** — `num_beams=1` outperforms beam search for OCR-style structured generation. Beam search can hallucinate formatting tokens.

**Fixed instruction prompt** — `"Convert this document image into structured markdown."` must be character-identical during training, validation, and Gradio inference.

**`num_workers=0`** — avoids `AssertionError: can only test a child process` DataLoader cleanup warnings on Kaggle multi-GPU environment.

---

## Deployment

### Gradio on HuggingFace Spaces

```
Space: https://huggingface.co/spaces/ImranAliNaeem/qwen2vl-document-markdown
Hardware: CPU Basic (free tier)
```

**Inference flow:**
1. Load processor from `./processor/`
2. Load `Qwen2-VL-2B-Instruct` in `float32` on CPU from HuggingFace Hub
3. Apply LoRA adapter via `PeftModel.from_pretrained()` from Space root
4. Gradio Interface: `gr.Image(type="pil")` input → `gr.Markdown` output
5. `show_progress="full"` — visible spinner during inference

> ⚠️ CPU inference takes 2–3 minutes per image on free tier.

---

## Requirements

**Kaggle notebook:**
```
transformers
peft
bitsandbytes
datasets
accelerate
evaluate
rouge-score
torch
torchvision
```

**HuggingFace Spaces (`requirements.txt`):**
```
transformers>=4.45.0
peft>=0.13.0
accelerate>=0.34.0
torch>=2.0.0
torchvision
Pillow
gradio>=4.0.0
```
