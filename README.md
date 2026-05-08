# VLM QLoRA Fine-Tuning — Document-to-Markdown Generation

> Fine-tuning **Qwen2-VL-2B-Instruct** with QLoRA on Kaggle T4×2 GPUs to convert document images into structured markdown.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
  - [Part 0 — Environment Setup](#part-0--environment-setup)
  - [Part 1 — Dataset Exploration](#part-1--dataset-exploration)
  - [Part 2 — Data Preparation](#part-2--data-preparation)
  - [Part 3 — Dataset Split](#part-3--dataset-split)
  - [Part 4 — QLoRA Fine-Tuning](#part-4--qlora-fine-tuning)
  - [Part 5 — Markdown Generation](#part-5--markdown-generation)
  - [Part 6 — Testing](#part-6--testing)
  - [Bonus — Zero-Shot Baseline](#bonus--zero-shot-baseline)
- [Training Results](#training-results)
- [Local Deployment](#local-deployment)
  - [FastAPI Backend](#fastapi-backend)
  - [React Frontend](#react-frontend)
- [Key Design Decisions](#key-design-decisions)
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
| Deployment | FastAPI + React (local) |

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

Each `.png` is a document page image. Each `.mmd` is the paired ground-truth markdown target.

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
├── backend/
│   ├── main.py                      # FastAPI server
│   ├── model.py                     # Model loading + inference logic
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   │   ├── ImageUploader.tsx
│   │   │   ├── MarkdownRenderer.tsx
│   │   │   ├── StatusBar.tsx
│   │   │   └── LoadingSpinner.tsx
│   └── package.json
├── adapter/                         # Saved LoRA weights (from Kaggle)
│   ├── adapter_config.json
│   └── adapter_model.bin
└── README.md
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
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
```

---

### Part 1 — Dataset Exploration

- Scanned all 2,229 document subfolders using `Path.iterdir()` + `glob("*.png")`
- Matched `.png` to `.mmd` by identical filename stem
- Checked image resolution distribution across 200 samples
- Analyzed markdown length distribution across all 14,236 pairs
- Identified noise: 3 blank, 13 too-short, 56 very-long samples

---

### Part 2 — Data Preparation

**ChatML format per sample:**

```
system:    "You are an expert at converting document images into structured markdown."
user:      [image pixels] + "Convert this document image into structured markdown."
assistant: <ground-truth markdown>
```

**Critical — use processor not tokenizer:**

```python
text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False   # True at inference time
)
```

**Label masking (-100 on prompt tokens):**

```python
labels = input_ids.clone()
labels[:prompt_len] = -100   # model learns only assistant markdown tokens
```

**Filtering rules:**

| Rule | Dropped |
|---|---|
| Blank/whitespace markdown | 3 |
| Markdown < 10 chars | 13 |
| Approx tokens > 2048 | ~56 |
| Corrupt images | 0 |

---

### Part 3 — Dataset Split

```
Train : 80%  → ~11,331 samples
Val   : 20%  → ~2,833  samples
random_seed  = 42
```

- Custom `torch.utils.data.Dataset`
- Dynamic padding collate function (pad to longest in batch)
- `DataLoader`: `pin_memory=True`, `num_workers=2`

---

### Part 4 — QLoRA Fine-Tuning

**4-bit quantization:**

```python
BitsAndBytesConfig(
    load_in_4bit              = True,
    bnb_4bit_compute_dtype    = torch.bfloat16,
    bnb_4bit_use_double_quant = True,
    bnb_4bit_quant_type       = "nf4"
)
```

**LoRA adapter:**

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
| effective batch size | 16 |
| learning_rate | 2e-4 |
| lr_scheduler | cosine with warmup |
| warmup_ratio | 0.03 |
| epochs | 2 |
| optimizer | paged_adamw_32bit |
| precision | fp16 |
| max_length | 2048 |

**Memory settings:**

```python
model.gradient_checkpointing_enable()
model.config.use_cache = False   # training
# model.config.use_cache = True  # re-enable at inference
```

---

### Part 5 — Markdown Generation

```python
model.config.use_cache = True

outputs = model.generate(
    **inputs,
    max_new_tokens = 1024,
    num_beams      = 1,
    eos_token_id   = processor.tokenizer.eos_token_id
)
```

- Greedy decoding (`num_beams=1`) — better than beam search for OCR-style structured generation
- `eos_token_id` set explicitly — prevents infinite generation loops
- Generated markdown compared to ground truth per validation sample
- BLEU / ROUGE-L scores computed per sample

---

### Part 6 — Testing

| Test set | Count |
|---|---|
| Training images | 3 |
| Unseen document images | 3 |
| **Total** | **6** |

Each test sample produces: input image → generated markdown → ground truth comparison.

---

### Bonus — Zero-Shot Baseline

Run base `Qwen2-VL-2B-Instruct` (no LoRA) on the same 6 test images immediately after Part 6. Display 3-way comparison in one visualization cell:

```
| Input image | Zero-shot output | Fine-tuned output |
```

---

## Training Results

| Epoch | Train Loss | Eval Loss | Saved |
|---|---|---|---|
| 1 | 0.1219 | 0.1044 | ✓ best model |
| 2 | — | — | — |

Eval loss lower than train loss after Epoch 1 indicates good generalization with no overfitting.

---

## Local Deployment

### FastAPI Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

**Endpoints:**

| Method | Endpoint | Description |
|---|---|---|
| POST | `/generate` | Upload image → returns markdown + inference time |
| GET | `/health` | Server status check |
| GET | `/model-info` | Model name, adapter path, device |

**Response format:**

```json
{
  "markdown": "# Heading\n\nParagraph text...",
  "inference_time": "2.4s"
}
```

### React Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

**Stack:**

| Library | Purpose |
|---|---|
| Vite + React 18 + TypeScript | Framework |
| react-dropzone | Drag-and-drop image upload |
| react-markdown + remark-gfm | Rendered markdown preview |
| axios | API calls to FastAPI |
| Tailwind CSS | Styling |

**Features:**
- Drag-and-drop or click-to-upload image (PNG, JPEG, WEBP, max 10MB)
- Loading spinner during inference
- Rendered markdown output with syntax highlighting
- Copy markdown button with "Copied!" toggle feedback
- Inference time displayed below output
- StatusBar showing backend health status

---

## Key Design Decisions

**`processor.apply_chat_template()` over tokenizer** — mandatory for Qwen2-VL. Handles image placeholder tokens and vision token sequences that the multimodal architecture requires.

**-100 label masking** — model trains only on assistant markdown tokens, not the instruction prompt. Without this, loss does not converge to a useful output.

**Dynamic padding** — pad each batch to its longest sequence, not a global max. Saves significant VRAM per batch for variable-length markdown outputs.

**Extended LoRA target modules** — including `gate_proj`, `up_proj`, `down_proj` (MLP FFN) alongside attention projections improves structured output generation for document tasks.

**`use_cache=False` during training** — required pair with gradient checkpointing. Re-enable to `True` at inference time for faster generation.

**Greedy decoding at inference** — `num_beams=1` outperforms beam search for OCR-style tasks. Beam search can hallucinate formatting tokens.

**Fixed instruction prompt** — `"Convert this document image into structured markdown."` must be character-identical during training, validation, and FastAPI inference.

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
```

**FastAPI backend:**
```
fastapi
uvicorn
python-multipart
transformers
peft
bitsandbytes
torch
Pillow
```

**React frontend:**
```
react
react-dom
react-dropzone
react-markdown
remark-gfm
axios
typescript
vite
```
