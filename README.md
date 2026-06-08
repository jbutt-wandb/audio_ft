# TTS Finetuning with Qwen3

Finetune [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) on a custom single-speaker TTS dataset via HuggingFace [Accelerate](https://huggingface.co/docs/accelerate), with full training metrics + checkpoint artifacts logged to [Weights & Biases](https://wandb.ai).

The training scripts under [`qwen3_tts_finetuning/`](./qwen3_tts_finetuning) are taken from the upstream [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) repo — see [`QwenLM/Qwen3-TTS/finetuning`](https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning) for the original reference implementation. This repo wires them to a W&B-hosted dataset and adds per-step W&B logging + periodic checkpoint upload.

## Prerequisites

- **W&B dataset must already exist.** This repo assumes the training artifact (`train_with_codes.jsonl` + reference `clip_000.wav` + target `clip_*.wav` files) has already been built and published to the W&B project named in `.env`. To produce it, see the companion repo [`jbutt_wandb/audio_ft_data_prep`](https://github.com/jbutt_wandb/audio_ft_data_prep) — that's where raw audio is segmented, transcribed, and codec-tokenized.
- **CUDA GPU strongly recommended.** Full-finetuning the 1.7B base is not feasible on CPU or Mac. The runs in this repo were performed on a [CoreWeave (CW)](https://www.coreweave.com/) cluster with H100 80 GB nodes; any similar single-GPU CUDA box should work.
- `uv` for dependency management, Python 3.12 (pinned in `.python-version`).

## Setup

```bash
uv sync
cp .env_example .env   # then fill in WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT, HUGGINGFACEHUB_API_TOKEN
```

## Processes

The end-to-end workflow is captured in [`run_instructions.md`](./run_instructions.md).

### 1. Load env vars
Every fresh shell, before invoking anything that hits W&B or HF:
```bash
set -a; source .env; set +a
```

### 2. Download the dataset artifact from W&B
Pulls the prepared dataset (produced upstream by the companion repo) into `./artifacts/`:
```bash
uv run download_artifact.py \
    --artifact_name rupert_sheldrake_tts_dataset \
    --artifact_version latest
```

### 3. Stage data at the repo root
The training script expects `audio/` to live at the repo root so the relative paths inside `train_with_codes.jsonl` resolve:
```bash
mkdir audio
cp -r artifacts/rupert_sheldrake_tts_dataset:v2/audio/ ./audio/
```

### 4. Full finetune
Single-GPU full-finetune (no LoRA). Logs per-step metrics to W&B and uploads a model checkpoint artifact every N epochs.
```bash
PYTHONUNBUFFERED=1 PYTHONPATH=qwen3_tts_finetuning uv run python qwen3_tts_finetuning/sft_12hz.py \
  --init_model_path   Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --output_model_path qwen3_tts_finetuning/output \
  --train_jsonl       audio/train_with_codes.jsonl \
  --batch_size 32 \
  --lr 2e-6 \
  --num_epochs 3 \
  --speaker_name      rupert_sheldrake2 \
  --log_every_n_steps 1 \
  --log_artifact_every_n_epochs 10 \
  2>&1 | tee sft.log
```

See [`qwen3_tts_finetuning/README.md`](./qwen3_tts_finetuning/README.md) for full flag reference, longer recommended runs (100 epochs), resume-from-checkpoint, and the metrics tracked in W&B.

### 5. Compare base model vs. finetuned model
Open and run [`compare_inference.ipynb`](./compare_inference.ipynb) — generates a sample utterance from both the base model and the finetuned checkpoint for side-by-side listening.

### 6. Log a per-checkpoint audio comparison table back to the W&B run
Open and run [`log_checkpoint_WBtable_and_resume_runs.ipynb`](./log_checkpoint_WBtable_and_resume_runs.ipynb) — set `RUN_NAME` to a finetuning run you've already completed, then the notebook:
1. Resolves the W&B run by name and enumerates every model checkpoint artifact it produced (one per saved epoch).
2. Generates the same held-out prompts from the base model **once**, then from each checkpoint in turn.
3. [Resumes that same W&B run](https://docs.wandb.ai/models/runs/resuming) (`wandb.init(id=..., resume="must")`) and logs a `wandb.Table` with embedded `wandb.Audio` cells (`reference / base / checkpoint`), so you can hear how the voice evolves across epochs alongside the training metrics.

## Repo layout

```
audio_ft/
├── .env_example                                 # required env vars (W&B + HF)
├── pyproject.toml                               # uv-managed deps
├── download_artifact.py                         # pull dataset artifact from W&B
├── run_instructions.md                          # canonical run recipe
├── compare_inference.ipynb                      # base vs. finetuned A/B
├── log_checkpoint_WBtable_and_resume_runs.ipynb # per-epoch audio table, logged back to the W&B run
└── qwen3_tts_finetuning/                        # training scripts (from QwenLM/Qwen3-TTS)
    ├── README.md                                # full training docs
    ├── dataset.py                               # PyTorch Dataset + collate_fn
    └── sft_12hz.py                              # Accelerate-driven SFT loop with W&B logging
```
