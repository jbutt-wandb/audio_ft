# Fine-tuning Qwen3-TTS-12Hz-1.7B/0.6B-Base

Copied verbatim from [QwenLM/Qwen3-TTS @ main/finetuning](https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning); this repo wires the scripts to a dataset published as a W&B Artifact by the companion repo [`jbutt_wandb/audio_ft_data_prep`](https://github.com/jbutt_wandb/audio_ft_data_prep), and adds W&B logging for training metrics + checkpoint artifacts.

Single-speaker fine-tuning only. The Base 12 Hz head (1.7B or 0.6B) is full-finetuned (no LoRA) on `(audio, text, ref_audio)` rows that share one reference speaker. The output checkpoint inserts the new speaker embedding at ID `3000`.

---

## Repository layout

All commands below are launched from the **repo root** (`/Users/jbutt/Developer/audio_ft/`):

```
audio_ft/
├── audio/                              ← dataset (downloaded from W&B; see "Data" below)
│   ├── train_with_codes.jsonl
│   └── clips/clip_*.wav
├── pyproject.toml                      ← uv-managed deps for the whole repo
├── download_artifact.py                ← pulls the dataset artifact from W&B
└── qwen3_tts_finetuning/               ← THIS DIR
    ├── README.md
    ├── prepare_data.py                 ← audio → discrete codec codes (normally done upstream)
    ├── dataset.py                      ← PyTorch Dataset + collate_fn
    └── sft_12hz.py                     ← SFT loop with W&B logging
```

The codec-code extraction (`prepare_data.py`) is normally already done upstream in the [`jbutt_wandb/audio_ft_data_prep`](https://github.com/jbutt_wandb/audio_ft_data_prep) repo, so the artifact you download already contains `train_with_codes.jsonl`. Step 1 below can be skipped in that case.

Launching from the repo root with `PYTHONPATH=qwen3_tts_finetuning` is what makes both pieces work simultaneously: `dataset.py`'s relative import (`from dataset import TTSDataset` inside `sft_12hz.py`) resolves, AND the `audio/clips/...` paths inside the JSONL resolve without any copies or symlinks.

---

## Installation

### Local (development / Mac)

Project venv is `uv`-managed, pinned to Python 3.12. From the **repo root**:

```bash
uv sync
```

That installs `qwen-tts`, `transformers==4.57.3`, `accelerate==1.12.0`, `torch`, `librosa`, `soundfile`, `wandb`, `tensorboard` etc. On Mac you'll see a runtime warning that flash-attn isn't installed — expected; the scripts fall back to PyTorch's manual attention locally. You wouldn't fine-tune on Mac anyway.

### Remote GPU cluster

Assumes CUDA-12.x + NVIDIA drivers provisioned, `uv` on PATH, repo synced over (e.g. `rsync -a --exclude .venv` from your workstation).

```bash
# 1. Same lockfile as local
uv sync

# 2. Sanity check
uv run python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"
```

`sft_12hz.py` uses `attn_implementation="sdpa"` (PyTorch's built-in scaled-dot-product attention). flash-attn 2 is faster but its prebuilt wheels lag torch releases; if you want it, see [flash-attention installation](https://github.com/Dao-AILab/flash-attention#installation), then edit the two `attn_implementation="sdpa"` lines in `sft_12hz.py` (around line 96 + the inference snippet below).

### Auth env vars

Put these in `.env` at the repo root (or export them in the cluster job):

```
HUGGINGFACEHUB_API_TOKEN=hf_...   # Qwen base models are gated
WANDB_API_KEY=...                 # for W&B run + artifact logging
WANDB_ENTITY=wandb-smle
WANDB_PROJECT=jb_qwen_tts
```

Pre-warm the HF cache once on the cluster so the first training run doesn't stall on a 7 GB download:
```bash
uv run huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base
uv run huggingface-cli download Qwen/Qwen3-TTS-Tokenizer-12Hz
```

---

## Data

The dataset lives at `audio/` in the repo root — `audio/train_with_codes.jsonl` (99 training rows, codec codes already extracted upstream) + `audio/clips/clip_000.wav` (the canonical `ref_audio`) + `audio/clips/clip_001.wav … clip_099.wav` (training targets). It is produced and published as a W&B Artifact by the [`jbutt_wandb/audio_ft_data_prep`](https://github.com/jbutt_wandb/audio_ft_data_prep) companion repo.

On a fresh cluster node, pull it back from W&B (the repo root also ships `../download_artifact.py` as a thin wrapper around this):

```bash
uv run python - <<'PY'
import wandb
api = wandb.Api()
art = api.artifact("wandb-smle/jb_qwen_tts/rupert_sheldrake_tts_dataset:latest")
art.download(root=".")    # → ./audio/train_raw.jsonl + ./audio/clips/*.wav
PY
```

---

## Workflow

All commands run from the **repo root**. `PYTHONPATH=qwen3_tts_finetuning` lets the scripts import `dataset.py` while still resolving the JSONL's `audio/...` paths against the repo root.

### 0) Load env vars (every new shell)

```bash
set -a; source .env; set +a   # exports WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT, HUGGINGFACEHUB_API_TOKEN
```

### 1) Prepare data (extract `audio_codes`) — skip if `audio/train_with_codes.jsonl` already exists

```bash
PYTHONPATH=qwen3_tts_finetuning uv run python qwen3_tts_finetuning/prepare_data.py \
  --device cuda:0 \
  --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \
  --input_jsonl  audio/train_raw.jsonl \
  --output_jsonl audio/train_with_codes.jsonl
```

### 2) Long training run — 100 epochs, batch_size=32, per-step logging

This is the recommended run. Per-step terminal output with TTS-relevant metrics, per-step W&B logging, checkpoint artifacts uploaded every 10 epochs. Launch under `tmux` so an SSH disconnect doesn't take it out.

```bash
tmux new -s sft   # then paste the command below; detach with Ctrl-b d, reattach with: tmux attach -t sft

PYTHONUNBUFFERED=1 PYTHONPATH=qwen3_tts_finetuning uv run python qwen3_tts_finetuning/sft_12hz.py \
  --init_model_path   Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --output_model_path qwen3_tts_finetuning/output \
  --train_jsonl       audio/train_with_codes.jsonl \
  --batch_size 32 \
  --lr 2e-6 \
  --num_epochs 100 \
  --speaker_name      rupert_sheldrake \
  --log_every_n_steps 1 \
  --log_artifact_every_n_epochs 10 \
  2>&1 | tee sft.log
```

Approx ~400 training steps (99 rows / batch_size=32 = 4 steps per epoch × 100 epochs). On H100 80 GB expect ~10-15 min of GPU compute, plus a multi-minute checkpoint save + W&B upload at every 10th epoch.

If you want faster convergence and have LR headroom, try `--lr 8e-6` (linear scaling for the 4× batch bump from earlier bs=8 runs). Watch `train/grad_norm` — if it spikes above ~5 the LR is too high.

### 2b) Short smoke run — sanity check the setup in <5 min

```bash
PYTHONPATH=qwen3_tts_finetuning uv run python qwen3_tts_finetuning/sft_12hz.py \
  --init_model_path   Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --output_model_path qwen3_tts_finetuning/output \
  --train_jsonl       audio/train_with_codes.jsonl \
  --batch_size 8 --lr 2e-6 --num_epochs 1 \
  --speaker_name      rupert_sheldrake \
  --log_artifact_every_n_epochs 1
```

### 3) W&B logging — what's tracked

Every step (subject to `--log_every_n_steps`, default 1) emits a single terminal line and one W&B point with:

| Metric | Meaning |
|---|---|
| `train/loss` | Combined objective: `outputs_loss + 0.3 * sub_talker_loss` |
| `train/outputs_loss` | Cross-entropy on codec channel 0 (the only directly supervised channel) |
| `train/perplexity` | `exp(outputs_loss)` — intuitive "uncertainty per token", easier to compare across runs |
| `train/sub_talker_loss` | Depth-head loss for codec channels 1-15 (fine timbral detail) |
| `train/accuracy_ch0` | Argmax accuracy on codec channel 0 — best single "is it learning the voice" gauge |
| `train/grad_norm` | Pre-clip global gradient norm (clip threshold is 1.0). Stable = ok; spiking = LR too high |
| `train/tokens_per_step` | Number of supervised codec tokens this step — confirms batches aren't all padding |
| `train/samples_per_sec` / `train/tokens_per_sec` | Throughput. Low + low GPU mem = room to grow batch_size |
| `train/gpu_memory_gb` | Currently allocated VRAM. Near 80 = OOM risk |
| `train/lr`, `train/epoch` | LR and epoch number |

Terminal line is one line per step, e.g.:
```
ep   0/99 | step   0 (g    1) | loss 14.5697 | ce 11.4203 ppl  91.0k | sub  9.213 | acc   1.2% | grad   8.94 | toks   480 |   2.3 s/s | gpu  18.4 GB
```

**Checkpoint artifacts** (every `--log_artifact_every_n_epochs` epochs, plus always the final epoch):
- Name: `wandb-smle/jb_qwen_tts/{speaker_name}_qwen3_tts` (override with `--artifact_name`)
- Type: `model` — appears in the W&B Models registry
- Aliases: `epoch-{N}` per version + auto `:latest`
- Metadata: `speaker_name`, `epoch`, `init_model_path`, `lr`, `batch_size`, `num_epochs`, `spk_id=3000`

**Storage note:** Each checkpoint is ~3.5 GB. With `--log_artifact_every_n_epochs 10` over 100 epochs you upload ~35 GB total (epochs 0, 10, 20, …, 90, 99). Lower the cadence to thin further.

**Other knobs:**
- `--no_wandb` — disable W&B entirely (still writes local checkpoints)
- `--log_every_n_steps N` — W&B metric cadence (terminal is always per-step)
- `--run_name`, `--artifact_name`, `--wandb_project`, `--wandb_entity` — overrides

### 4) Inference test

```python
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

device = "cuda:0"
tts = Qwen3TTSModel.from_pretrained(
    "qwen3_tts_finetuning/output/checkpoint-epoch-99",
    device_map=device,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
)
wavs, sr = tts.generate_custom_voice(
    text="She said she would be here by noon.",
    speaker="rupert_sheldrake",
)
sf.write("output.wav", wavs[0], sr)
```

### 5) Resume from a previous checkpoint

`sft_12hz.py` accepts a checkpoint dir as `--init_model_path` directly. The script auto-detects it (looks for a `checkpoint-epoch-` segment in the path plus a `model.safetensors`) and prints a `[resume]` banner at startup. Resume support requires `--save_full_state=True` (now the default — older checkpoints written before this flag existed will not resume cleanly).

**Option A — local checkpoint on the cluster:**
```bash
PYTHONUNBUFFERED=1 PYTHONPATH=qwen3_tts_finetuning uv run python qwen3_tts_finetuning/sft_12hz.py \
  --init_model_path   qwen3_tts_finetuning/output/checkpoint-epoch-99 \
  --output_model_path qwen3_tts_finetuning/output_resume_v1 \
  --train_jsonl       audio/train_with_codes.jsonl \
  --batch_size 32 --lr 5e-7 --num_epochs 50 \
  --speaker_name      rupert_sheldrake \
  --artifact_name     rupert_sheldrake_qwen3_tts_resume_v1 \
  --log_every_n_steps 1 \
  --log_artifact_every_n_epochs 10 \
  2>&1 | tee sft-resume.log
```

**Option B — pull a checkpoint from W&B first, then resume:**
```bash
RESUME_CKPT=$(uv run python - <<'PY'
import wandb
art = wandb.Api().artifact("wandb-smle/jb_qwen_tts/rupert_sheldrake_qwen3_tts:latest")
print(art.download())
PY
)
# Then pass --init_model_path "$RESUME_CKPT" to the command from Option A.
```

**Important when resuming:**
- Use a **different `--output_model_path`** (`output_resume_v1`, etc.) so `checkpoint-epoch-N/` dirs don't collide with the previous run's.
- Use a **different `--artifact_name`** so the resumed run's W&B artifacts don't overlay versions of the original.
- Consider **lowering `--lr`** (e.g. `5e-7` vs the original `2e-6`) — at the late-stage loss the model is already at, a smaller LR makes finer adjustments.
- **Caveats:**
  - Epoch counter restarts at 0 — the resumed run's `epoch-0` is conceptually "epoch 100 overall".
  - Optimizer (AdamW) state is not restored; first ~5-20 steps may show elevated `train/grad_norm` as Adam re-estimates its moments. Settles within an epoch.
  - Checkpoints from runs **before** the `--save_full_state` change were inference-only (dropped `speaker_encoder`). Those can still be used for inference but **cannot be safely resumed for training**.

---

## One-click shell script (cluster)

```bash
#!/usr/bin/env bash
set -e
cd /path/to/audio_ft                               # repo root

set -a; source .env; set +a                        # WANDB_*, HUGGINGFACEHUB_API_TOKEN
export PYTHONUNBUFFERED=1
export PYTHONPATH=qwen3_tts_finetuning

uv run python qwen3_tts_finetuning/prepare_data.py \
  --device cuda:0 \
  --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \
  --input_jsonl  audio/train_raw.jsonl \
  --output_jsonl audio/train_with_codes.jsonl

uv run python qwen3_tts_finetuning/sft_12hz.py \
  --init_model_path   Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --output_model_path qwen3_tts_finetuning/output \
  --train_jsonl       audio/train_with_codes.jsonl \
  --batch_size 32 --lr 2e-6 --num_epochs 100 \
  --speaker_name      rupert_sheldrake \
  --log_every_n_steps 1 \
  --log_artifact_every_n_epochs 10 \
  2>&1 | tee sft.log
```
