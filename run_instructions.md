# Run Instructions

## Set Env Variables
`set -a; source .env; set +a `

## Download Artifact
```
uv run download_artifact.py \
    --artifact_name rupert_sheldrake_tts_dataset \
    --artifact_version latest
```

## Move Data
1. Copy the artifact directory to root
```
mkdir audio;
cp -r artifacts/rupert_sheldrake_tts_dataset:v2/audio/ ./audio/
```
## Perform Full Finetuning
```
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

## Compare Base Model and FineTuned Model
Run the `compare_inference.ipynb` notebook