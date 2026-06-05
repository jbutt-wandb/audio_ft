# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import gc
import json
import math
import os
import shutil
import time

import torch
import wandb
from accelerate import Accelerator
from dataset import TTSDataset
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig


def _fmt_ppl(p: float) -> str:
    """Compact perplexity formatter for one-line terminal logs."""
    if p < 1e3:
        return f"{p:.1f}"
    if p < 1e6:
        return f"{p / 1e3:.1f}k"
    if p < 1e9:
        return f"{p / 1e6:.1f}M"
    return f"{p:.1e}"


target_speaker_embedding = None
def train():
    global target_speaker_embedding

    parser = argparse.ArgumentParser()
    parser.add_argument("--init_model_path", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--output_model_path", type=str, default="output")
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--speaker_name", type=str, default="speaker_test")

    # W&B logging knobs. Defaults pull from .env so the CLI stays terse.
    parser.add_argument("--wandb_project", type=str,
                        default=os.environ.get("WANDB_PROJECT", "qwen3_tts_finetuning"))
    parser.add_argument("--wandb_entity", type=str,
                        default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--run_name", type=str, default=None,
                        help="W&B run name; defaults to sft-{speaker_name}-{unix_ts}.")
    parser.add_argument("--artifact_name", type=str, default=None,
                        help="W&B model artifact name; defaults to {speaker_name}_qwen3_tts.")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable W&B logging (checkpoints still saved locally).")
    parser.add_argument("--log_every_n_steps", type=int, default=10)
    parser.add_argument("--log_artifact_every_n_epochs", type=int, default=1,
                        help="1 = every epoch; raise to thin out artifact storage.")
    parser.add_argument(
        "--save_full_state",
        type=lambda x: x.lower() in ("1", "true", "yes", "y"),
        default=True,
        help=(
            "Save speaker_encoder weights in checkpoints so they can be "
            "resumed via --init_model_path. Set to False to write smaller "
            "inference-only checkpoints (the upstream behavior)."
        ),
    )

    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = f"sft-{args.speaker_name}-{int(time.time())}"
    if args.artifact_name is None:
        args.artifact_name = f"{args.speaker_name}_qwen3_tts"

    log_backends = [] if args.no_wandb else ["wandb"]
    accelerator = Accelerator(
        gradient_accumulation_steps=4,
        mixed_precision="bf16",
        log_with=log_backends,
    )
    if not args.no_wandb:
        accelerator.init_trackers(
            project_name=args.wandb_project,
            config=vars(args),
            init_kwargs={
                "wandb": {
                    "entity": args.wandb_entity,
                    "name": args.run_name,
                    "job_type": "training",
                    "tags": ["qwen3-tts", "sft-12hz", args.speaker_name],
                },
            },
        )

    MODEL_PATH = args.init_model_path


    if not os.path.isdir(MODEL_PATH):
          from huggingface_hub import snapshot_download
          MODEL_PATH = snapshot_download(MODEL_PATH)

    is_resume = (
        os.path.isdir(args.init_model_path)
        and os.path.exists(os.path.join(args.init_model_path, "model.safetensors"))
        and "checkpoint-epoch-" in args.init_model_path
    )
    if is_resume:
        accelerator.print(f"[resume] continuing from local checkpoint: {args.init_model_path}")
        accelerator.print(
            "[resume] note: optimizer (AdamW) state is NOT restored; "
            "expect a brief gradient-noise bump on the first ~5-20 steps."
        )

    qwen3tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    config = AutoConfig.from_pretrained(MODEL_PATH)

    train_data = open(args.train_jsonl).readlines()
    train_data = [json.loads(line) for line in train_data]
    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn)

    optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)

    model, optimizer, train_dataloader = accelerator.prepare(
        qwen3tts.model, optimizer, train_dataloader
    )

    num_epochs = args.num_epochs
    model.train()

    global_step = 0
    step_start = time.perf_counter()
    created_checkpoints = []   # absolute paths of checkpoints THIS run wrote
    for epoch in range(num_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):

                input_ids = batch['input_ids']
                codec_ids = batch['codec_ids']
                ref_mels = batch['ref_mels']
                text_embedding_mask = batch['text_embedding_mask']
                codec_embedding_mask = batch['codec_embedding_mask']
                attention_mask = batch['attention_mask']
                codec_0_labels = batch['codec_0_labels']
                codec_mask = batch['codec_mask']

                speaker_embedding = model.speaker_encoder(ref_mels.to(model.device).to(model.dtype)).detach()
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding

                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                input_text_embedding = model.talker.model.text_embedding(input_text_ids) * text_embedding_mask
                input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding

                for i in range(1, 16):
                    codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                    input_embeddings = input_embeddings + codec_i_embedding

                outputs = model.talker(
                    inputs_embeds=input_embeddings[:, :-1, :],
                    attention_mask=attention_mask[:, :-1],
                    labels=codec_0_labels[:, 1:],
                    output_hidden_states=True
                )

                hidden_states = outputs.hidden_states[0][-1]
                talker_hidden_states = hidden_states[codec_mask[:, :-1]]
                talker_codec_ids = codec_ids[codec_mask]

                sub_talker_logits, sub_talker_loss = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)

                loss = outputs.loss + 0.3 * sub_talker_loss

                accelerator.backward(loss)

                grad_norm_value = None
                if accelerator.sync_gradients:
                    g = accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    if g is not None:
                        grad_norm_value = float(g.item() if hasattr(g, "item") else g)

                optimizer.step()
                optimizer.zero_grad()

            global_step += 1
            step_end = time.perf_counter()
            step_dt = max(step_end - step_start, 1e-6)
            step_start = step_end

            # ---- TTS-relevant metrics ----
            with torch.no_grad():
                logits = outputs.logits                      # (B, T-1, vocab)
                preds = logits.argmax(dim=-1)
                labels = codec_0_labels[:, 1:]
                mask = labels != -100
                n_valid = int(mask.sum().item())
                n_correct = int(((preds == labels) & mask).sum().item())
                acc_ch0 = n_correct / max(1, n_valid)

            try:
                ppl = math.exp(min(outputs.loss.item(), 30.0))
            except OverflowError:
                ppl = float("inf")

            samples_per_sec = args.batch_size / step_dt
            tokens_per_sec = n_valid / step_dt
            gpu_gb = (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0

            # ---- Terminal: every step, simple format ----
            accelerator.print(
                f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f}"
            )

            # ---- W&B: throttled by --log_every_n_steps ----
            if not args.no_wandb and global_step % args.log_every_n_steps == 0:
                accelerator.log(
                    {
                        "train/loss":            loss.item(),
                        "train/outputs_loss":    outputs.loss.item(),
                        "train/perplexity":      ppl,
                        "train/sub_talker_loss": sub_talker_loss.item(),
                        "train/accuracy_ch0":    acc_ch0,
                        "train/grad_norm":       grad_norm_value if grad_norm_value is not None else 0.0,
                        "train/tokens_per_step": n_valid,
                        "train/samples_per_sec": samples_per_sec,
                        "train/tokens_per_sec":  tokens_per_sec,
                        "train/gpu_memory_gb":   gpu_gb,
                        "train/lr":              optimizer.param_groups[0]["lr"],
                        "train/epoch":           epoch,
                    },
                    step=global_step,
                )

        if accelerator.is_main_process:
            output_dir = os.path.abspath(
                os.path.join(args.output_model_path, f"checkpoint-epoch-{epoch}")
            )
            shutil.copytree(MODEL_PATH, output_dir, dirs_exist_ok=True)

            input_config_file = os.path.join(MODEL_PATH, "config.json")
            output_config_file = os.path.join(output_dir, "config.json")
            with open(input_config_file, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            config_dict["tts_model_type"] = "custom_voice"
            talker_config = config_dict.get("talker_config", {})
            talker_config["spk_id"] = {
                args.speaker_name: 3000
            }
            talker_config["spk_is_dialect"] = {
                args.speaker_name: False
            }
            config_dict["talker_config"] = talker_config

            with open(output_config_file, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)

            unwrapped_model = accelerator.unwrap_model(model)
            state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}

            if not args.save_full_state:
                # Inference-only checkpoint: drop speaker_encoder. Smaller files,
                # but the resulting checkpoint CANNOT be resumed for training
                # (speaker_encoder forward pass would use random init → garbage
                # target_speaker_embedding → corrupted row 3000 at next save).
                drop_prefix = "speaker_encoder"
                keys_to_drop = [k for k in state_dict.keys() if k.startswith(drop_prefix)]
                for k in keys_to_drop:
                    del state_dict[k]

            weight = state_dict['talker.model.codec_embedding.weight']
            state_dict['talker.model.codec_embedding.weight'][3000] = target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)
            save_path = os.path.join(output_dir, "model.safetensors")
            save_file(state_dict, save_path)

            # Free epoch-N state before epoch N+1's forward pass — prevents the
            # CPU memory leak that was silently OOM-killing the process.
            del state_dict, unwrapped_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Upload to W&B FIRST, while the freshly-saved checkpoint dir is
            # guaranteed to exist. Local rotation comes after.
            if not args.no_wandb and (
                epoch % args.log_artifact_every_n_epochs == 0 or epoch == num_epochs - 1
            ):
                if not os.path.isdir(output_dir):
                    accelerator.print(
                        f"[wandb] WARN: output_dir does not exist before upload: {output_dir} "
                        f"(parent contents: {os.listdir(os.path.dirname(output_dir)) if os.path.isdir(os.path.dirname(output_dir)) else 'parent missing'})"
                    )
                wb_run = accelerator.get_tracker("wandb").tracker
                art = wandb.Artifact(
                    name=args.artifact_name,
                    type="model",
                    description=(
                        f"Qwen3-TTS-12Hz SFT checkpoint, "
                        f"speaker={args.speaker_name}, epoch={epoch}."
                    ),
                    metadata={
                        "speaker_name": args.speaker_name,
                        "epoch": epoch,
                        "init_model_path": args.init_model_path,
                        "lr": args.lr,
                        "batch_size": args.batch_size,
                        "num_epochs": args.num_epochs,
                        "spk_id": 3000,
                    },
                )
                art.add_dir(output_dir)
                wb_run.log_artifact(art, aliases=[f"epoch-{epoch}"])
                accelerator.print(f"[wandb] logged artifact {args.artifact_name}:epoch-{epoch}")

            # Keep only the last K local checkpoints (W&B has the rest).
            # Only rotate among checkpoints THIS run created — stale dirs from
            # previous runs are left untouched. This avoids the failure mode
            # where, e.g., leftover `checkpoint-epoch-9` from a prior run
            # would cause the rotation to delete the freshly-saved current dir.
            created_checkpoints.append(output_dir)
            keep_n = 2
            for stale_dir in created_checkpoints[:-keep_n]:
                shutil.rmtree(stale_dir, ignore_errors=True)
            created_checkpoints = created_checkpoints[-keep_n:]

    if not args.no_wandb:
        accelerator.end_training()

if __name__ == "__main__":
    train()
