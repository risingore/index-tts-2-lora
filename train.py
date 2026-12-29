"""IndexTTS-2 LoRA: Fine-tuning script for voice cloning.

Applies LoRA to GPT-2 attention + MLP layers in UnifiedVoice.
Uses precomputed features from extract_codec.py.

Loss: text_weight * CE(text) + (1 - text_weight) * CE(mel)
Both terms include the first stop token of each sequence and ignore padding.
Optimizer: LoRA+ (B-matrix gets higher LR)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lora_common import (
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_DROPOUT,
    DEFAULT_LORA_R,
    attach_lora,
    default_device,
    load_gpt,
    resolve_paths,
)

IGNORE_INDEX = -100
LOG_EVERY_STEPS = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LoRA fine-tuning for IndexTTS-2 GPT model",
    )
    # Paths
    p.add_argument("--indextts-dir", type=str, required=True,
                    help="Path to IndexTTS-2 installation")
    p.add_argument("--checkpoint-dir", type=str, default=None,
                    help="Path to model checkpoints (default: {indextts-dir}/checkpoints)")
    p.add_argument("--data-dir", type=str, required=True,
                    help="Directory with extracted features (output of extract_codec.py)")
    p.add_argument("--output-dir", type=str, default=None,
                    help="Output directory for LoRA checkpoints (default: {indextts-dir}/results/lora)")
    p.add_argument("--device", type=str, default=None,
                    help="Device (default: cuda if available)")

    # LoRA config
    p.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R,
                    help="LoRA rank (default: %(default)s)")
    p.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA,
                    help="LoRA alpha (default: %(default)s)")
    p.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_DROPOUT,
                    help="LoRA dropout (default: %(default)s)")

    # Training config
    p.add_argument("--lr", type=float, default=5e-5, help="Base learning rate (default: 5e-5)")
    p.add_argument("--lora-plus-ratio", type=float, default=8.0,
                    help="LoRA+ B-matrix LR multiplier (default: 8.0)")
    p.add_argument("--epochs", type=int, default=15, help="Number of epochs (default: 15)")
    p.add_argument("--batch-size", type=int, default=4, help="Batch size (default: 4)")
    p.add_argument("--warmup-ratio", type=float, default=0.1,
                    help="Warmup ratio of total steps (default: 0.1)")
    p.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    p.add_argument("--text-weight", type=float, default=0.1,
                    help="Text loss weight in dual CE loss (default: 0.1)")
    p.add_argument("--max-grad-norm", type=float, default=1.0,
                    help="Max gradient norm for clipping (default: 1.0)")
    p.add_argument("--num-workers", type=int, default=0,
                    help="DataLoader workers (default: 0; the feature files are small)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return p.parse_args()


class FinetuneDataset(Dataset):
    """Load precomputed features from .npz files."""

    def __init__(self, metadata_path: Path) -> None:
        # Feature files sit next to the metadata, so the directory can be moved freely.
        with open(metadata_path, encoding="utf-8") as f:
            self.paths = [metadata_path.parent / Path(json.loads(line)["npz"]).name for line in f]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        with np.load(self.paths[idx]) as data:
            return {
                "codes": torch.from_numpy(data["codes"].astype(np.int64)),
                "emo_vec": torch.from_numpy(data["emo_vec"]).float(),
                "text_tokens": torch.from_numpy(data["text_tokens"].astype(np.int64)),
            }


def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad variable-length sequences."""
    codes_list = [b["codes"] for b in batch]
    text_list = [b["text_tokens"] for b in batch]

    codes_padded = nn.utils.rnn.pad_sequence(codes_list, batch_first=True, padding_value=0)
    text_padded = nn.utils.rnn.pad_sequence(text_list, batch_first=True, padding_value=0)

    return {
        "codes": codes_padded,
        "codes_lengths": torch.tensor([len(c) for c in codes_list], dtype=torch.long),
        "text_tokens": text_padded,
        "text_lengths": torch.tensor([len(t) for t in text_list], dtype=torch.long),
        "emo_vec": torch.stack([b["emo_vec"] for b in batch]),
    }


def add_boundary_tokens(
    tokens: torch.Tensor, lengths: torch.Tensor, start_token: int, stop_token: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (inputs, targets, valid mask) for [start, tokens..., stop] sequences.

    Inputs are [start, tokens, stop]; targets are shifted by one. The first stop token is
    a real target, because the model must keep learning where to stop. Everything after it
    is padding: IGNORE_INDEX in the targets and False in the mask.
    """
    positions = torch.arange(tokens.shape[1] + 2, device=tokens.device).unsqueeze(0)
    lengths = lengths.unsqueeze(1)
    inputs = F.pad(tokens, (1, 1), value=stop_token)
    inputs = inputs.masked_fill(positions > lengths, stop_token)
    inputs[:, 0] = start_token
    targets = F.pad(inputs[:, 1:], (0, 1), value=stop_token)
    targets = targets.masked_fill(positions > lengths, IGNORE_INDEX)
    return inputs, targets, positions <= lengths + 1


def training_forward(
    model: Any,
    speaker_cond: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Return (text CE sum, mel CE sum, text target count, mel target count)."""
    text_inputs, text_targets, text_mask = add_boundary_tokens(
        batch["text_tokens"], batch["text_lengths"], model.start_text_token, model.stop_text_token,
    )
    mel_inputs, mel_targets, mel_mask = add_boundary_tokens(
        batch["codes"], batch["codes_lengths"], model.start_mel_token, model.stop_mel_token,
    )

    batch_size = text_inputs.shape[0]
    speed = torch.zeros(batch_size, 1, dtype=torch.long, device=text_inputs.device)
    conds = torch.cat(
        (speaker_cond.unsqueeze(0) + batch["emo_vec"].unsqueeze(1),
         model.speed_emb(speed + 1), model.speed_emb(speed)),
        dim=1,
    )
    text_emb = model.text_embedding(text_inputs) + model.text_pos_embedding(text_inputs)
    mel_emb = model.mel_embedding(mel_inputs) + model.mel_pos_embedding(mel_inputs)

    # Text padding sits between the text and the mel codes, so it has to be masked out.
    # Inference never has such padding, and it would otherwise leak into the mel positions.
    cond_mask = torch.ones(conds.shape[:2], dtype=torch.bool, device=conds.device)
    hidden = model.gpt(
        inputs_embeds=torch.cat((conds, text_emb, mel_emb), dim=1),
        attention_mask=torch.cat((cond_mask, text_mask, mel_mask), dim=1).long(),
        return_dict=True,
    ).last_hidden_state
    hidden = model.final_norm(hidden[:, conds.shape[1]:])
    text_hidden, mel_hidden = hidden.split((text_inputs.shape[1], mel_inputs.shape[1]), dim=1)

    text_sum = F.cross_entropy(
        model.text_head(text_hidden).transpose(1, 2), text_targets,
        ignore_index=IGNORE_INDEX, reduction="sum",
    )
    mel_sum = F.cross_entropy(
        model.mel_head(mel_hidden).transpose(1, 2), mel_targets,
        ignore_index=IGNORE_INDEX, reduction="sum",
    )
    n_text = int((text_targets != IGNORE_INDEX).sum())
    n_mel = int((mel_targets != IGNORE_INDEX).sum())
    return text_sum, mel_sum, n_text, n_mel


@torch.no_grad()
def evaluate(
    model: nn.Module, speaker_cond: torch.Tensor, loader: DataLoader, device: str,
) -> tuple[float, float]:
    """Return per-token (text loss, mel loss) over the loader, independent of batch size."""
    model.eval()
    totals = np.zeros(4)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        text_sum, mel_sum, n_text, n_mel = training_forward(model, speaker_cond, batch)
        totals += (text_sum.item(), mel_sum.item(), n_text, n_mel)
    return float(totals[0] / totals[2]), float(totals[1] / totals[3])


def create_loraplus_optimizer(
    model: nn.Module,
    lr: float,
    loraplus_lr_ratio: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """LoRA+ optimizer: B-matrix gets higher LR."""
    lora_a = [p for n, p in model.named_parameters() if p.requires_grad and "lora_A" in n]
    lora_b = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
    param_groups = [
        {"params": lora_a, "lr": lr, "weight_decay": weight_decay},
        {"params": lora_b, "lr": lr * loraplus_lr_ratio, "weight_decay": weight_decay},
    ]
    return torch.optim.AdamW(param_groups)


def main() -> None:
    args = parse_args()

    indextts_dir, ckpt_dir = resolve_paths(args.indextts_dir, args.checkpoint_dir)

    from omegaconf import OmegaConf

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else indextts_dir / "results" / "lora"
    device = args.device or default_device()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(">> Loading config & model...")
    cfg = OmegaConf.load(str(ckpt_dir / "config.yaml"))
    gpt = load_gpt(cfg, ckpt_dir, device)
    attach_lora(gpt, args.lora_r, args.lora_alpha, args.lora_dropout)
    gpt.gpt.print_trainable_parameters()

    # Fixed speaker condition. Inference derives its condition from the reference audio,
    # so a condition learned here could not be carried over to the merged model.
    speaker_cond = torch.from_numpy(np.load(str(data_dir / "medoid_condition.npy"))).float().to(device)

    # Data
    train_ds = FinetuneDataset(data_dir / "metadata_train.jsonl")
    val_ds = FinetuneDataset(data_dir / "metadata_val.jsonl")
    print(f">> Train: {len(train_ds)}, Val: {len(val_ds)}")
    if not len(train_ds) or not len(val_ds):
        sys.exit(">> ERROR: Both the training and validation splits need at least one clip")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )

    # Optimizer & scheduler
    optimizer = create_loraplus_optimizer(
        gpt, args.lr, args.lora_plus_ratio, args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / (warmup_steps + 1)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop
    best_val_loss = float("inf")
    trainable_params = [p for p in gpt.parameters() if p.requires_grad]
    log_file = open(output_dir / "train.log", "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    try:
        log(f">> Config: r={args.lora_r}, alpha={args.lora_alpha}, lr={args.lr}, "
            f"epochs={args.epochs}, batch={args.batch_size}")
        log(f">> Total steps: {total_steps}, Warmup: {warmup_steps}")

        for epoch in range(1, args.epochs + 1):
            gpt.train()
            epoch_losses: list[float] = []
            epoch_mel_losses: list[float] = []
            t_start = time.time()

            for step, batch in enumerate(train_loader, 1):
                batch = {k: v.to(device) for k, v in batch.items()}
                text_sum, mel_sum, n_text, n_mel = training_forward(gpt, speaker_cond, batch)
                text_loss, mel_loss = text_sum / n_text, mel_sum / n_mel
                loss = args.text_weight * text_loss + (1.0 - args.text_weight) * mel_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()

                epoch_losses.append(loss.item())
                epoch_mel_losses.append(mel_loss.item())

                if step % LOG_EVERY_STEPS == 0 or step == len(train_loader):
                    lr_current = scheduler.get_last_lr()[0]
                    log(
                        f"  Epoch {epoch}/{args.epochs} Step {step}/{len(train_loader)} | "
                        f"loss={epoch_losses[-1]:.4f} mel={epoch_mel_losses[-1]:.4f} "
                        f"text={text_loss.item():.4f} lr={lr_current:.2e}"
                    )

            train_loss = np.mean(epoch_losses)
            train_mel = np.mean(epoch_mel_losses)
            elapsed = time.time() - t_start

            val_text, val_mel = evaluate(gpt, speaker_cond, val_loader, device)
            val_loss = args.text_weight * val_text + (1.0 - args.text_weight) * val_mel

            log(
                f">> Epoch {epoch}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_mel={train_mel:.4f} | "
                f"val_loss={val_loss:.4f} val_mel={val_mel:.4f} | "
                f"time={elapsed:.1f}s"
            )

            ckpt = {
                "epoch": epoch,
                "lora_state_dict": {
                    k: v.cpu() for k, v in gpt.gpt.state_dict().items()
                    if "lora_" in k
                },
                "lora_config": {
                    "r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
                },
                "val_loss": val_loss,
                "val_mel_loss": val_mel,
            }
            torch.save(ckpt, output_dir / f"lora_epoch_{epoch:02d}.pt")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(ckpt, output_dir / "lora_best.pt")
                log(f"  ** New best model (val_loss={val_loss:.4f})")

        log(f"\n>> Training complete. Best val_loss: {best_val_loss:.4f}")
        log(f">> Checkpoints saved to: {output_dir}")
    finally:
        log_file.close()


if __name__ == "__main__":
    main()
