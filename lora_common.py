"""IndexTTS-2 LoRA: Helpers shared by the extraction, training and merge scripts."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

LORA_TARGET_MODULES = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_DROPOUT = 0.1


def resolve_paths(indextts_dir: str, checkpoint_dir: str | None) -> tuple[Path, Path]:
    """Make the indextts package importable and return (indextts_dir, checkpoint_dir)."""
    root = Path(indextts_dir).resolve()
    if not (root / "indextts").is_dir():
        sys.exit(f">> ERROR: No indextts/ package in {root}")
    sys.path.insert(0, str(root))
    ckpt_dir = Path(checkpoint_dir).resolve() if checkpoint_dir else root / "checkpoints"
    if not (ckpt_dir / "config.yaml").is_file():
        sys.exit(f">> ERROR: config.yaml not found in {ckpt_dir}")
    return root, ckpt_dir


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_gpt(cfg: Any, ckpt_dir: Path, device: str) -> nn.Module:
    """Build UnifiedVoice and load the base checkpoint named in the config."""
    from indextts.gpt.model_v2 import UnifiedVoice
    from indextts.utils.checkpoint import load_checkpoint

    gpt = UnifiedVoice(**cfg.gpt)
    load_checkpoint(gpt, str(ckpt_dir / cfg.gpt_checkpoint))
    return gpt.to(device)


def attach_lora(gpt: nn.Module, r: int, alpha: int, dropout: float) -> None:
    """Freeze the model and wrap its GPT-2 transformer with trainable LoRA adapters."""
    from peft import LoraConfig, get_peft_model

    for param in gpt.parameters():
        param.requires_grad = False

    # UnifiedVoice deletes the unused token embedding, but PEFT expects one.
    gpt.gpt.wte = nn.Embedding(1, 1)
    # Checkpointing keeps training within 8 GB. The reentrant variant drops all gradients
    # here, because the frozen embeddings feeding the transformer do not require any.
    gpt.gpt.gradient_checkpointing_enable({"use_reentrant": False})

    gpt.gpt = get_peft_model(gpt.gpt, LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        fan_in_fan_out=True,  # GPT-2 uses Conv1D, which stores transposed weights
        target_modules=LORA_TARGET_MODULES,
    ))


def load_lora_checkpoint(path: Path) -> dict[str, Any]:
    """Load a train.py checkpoint without allowing arbitrary code execution."""
    # Checkpoints from earlier versions store val_loss as a NumPy scalar.
    legacy_types = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(legacy_types):
        return torch.load(str(path), map_location="cpu", weights_only=True)
