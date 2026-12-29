"""IndexTTS-2 LoRA: Merge LoRA weights into base model and generate test audio.

Usage:
  python merge.py --indextts-dir /path/to/index-tts --lora-dir /path/to/lora
  python merge.py --indextts-dir /path/to/index-tts --lora-dir /path/to/lora --epoch 5
  python merge.py --indextts-dir /path/to/index-tts --checkpoint /path/to/lora_best.pt
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from lora_common import (
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_R,
    attach_lora,
    default_device,
    load_gpt,
    load_lora_checkpoint,
    resolve_paths,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge LoRA weights into IndexTTS-2 base model",
    )
    # Paths
    p.add_argument("--indextts-dir", type=str, required=True,
                    help="Path to IndexTTS-2 installation")
    p.add_argument("--checkpoint-dir", type=str, default=None,
                    help="Path to model checkpoints (default: {indextts-dir}/checkpoints)")
    p.add_argument("--lora-dir", type=str, default=None,
                    help="Directory containing LoRA checkpoints (output of train.py)")
    p.add_argument("--output", type=str, default=None,
                    help="Output path for merged model (default: {checkpoint-dir}/model_merged_lora.pth)")
    p.add_argument("--device", type=str, default=None,
                    help="Device for test audio (default: cuda if available). Merging runs on the CPU.")

    # Checkpoint selection
    p.add_argument("--epoch", type=int, default=None,
                    help="Use checkpoint from specific epoch")
    p.add_argument("--checkpoint", type=str, default=None,
                    help="Path to specific checkpoint file")

    # LoRA config
    p.add_argument("--lora-r", type=int, default=None,
                    help="LoRA rank (default: value stored in the checkpoint)")
    p.add_argument("--lora-alpha", type=int, default=None,
                    help="LoRA alpha (default: value stored in the checkpoint)")

    # Test audio generation
    p.add_argument("--no-generate", action="store_true",
                    help="Skip test audio generation")
    p.add_argument("--ref-audio", type=str, default=None,
                    help="Reference audio for test generation")
    p.add_argument("--test-output", type=str, default=None,
                    help="Output path for test audio (default: {output-dir}/test_output.wav)")
    p.add_argument("--test-text", type=str, default=None,
                    help="Text for test audio generation")
    return p.parse_args()


def merge_lora_weights(
    gpt: nn.Module, lora_state_dict: dict[str, torch.Tensor], lora_r: int, lora_alpha: int,
) -> set[str]:
    """Merge LoRA weights into gpt in place and return the names of the adapted weights."""
    base_names = set(gpt.state_dict())
    attach_lora(gpt, lora_r, lora_alpha, dropout=0.0)

    result = gpt.gpt.load_state_dict(lora_state_dict, strict=False)
    missing = [k for k in result.missing_keys if "lora_" in k]
    if missing or result.unexpected_keys:
        sys.exit(f">> ERROR: Checkpoint does not match the model "
                 f"(missing: {missing[:3]}, unexpected: {result.unexpected_keys[:3]})")

    gpt.gpt = gpt.gpt.merge_and_unload()
    del gpt.gpt.wte  # placeholder added by attach_lora
    if set(gpt.state_dict()) != base_names:
        sys.exit(">> ERROR: Merged model does not have the same parameters as the base model")

    prefix, suffix = "base_model.model.", ".lora_A.default.weight"
    return {
        "gpt." + k[len(prefix):-len(suffix)] + ".weight"
        for k in lora_state_dict if k.endswith(suffix)
    }


def generate_test_audio(
    ckpt_dir: Path,
    merged_model_path: Path,
    ref_audio: str,
    test_text: str,
    output_path: str,
    device: str,
) -> None:
    """Generate test audio using the merged model via IndexTTS2 inference."""
    from omegaconf import OmegaConf
    from indextts.infer_v2 import IndexTTS2

    cfg = OmegaConf.load(str(ckpt_dir / "config.yaml"))
    # An absolute path also works when the merged model is outside the checkpoint directory.
    cfg.gpt_checkpoint = str(merged_model_path.resolve())

    print(">> Loading IndexTTS2 with merged model for inference...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_cfg = Path(tmp_dir) / "config.yaml"
        OmegaConf.save(cfg, str(tmp_cfg))
        tts = IndexTTS2(
            cfg_path=str(tmp_cfg), model_dir=str(ckpt_dir), use_fp16=False, device=device,
        )

    print(f">> Reference audio: {ref_audio}")
    print(f">> Test text: {test_text}")
    tts.infer(spk_audio_prompt=ref_audio, text=test_text, output_path=output_path)
    print(f">> Test audio saved: {output_path}")


def main() -> None:
    args = parse_args()

    _, ckpt_dir = resolve_paths(args.indextts_dir, args.checkpoint_dir)

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(ckpt_dir / "config.yaml"))
    base_path = ckpt_dir / cfg.gpt_checkpoint
    output_path = Path(args.output) if args.output else ckpt_dir / "model_merged_lora.pth"
    if output_path.resolve() == base_path.resolve():
        sys.exit(">> ERROR: --output would overwrite the base model")

    # Determine which checkpoint to use
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    elif args.lora_dir and args.epoch is not None:
        ckpt_path = Path(args.lora_dir) / f"lora_epoch_{args.epoch:02d}.pt"
    elif args.lora_dir:
        ckpt_path = Path(args.lora_dir) / "lora_best.pt"
    else:
        sys.exit(">> ERROR: Specify --lora-dir or --checkpoint")

    if not ckpt_path.exists():
        sys.exit(f">> ERROR: Checkpoint not found: {ckpt_path}")

    print(f">> Loading checkpoint: {ckpt_path}")
    ckpt = load_lora_checkpoint(ckpt_path)
    print(f"  Epoch: {ckpt.get('epoch', '?')}, Val loss: {ckpt.get('val_loss', '?')}")

    # Checkpoints from earlier versions do not store the LoRA config.
    saved = ckpt.get("lora_config", {"r": DEFAULT_LORA_R, "alpha": DEFAULT_LORA_ALPHA})
    lora_r = args.lora_r if args.lora_r is not None else saved["r"]
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else saved["alpha"]
    print(f"  LoRA: r={lora_r}, alpha={lora_alpha}")

    print(">> Loading base GPT model...")
    gpt = load_gpt(cfg, ckpt_dir, "cpu")
    adapted = merge_lora_weights(gpt, ckpt["lora_state_dict"], lora_r, lora_alpha)

    # Exactly the adapted weights must differ from the base model
    base_state = torch.load(str(base_path), map_location="cpu", weights_only=True, mmap=True)
    base_state = base_state.get("model", base_state)
    merged_state = gpt.state_dict()
    changed = {k for k, v in merged_state.items() if not torch.equal(v, base_state[k])}
    if changed != adapted:
        sys.exit(f">> ERROR: Expected {len(adapted)} changed weights, found {len(changed)}")
    print(f">> Merge verified: {len(changed)} weights changed")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged_state, str(output_path))
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f">> Saved merged model: {output_path} ({size_mb:.1f} MB)")
    del gpt, base_state, merged_state

    # Generate test audio
    if not args.no_generate:
        if not args.ref_audio:
            print(">> Skipping test audio: --ref-audio not specified")
        else:
            test_text = args.test_text or "Hello, this is a test of the fine-tuned voice model."
            test_output = args.test_output or str(output_path.parent / "test_output.wav")
            generate_test_audio(
                ckpt_dir, output_path, args.ref_audio, test_text, test_output,
                args.device or default_device(),
            )

    print(">> Done.")


if __name__ == "__main__":
    main()
