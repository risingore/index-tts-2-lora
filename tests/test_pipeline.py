"""Tests on a tiny random model with the same interface as UnifiedVoice."""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extract_codec import load_manifest, pick_val_indices, to_mono
from lora_common import attach_lora, load_lora_checkpoint
from merge import merge_lora_weights
from train import IGNORE_INDEX, FinetuneDataset, add_boundary_tokens, collate_fn, training_forward

DIM = 16


class PositionEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(32, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(torch.arange(x.shape[1]))


class TinyVoice(nn.Module):
    start_text_token, stop_text_token = 0, 1
    start_mel_token, stop_mel_token = 20, 21

    def __init__(self) -> None:
        super().__init__()
        self.gpt = GPT2Model(GPT2Config(vocab_size=1, n_positions=96, n_embd=DIM, n_layer=2, n_head=2))
        nn.init.zeros_(self.gpt.wpe.weight)  # UnifiedVoice disables GPT-2 position embeddings
        del self.gpt.wte
        self.text_embedding, self.mel_embedding = nn.Embedding(22, DIM), nn.Embedding(22, DIM)
        self.text_pos_embedding, self.mel_pos_embedding = PositionEmbedding(), PositionEmbedding()
        self.speed_emb, self.final_norm = nn.Embedding(2, DIM), nn.LayerNorm(DIM)
        self.text_head, self.mel_head = nn.Linear(DIM, 22), nn.Linear(DIM, 22)


def make_item(n_text: int, n_codes: int) -> dict[str, torch.Tensor]:
    return {
        "text_tokens": torch.randint(2, 20, (n_text,)),
        "codes": torch.randint(0, 20, (n_codes,)),
        "emo_vec": torch.randn(DIM),
    }


class LossTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_first_stop_token_is_a_target_and_padding_is_not(self) -> None:
        inputs, targets, mask = add_boundary_tokens(
            torch.tensor([[5, 6, 7], [8, 0, 0]]), torch.tensor([3, 1]), start_token=20, stop_token=21,
        )
        ignored = IGNORE_INDEX
        self.assertEqual(inputs.tolist(), [[20, 5, 6, 7, 21], [20, 8, 21, 21, 21]])
        self.assertEqual(targets.tolist(), [[5, 6, 7, 21, ignored], [8, 21, ignored, ignored, ignored]])
        self.assertEqual(mask.tolist(), [[True] * 5, [True] * 3 + [False] * 2])

    def test_loss_does_not_depend_on_batching(self) -> None:
        model, cond = TinyVoice().eval(), torch.randn(4, DIM)
        items = [make_item(3, 9), make_item(8, 4), make_item(5, 6)]
        with torch.no_grad():
            singles = [training_forward(model, cond, collate_fn([i])) for i in items]
            batched = training_forward(model, cond, collate_fn(items))
        for part, expected in zip(batched, zip(*singles)):
            self.assertAlmostEqual(float(part), float(sum(expected)), places=3)


    def test_every_adapter_receives_a_gradient(self) -> None:
        model = TinyVoice()
        model.gpt.gradient_checkpointing_enable({"use_reentrant": True})  # IndexTTS-2 default
        attach_lora(model, r=2, alpha=4, dropout=0.0)
        model.train()
        text_sum, mel_sum, _, _ = training_forward(model, torch.randn(4, DIM), collate_fn([make_item(3, 9)]))
        (text_sum + mel_sum).backward()
        trainable = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(len(trainable), 2 * 4 * 2)
        self.assertTrue(all("lora_" in n and g is not None for n, g in trainable.items()))


class MergeTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.base = TinyVoice().eval()
        self.adapted = copy.deepcopy(self.base)
        attach_lora(self.adapted, r=2, alpha=6, dropout=0.0)
        for name, param in self.adapted.named_parameters():
            if "lora_B" in name:
                nn.init.normal_(param)
        self.lora_state = {k: v for k, v in self.adapted.gpt.state_dict().items() if "lora_" in k}

    def test_merged_model_matches_adapted_model(self) -> None:
        merged = copy.deepcopy(self.base)
        names = merge_lora_weights(merged, self.lora_state, 2, 6)
        base_state = self.base.state_dict()
        changed = {k for k, v in merged.state_dict().items() if not torch.equal(v, base_state[k])}
        self.assertEqual(changed, names)
        self.assertEqual(len(names), 2 * 4)

        x = torch.randn(1, 7, DIM)
        with torch.no_grad():
            expected = self.adapted.gpt(inputs_embeds=x).last_hidden_state
            actual = merged.gpt(inputs_embeds=x).last_hidden_state
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    def test_incomplete_checkpoint_is_rejected(self) -> None:
        self.lora_state.pop(next(iter(self.lora_state)))
        with self.assertRaises(SystemExit):
            merge_lora_weights(copy.deepcopy(self.base), self.lora_state, 2, 6)


class DataTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_legacy_checkpoint_with_numpy_scalar_loads(self) -> None:
        path = self.dir / "lora.pt"
        torch.save({"val_loss": np.mean([1.0, 2.0]), "x": torch.ones(2)}, path)
        self.assertEqual(load_lora_checkpoint(path)["val_loss"], 1.5)

    def test_manifest_with_byte_order_mark(self) -> None:
        path = self.dir / "manifest.tsv"
        path.write_text("a.wav\thello\nb.wav\tworld\n", encoding="utf-8-sig")
        self.assertEqual(load_manifest(path), {"a": "hello", "b": "world"})

    def test_features_are_found_after_moving_the_directory(self) -> None:
        np.savez(self.dir / "a.npz", codes=[1], emo_vec=[0.5], text_tokens=[2])
        (self.dir / "metadata_train.jsonl").write_text('{"npz": "old/place/a.npz"}\n', encoding="utf-8")
        self.assertEqual(FinetuneDataset(self.dir / "metadata_train.jsonl")[0]["codes"].tolist(), [1])

    def test_split_never_leaves_a_side_empty(self) -> None:
        for n_clips, ratio, expected in [(2, 0.1, 1), (2, 1.0, 1), (50, 0.1, 5)]:
            self.assertEqual(len(pick_val_indices(n_clips, ratio)), expected)

    def test_stereo_is_downmixed(self) -> None:
        self.assertEqual(to_mono(torch.tensor([[1.0, 3.0], [3.0, 5.0]])).tolist(), [2.0, 4.0])


if __name__ == "__main__":
    unittest.main()
