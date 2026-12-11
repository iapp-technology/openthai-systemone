"""Shared pieces for running the text decision model with the Qwen3.5 tower in another runtime (llama.cpp GGUF, Apple MLX):
the runtime returns the tower's final hidden states at the answer tokens; the 256-slot head, the per-type temperatures,
the option masks and all formatting / decoding are the same code as SystemOneClient.

A head folder holds head.safetensors (slot_head.weight / slot_head.bias / log_temperature), head_config.json and the
tokenizer files (the quantized repos ship it next to the weights).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence

import torch
from transformers import AutoTokenizer

from .client import SystemOneClient
from .formatting import Encoded, Formatter, collate


class HeadOnTopClient(SystemOneClient):
    """Subclasses implement `_hidden_at(ids, positions) -> (len(positions), hidden)` float tensor."""

    def _init_head(self, head_dir, *, max_total_tokens: int, max_state_tokens: int, model_name: Optional[str]):
        from safetensors.torch import load_file

        head_dir = Path(head_dir)
        self.tok = AutoTokenizer.from_pretrained(head_dir)
        cfg = json.loads((head_dir / "head_config.json").read_text())
        head = load_file(str(head_dir / "head.safetensors"))
        self.W = head["slot_head.weight"].float()                                   # (256, H)
        self.b = head.get("slot_head.bias", torch.zeros(self.W.shape[0])).float()
        self.temps = head["log_temperature"].float().exp().reshape(-1)             # per question type
        self.model = SimpleNamespace(config=SimpleNamespace(abstain_slot=cfg["abstain_slot"], is_vision=False))
        self.vision = False
        self.device = "cpu"
        self.fmt = Formatter(self.tok, max_total_tokens=max_total_tokens, max_state_tokens=max_state_tokens)
        self.model_name = model_name or "openthai-systemone"
        pad = self.tok.pad_token_id
        self.pad_id = pad if pad is not None else (self.tok.eos_token_id or 0)

    def _hidden_at(self, ids: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def _run(self, encs: Sequence[Encoded]):
        batch = collate(encs, self.pad_id)
        B, Q = batch["answer_positions"].shape
        probs = torch.zeros(B, Q, self.W.shape[0])
        for b in range(B):
            n = int(batch["attention_mask"][b].sum())
            ids = batch["input_ids"][b, :n].tolist()
            live = [q for q in range(Q) if int(batch["qtypes"][b, q]) >= 0]  # -1 = padding question
            if not live:
                continue
            h = self._hidden_at(ids, [int(batch["answer_positions"][b, q]) for q in live]).float()
            logits = h @ self.W.T + self.b
            qt = batch["qtypes"][b, live].clamp(min=0, max=self.temps.numel() - 1)
            logits = logits / self.temps[qt].unsqueeze(-1)
            k = batch["option_counts"][b, live]
            valid = torch.arange(logits.shape[-1])[None, :] < k[:, None]
            valid[:, self.model.config.abstain_slot] = True
            valid[:, 0] |= k == 0
            probs[b, live] = logits.masked_fill(~valid, float("-inf")).softmax(-1)
        return probs, None
