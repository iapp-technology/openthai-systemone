"""Apple MLX backend for the text decision model (mlx-lm conversion of the tower, any MLX quantization + full-precision head).

    pip install mlx-lm
    from openthai_systemone.mlx_client import MLXSystemOneClient
    c = MLXSystemOneClient("path/or/hf-id/of/an/MLX/folder")             # the folder also holds head.safetensors + tokenizer
    c.system_one(state, questions)                                       # same questions / answers as SystemOneClient
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from .headclient import HeadOnTopClient


class MLXSystemOneClient(HeadOnTopClient):
    def __init__(self, mlx_path: str, *, head_dir: Optional[str] = None, max_total_tokens: int = 8192,
                 max_state_tokens: int = 6144, model_name: Optional[str] = None):
        from pathlib import Path

        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mlx_lm import load

        path = mlx_path if Path(mlx_path).exists() else snapshot_download(mlx_path)
        self._mx = mx
        self.mlx_model, _ = load(path)
        self._init_head(head_dir or path, max_total_tokens=max_total_tokens, max_state_tokens=max_state_tokens, model_name=model_name)

    def _hidden_at(self, ids: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
        mx = self._mx
        h = self.mlx_model.language_model.model(mx.array([list(ids)]))[0]      # (T, H), after the final norm
        h = h[mx.array([int(p) for p in positions])].astype(mx.float32)
        return torch.from_numpy(np.array(h))
