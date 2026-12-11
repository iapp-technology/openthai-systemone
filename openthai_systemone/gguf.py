"""GGUF / llama.cpp backend for the text decision model (any GGUF quantization of the tower + full-precision head).

    pip install llama-cpp-python          # CMAKE_ARGS="-DGGML_CUDA=on" or "-DGGML_METAL=on" for GPU
    from openthai_systemone.gguf import GGUFSystemOneClient
    c = GGUFSystemOneClient("OpenThai-SystemOne-v0.3-Q4_K_M.gguf")      # head files default to the .gguf's folder
    c.system_one(state, questions)                                       # same questions / answers as SystemOneClient
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from .headclient import HeadOnTopClient


class GGUFSystemOneClient(HeadOnTopClient):
    def __init__(self, gguf_path: str, *, head_dir: Optional[str] = None, n_ctx: int = 8192, n_ubatch: int = 512, n_gpu_layers: int = -1,
                 n_threads: Optional[int] = None, max_total_tokens: int = 8192, max_state_tokens: int = 6144,
                 model_name: Optional[str] = None, verbose: bool = False):
        # llama.cpp re-captures a CUDA graph whenever the sequence length changes; with F16 weights that path crashed after a few
        # hundred varied-length decisions (llama-cpp-python 0.3.35). One decode per decision gains nothing from graphs anyway.
        os.environ.setdefault("GGML_CUDA_DISABLE_GRAPHS", "1")
        import llama_cpp

        self._lc = llama_cpp
        self._init_head(head_dir or Path(gguf_path).parent, max_total_tokens=min(max_total_tokens, n_ctx),
                        max_state_tokens=max_state_tokens, model_name=model_name)
        self.llm = llama_cpp.Llama(model_path=str(gguf_path), embedding=True, pooling_type=llama_cpp.LLAMA_POOLING_TYPE_NONE,
                                   n_ctx=n_ctx, n_batch=n_ctx, n_ubatch=n_ubatch, n_gpu_layers=n_gpu_layers, n_threads=n_threads,
                                   verbose=verbose)
        self.n_embd = self.llm.n_embd()
        if self.n_embd != self.W.shape[1]:
            raise ValueError(f"GGUF hidden size {self.n_embd} != head {self.W.shape[1]}")

    def _hidden_at(self, ids: Sequence[int], positions: Sequence[int]) -> torch.Tensor:
        lc, ctx = self._lc, self.llm.ctx
        if hasattr(lc, "llama_get_memory"):
            lc.llama_memory_clear(lc.llama_get_memory(ctx), True)
        else:
            lc.llama_kv_self_clear(ctx)
        n = len(ids)
        batch = lc.llama_batch_init(n, 0, 1)
        try:
            want = set(int(p) for p in positions)
            for i, t in enumerate(ids):
                batch.token[i] = int(t)
                batch.pos[i] = i
                batch.n_seq_id[i] = 1
                batch.seq_id[i][0] = 0
                batch.logits[i] = 1 if i in want else 0
            batch.n_tokens = n
            if lc.llama_decode(ctx, batch) != 0:
                raise RuntimeError("llama_decode failed")
            out = np.empty((len(positions), self.n_embd), dtype=np.float32)
            for r, p in enumerate(positions):
                ptr = lc.llama_get_embeddings_ith(ctx, int(p))
                out[r] = np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float)), shape=(self.n_embd,))
        finally:
            lc.llama_batch_free(batch)
        return torch.from_numpy(out)
