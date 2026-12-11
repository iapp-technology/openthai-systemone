"""Faster pure-PyTorch Gated-DeltaNet kernel for Apple GPUs (MPS) and CPU.

transformers' `torch_chunk_gated_delta_rule` spends almost all of its time in
`torch.linalg.solve_triangular`, which takes ~39 ms per call on MPS (2 per layer, 18 layers: ~1.4 s of the 1.7 s a
2,000-token prompt takes in the text tower). This version inverts the unit lower-triangular chunk systems once by block
forward substitution in batched matmuls (`unit_lower_inverse`), and in the sequential scan fuses the two matmuls that read the old state and the two that
consume the new values (chunk dimension first, contiguous). `install()` swaps it in for the
reference kernel; `use_reference_kernels()` in modeling.py calls it on non-CUDA devices.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def unit_lower_inverse(a: torch.Tensor) -> torch.Tensor:
    """Inverse of M = I + strictly_lower(a) (the diagonal of `a` is ignored, as with unitriangular=True), by block forward
    substitution: the inverses of the 1x1, 2x2, 4x4, ... diagonal blocks are combined pairwise,
    [[A, 0], [B, D]]^-1 = [[A^-1, 0], [-D^-1 B A^-1, D^-1]], all blocks of a level in one batched matmul. As stable as a
    triangular solve (a Neumann series in powers of L overflows on real keys); C must be a power of two."""
    c = a.shape[-1]
    lead = a.shape[:-2]
    m = a.tril(-1)
    inv = torch.ones(*lead, c, 1, 1, dtype=a.dtype, device=a.device)  # inverses of the unit 1x1 diagonal blocks
    bs = 1
    while bs < c:
        nb = c // bs
        blocks = m.reshape(*lead, nb, bs, nb, bs).transpose(-3, -2)       # [..., nb, nb, bs, bs]
        idx = torch.arange(0, nb, 2, device=a.device)
        lower_left = blocks[..., idx + 1, idx, :, :]                         # B of each pair: [..., nb/2, bs, bs]
        a_inv, d_inv = inv[..., 0::2, :, :], inv[..., 1::2, :, :]
        x = -(d_inv @ lower_left @ a_inv)
        zeros = torch.zeros_like(x)
        inv = torch.cat([torch.cat([a_inv, zeros], -1), torch.cat([x, d_inv], -1)], -2)  # [..., nb/2, 2bs, 2bs]
        bs *= 2
    return inv.reshape(*lead, c, c)


def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size: int = 64, initial_state=None, output_final_state=False,
                           use_qk_l2norm_in_kernel=False, **kwargs):
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    query, key, value, beta, decay = [x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                                      for x in (query, key, value, beta, g)]
    if use_qk_l2norm_in_kernel:
        query, key = _l2norm(query), _l2norm(key)
    query = query * query.shape[-1] ** -0.5
    pad = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))
    n_chunks = (sequence_length + pad) // chunk_size
    v_beta, k_beta = value * beta.unsqueeze(-1), key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum = decay.cumsum(dim=3)
    pair = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ key.transpose(-1, -2)) * pair
    intra = (query @ key.transpose(-1, -2)) * pair
    inv = unit_lower_inverse(ut)  # = solve_triangular(ut, ·, unitriangular=True), as matmuls (MPS solve_triangular: ~39 ms/call)
    new_values = inv @ v_beta
    k_cumdecay = inv @ (k_beta * cum.exp().unsqueeze(-1))
    state = (torch.zeros(batch_size, num_v_heads, k_head_dim, v_head_dim, dtype=new_values.dtype, device=new_values.device)
             if initial_state is None else initial_state.to(new_values))
    query = query * cum.exp().unsqueeze(-1)
    key = key * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]                     # [B, H, N, 1, 1]
    # chunk dimension first, contiguous; fused operands: [k_cumdecay; query] @ S and [intra; key^T] @ v_new
    read = torch.cat([k_cumdecay, query], dim=-2).permute(2, 0, 1, 3, 4).contiguous()            # [N, B, H, 2C, K]
    write = torch.cat([intra, key.transpose(-1, -2)], dim=-2).permute(2, 0, 1, 3, 4).contiguous()  # [N, B, H, C+K, C]
    nv = new_values.permute(2, 0, 1, 3, 4).contiguous()                                          # [N, B, H, C, V]
    cd = chunk_decay.permute(2, 0, 1, 3, 4).contiguous()                                         # [N, B, H, 1, 1]
    c = chunk_size
    out = []
    for i in range(n_chunks):
        r = read[i] @ state                      # [B, H, 2C, V]: old-state reads for the delta and for the output
        v_new = nv[i] - r[..., :c, :]
        w = write[i] @ v_new                     # [B, H, C+K, V]: intra-chunk output and the state update
        out.append(r[..., c:, :] + w[..., :c, :])
        state = state * cd[i] + w[..., c:, :]
    core = torch.stack(out, dim=2).reshape(batch_size, num_v_heads, -1, v_head_dim)[:, :, :sequence_length]
    core = core.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core, (state if output_final_state else None)


def install():
    """Use this kernel for Qwen3.5 Gated-DeltaNet prefill (non-CUDA devices)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    m.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
