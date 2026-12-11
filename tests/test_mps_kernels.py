"""The Apple-GPU Gated-DeltaNet kernel (openthai_systemone.mps_kernels) must equal transformers' reference (run on CPU)."""
import pytest
import torch

m = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from openthai_systemone import mps_kernels  # noqa: E402

REF = getattr(m.torch_chunk_gated_delta_rule, "__wrapped__", m.torch_chunk_gated_delta_rule)


def test_unit_lower_inverse_matches_triangular_solve():
    torch.manual_seed(0)
    a = torch.randn(2, 3, 64, 64) * 0.5
    ref = torch.linalg.solve_triangular(torch.eye(64) + a.tril(-1), torch.eye(64).expand(2, 3, 64, 64), upper=False, unitriangular=True)
    assert torch.allclose(mps_kernels.unit_lower_inverse(a), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", [(2, 5, 2, 8, 8), (1, 64, 4, 16, 32), (3, 130, 2, 32, 16), (1, 1, 1, 4, 4)])
@pytest.mark.parametrize("l2", [True, False])
def test_chunk_gated_delta_rule_matches_reference(shape, l2):
    torch.manual_seed(1)
    b, t, h, k, v = shape
    q, key, val = torch.randn(b, t, h, k), torch.randn(b, t, h, k), torch.randn(b, t, h, v)
    g, beta = -torch.rand(b, t, h), torch.rand(b, t, h)
    s0 = torch.randn(b, h, k, v) * 0.1
    o1, f1 = REF(q, key, val, g, beta, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=l2)
    o2, f2 = mps_kernels.chunk_gated_delta_rule(q, key, val, g, beta, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=l2)
    for x, y in ((o1, o2), (f1, f2)):  # error relative to the tensor's scale (unnormalised keys give ill-conditioned chunks)
        assert (x - y).abs().max() <= 1e-4 * x.abs().max()
