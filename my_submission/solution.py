"""CUDA C++ kernels for the five Gated DeltaNet slots (see gdn_kernels.cu)."""
import torch

import gdn_lib as G
from gdn_backbone import Backbone  # noqa: F401  (part 2)

H, D, K = 16, 128, 4
NCOEF = 36                      # floats per (batch, head, 4-token chunk) of gdn_prefill scratch

def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, C = x.shape
    y = torch.empty_like(x)
    state = torch.empty(B, C, K, dtype=x.dtype, device=x.device)
    G.conv1d_prefill(x.data_ptr(), weight.data_ptr(), y.data_ptr(), state.data_ptr(), B, T, 1536, 0)
    return y, state


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (updated in place), weight [C,K] bf16 -> y [B,C] bf16."""
    y = torch.empty_like(x)
    G.conv1d_decode(x.data_ptr(), conv_state.data_ptr(), weight.data_ptr(), y.data_ptr(), x.shape[0], 1536, 0)
    return y


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    B, T, _ = qkv.shape
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device=qkv.device)
    state = torch.empty(B, H, D, D, dtype=torch.float32, device=qkv.device)
    coef = torch.empty(B * H * ((T + 3) // 4) * NCOEF, dtype=torch.float32, device=qkv.device)
    G.gdn_prefill(qkv.data_ptr(), a.data_ptr(), b.data_ptr(), A_log.data_ptr(), dt_bias.data_ptr(), coef.data_ptr(),
                 o.data_ptr(), state.data_ptr(), B, T, 16, 0)
    return o, state


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (updated in place) -> o [B,H,D] bf16."""
    B = qkv.shape[0]
    o = torch.empty(B, H, D, dtype=qkv.dtype, device=qkv.device)
    G.gdn_decode(qkv.data_ptr(), a.data_ptr(), b.data_ptr(), A_log.data_ptr(), dt_bias.data_ptr(), state.data_ptr(),
                o.data_ptr(), B, 16, 0)
    return o


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    y = torch.empty_like(x)
    G.gated_rmsnorm(x.data_ptr(), z.data_ptr(), weight.data_ptr(), y.data_ptr(), x.shape[0], eps, 512, 0)
    return y
