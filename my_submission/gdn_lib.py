"""Compiles gdn_kernels.cu and exposes its launchers. Every call runs on PyTorch's current CUDA stream."""
import os
from ctypes import c_float, c_int, c_void_p

import torch

from gdnbench.cuda import load_cuda

_lib = load_cuda([os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn_kernels.cu")], name="gdn_kernels")


def _bind(name, argtypes):
    fn = getattr(_lib, name + "_launch")
    fn.restype, fn.argtypes = c_int, argtypes + [c_void_p]      # the last argument is always the CUDA stream

    def call(*args):
        err = fn(*args, torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"{name}: CUDA error {err}")
    return call


_P, _I, _F = [c_void_p], [c_int], [c_float]
conv1d_prefill = _bind("conv1d_prefill", _P * 4 + _I * 5)
conv1d_decode = _bind("conv1d_decode", _P * 4 + _I * 3)
gdn_prefill = _bind("gdn_prefill", _P * 8 + _I * 4)
gdn_decode = _bind("gdn_decode", _P * 7 + _I * 3)
gated_rmsnorm = _bind("gated_rmsnorm", _P * 4 + _I + _F + _I * 2)
add_norm = _bind("add_norm", _P * 4 + _I + _F + _I)
gdn_pack = _bind("gdn_pack", _P * 4 + _I)
gdn_layer = _bind("gdn_layer", _P * 13 + _I + _F + _I * 2)
attn_qkv = _bind("attn_qkv", _P * 9 + _I * 3 + _F + _I)
attn_kv = _bind("attn_kv", _P * 6 + _I * 3 + _F + _I)
attn_qkv8 = _bind("attn_qkv8", _P * 11 + _I * 2 + _F + _I)
kv8_pack = _bind("kv8_pack", _P * 3 + _I * 4)
attn8_score = _bind("attn8_score", _P * 5 + _I * 3)
attn8_value = _bind("attn8_value", _P * 6 + _I * 3)
head4 = _bind("head4", _P * 7 + _I * 2 + _F)
attn_gate = _bind("attn_gate", _P * 3 + _I * 6)
gemv8 = _bind("gemv8", _P * 4 + _I * 4)
gemm8tc = _bind("gemm8tc", _P * 6 + _I * 5)
attn_fa = _bind("attn_fa", _P * 4 + _I * 3)
swiglu = _bind("swiglu", _P * 2 + _I * 2)
_prefill_tc16 = _bind("gdn_prefill_tc16", _P * 10 + _I * 4)
_prefill_pipe = _bind("gdn_prefill_pipe", _P * 7 + _I * 6)

# GPUs without bf16 tensor cores (a T4): the two-pass fp16 tensor-core prefill wins once several sequences give enough heads to
# fill the GPU; with one sequence the 4-token kernel is a little faster. sm_80 and newer use the single-pass kernel instead.
TC16_MIN_B = 2
TENSOR_CORES = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 5)
BF16_CORES = TENSOR_CORES and torch.cuda.get_device_capability() >= (8, 0)
NCOEF = 36                       # floats per (sequence, head, 4-token chunk) of the 4-token kernel's scratch
_TC16_BYTES = 52 * 4 + (512 + 2048) * 2   # per (sequence, head, 16-token chunk): scalars, two 16x16 matrices, k transposed



def prefill_kernel(B):
    """Which prefill kernel runs a batch of B sequences: "pipe8", "pipe4" (single pass on tensor cores, that many
    16-column value tiles per block; + "b" for bf16 operands, sm_80 and newer), "tc16" (two passes) or "chunk4"."""
    if not TENSOR_CORES:
        return "chunk4"
    if PREFILL:
        return PREFILL
    if BF16_CORES:                                   # measured on an L4: half-head blocks win only with one sequence
        return "pipe4b" if B == 1 else "pipe8b"
    return "tc16" if B >= TC16_MIN_B else "chunk4"


PREFILL = None                   # set to a name above to force one kernel (tools/bench_pipe.py)


def gdn_prefill_any(qkv, a, b, A_log, dt, o, S, B, T, a_stride, fmt):
    """Runs the chunked recurrence with whichever kernel suits the batch size; arguments are device pointers. Scratch is
    allocated here and freed on return."""
    dev, kind = torch.cuda.current_device(), prefill_kernel(B)
    if kind.startswith("pipe"):
        _prefill_pipe(qkv, a, b, A_log, dt, o, S, B, T, a_stride, fmt, int(kind[4]), 0 if kind.endswith("b") else 1)
    elif kind == "tc16":
        n = B * 16 * ((T + 15) // 16)
        sc = torch.empty(n * _TC16_BYTES, dtype=torch.uint8, device=dev)
        p = sc.data_ptr()
        _prefill_tc16(qkv, a, b, A_log, dt, p, p + n * 208, p + n * 1232, o, S, B, T, a_stride, fmt)
    else:
        coef = torch.empty(B * 16 * ((T + 3) // 4) * NCOEF, dtype=torch.float32, device=dev)
        gdn_prefill(qkv, a, b, A_log, dt, coef.data_ptr(), o, S, B, T, a_stride, fmt)
