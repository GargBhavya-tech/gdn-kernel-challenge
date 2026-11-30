"""Compiles gdn_kernels.cu and exposes its launchers. Every call runs on PyTorch's current CUDA stream."""
import os
from ctypes import c_float, c_int, c_void_p

import torch

from gdnbench.cuda import load_cuda

STATE_BITS = 16                          # format of the decode state: 16 = fp16, 8 = int8
_lib = load_cuda([os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn_kernels.cu")], name="gdn_kernels",
                 extra_flags=[f"-DSTATE_BITS={STATE_BITS}"])


def _bind(name, argtypes):
    fn = getattr(_lib, name + "_launch")
    fn.restype, fn.argtypes = c_int, argtypes + [c_void_p]      # the last argument is always the CUDA stream

    def call(*args):
        err = fn(*args, torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"{name}: CUDA error {err}")
    return call


_P, _I, _F = [c_void_p], [c_int], [c_float]
conv1d_prefill = _bind("conv1d_prefill", _P * 4 + _I * 4)
conv1d_decode = _bind("conv1d_decode", _P * 4 + _I * 3)
gdn_prefill = _bind("gdn_prefill", _P * 8 + _I * 4)
gdn_decode = _bind("gdn_decode", _P * 7 + _I * 3)
gated_rmsnorm = _bind("gated_rmsnorm", _P * 4 + _I + _F + _I * 2)
add_norm = _bind("add_norm", _P * 4 + _I + _F + _I)
gdn_pack = _bind("gdn_pack", _P * 4 + _I)
gdn_layer = _bind("gdn_layer", _P * 13 + _I + _F + _I * 2)
gdn_decode_lazy = _bind("gdn_decode_lazy", _P * 12 + _I * 4)
attn_qkv = _bind("attn_qkv", _P * 9 + _I * 3 + _F + _I)
attn_gate = _bind("attn_gate", _P * 3 + _I * 6)
gemv8 = _bind("gemv8", _P * 4 + _I * 4)
swiglu = _bind("swiglu", _P * 2 + _I * 2)
