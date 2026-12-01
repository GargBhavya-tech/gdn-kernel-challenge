"""Emulator tests of gemm8 (int8 skinny matmul) and the adaptive-restart prefill. From the project root."""
import subprocess
import sys

sys.path[:0] = [".", "experiments"]
import torch


def q8_layout(w):
    """int8 weights and bf16 scales of w [O, I], in the layout of gemm8.cu"""
    O, I = w.shape
    x = w.float().view(O, I // 64, 64)
    s = (x.abs().amax(-1) / 127).to(torch.bfloat16)
    q = (x / s.float().clamp(min=1e-30)[..., None]).round().clamp(-127, 127).to(torch.int8)
    q = q.view(O // 16, 2, 8, I // 64, 8, 4, 2)                  # tile, j, g, group, kstep, tid, pair
    q = q.permute(0, 3, 4, 2, 5, 1, 6)                           # tile, group, kstep, g, tid, j, pair: 4 bytes per lane and step
    q = q.reshape(O // 16, I // 64, 2, 4, 32, 4).permute(0, 1, 2, 4, 3, 5).contiguous()
    return q, s.view(O // 16, 16, I // 64).transpose(1, 2).contiguous()


if __name__ == "__main__":
    from test_emu import BF, D, FP, H, R, _F, _I, _P, bind, check, emu, prefill_inputs
    K8 = "my_submission/gdn_kernels.cu"
    subprocess.run([sys.executable, "experiments/make_cp.py"], check=True)
    g8 = bind(emu.build(K8, "experiments/gemm8.cu"), "gemm8", _P * 4 + _I * 4)
    for O, I, B, fmt in ((64, 1024, 1, 1), (8224, 1024, 3, 1), (1024, 3584, 32, 1), (128, 2048, 9, 0), (160, 1024, 64, 1)):
        mm = FP if fmt else BF
        w, x = (torch.randn(O, I) * .05).half(), torch.randn(B, I).to(BF).to(mm)
        q, s = q8_layout(w)
        y = torch.empty(B, O, dtype=mm)
        g8(q, s, x, y, I, O, B, fmt)
        ref = w.float().view(O, I // 64, 64)
        sf = s.transpose(1, 2).reshape(O, I // 64).float()
        wq = ((ref / sf[..., None]).round().clamp(-127, 127) * sf[..., None]).view(O, I)
        check(f"gemm8 {O}x{I} B={B} fmt {fmt}", y.float(), x.float() @ wq.T, 5e-3)
    cp = bind(emu.build(K8, "experiments/gdn_prefill_cp.cu"), "gdn_prefill_cp", _P * 8 + _I * 4 + _F)
    for B, T, pieces, hard in ((1, 1, 4, 0), (1, 37, 2, 0), (1, 400, 4, 0), (2, 130, 3, 0), (1, 400, 4, 1)):
        qkv, a, b, A, dt = prefill_inputs(B, T)
        if hard:
            A = A * 0 - 30
        o, S = torch.empty(B, T, H, D, dtype=BF), torch.empty(B, H, D, D)
        cp(qkv, a, b, A, dt, torch.empty(B * H * ((T + 3) // 4) * 36), o, S, B, T, 16, pieces, 1e-4)
        ro, rS = R.gdn_prefill(qkv, a, b, A, dt)
        check(f"restart prefill {B}x{T} pieces {pieces}{' no decay' if hard else ''} o", o, ro, 1.5e-3)
        check(f"restart prefill {B}x{T} pieces {pieces}{' no decay' if hard else ''} S", S, rS, 1.5e-3)
