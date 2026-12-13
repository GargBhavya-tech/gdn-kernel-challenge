"""The attention used before attn_fa: chunks of queries with cuBLAS. Kept for bench_attn*.py and ab_attn.py."""
import torch

ATTN_CHUNK = 256                         # query tokens per chunk of causal_attention (best measured on a T4: 128-512)
ATTN_CHUNK_ELEMS = 1 << 26               # at most this many score elements per chunk (128 MB in fp16): smaller chunks if needed
ATTN_MIN_T = 2048                        # shorter prompts: PyTorch's kernel (whole-model A/B on a T4: no gain below)


def causal_attention(q, kc, vc, T, scale):
    """Causal attention with grouped heads for fp16 on GPUs without flash attention (a T4: PyTorch's memory-efficient
    kernel reaches about 4 TFLOP/s there). q [B, H, T, D]; kc, vc [B, KV, >= T, D], the first T positions are used.
    Query chunks only multiply the keys up to their end, so the masked half is mostly skipped; the H / KV heads that share
    a key head are rows of one matmul. Scores and probabilities are fp16 (as in decode); softmax accumulates in fp32."""
    B, H, _, D = q.shape
    KV = kc.shape[1]
    rep = H // KV
    qs = (q * scale).view(B, KV, rep, T, D)
    out = torch.empty_like(q)
    ov = out.view(B, KV, rep, T, D)
    C = max(64, min(ATTN_CHUNK, T, ATTN_CHUNK_ELEMS // (B * H * T)) // 64 * 64)
    for c0 in range(0, T, C):
        c1 = min(T, c0 + C)
        n = c1 - c0
        s = qs[:, :, :, c0:c1].reshape(B, KV, rep * n, D) @ kc[:, :, :c1].transpose(-1, -2)
        sd = s.view(B, KV, rep, n, c1)[..., c0:]                           # the diagonal block: mask above it
        sd.masked_fill_(torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
        ov[:, :, :, c0:c1] = (torch.softmax(s, -1) @ vc[:, :, :c1]).view(B, KV, rep, n, D)
    return out
