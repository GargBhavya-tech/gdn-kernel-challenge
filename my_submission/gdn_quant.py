"""Rounds the decode weights to int8, and the LM-head scan to int4, with GPTQ (arXiv 2210.17323): one input column after the
other, moving each rounding error into the columns that are not rounded yet. That needs the second moments of the real
inputs of every matmul; they come from text the model writes itself when the backbone is built, so no data file is needed.
Formats and kernels are those of plain rounding, so decode runs at the same speed."""
import torch

BF16 = torch.bfloat16


def _pack(q, s, bits):
    """q [O, I] integers, s [O, I/64] -> the layouts of gemv8 (8 bits) and head4 (4 bits) in gdn_kernels.cu."""
    qs, ss = [], []
    for a, b in zip(q.split(8192), s.split(8192)):
        o, i = a.shape
        if bits == 4:
            a = a.to(torch.int32).view(o, i // 2, 2) & 15
            a = (a[..., 0] | a[..., 1] << 4).to(torch.uint8)
        qs.append(a.view(o // 32, 32, -1, 16).transpose(1, 2).contiguous())
        ss.append(b.to(BF16).view(o // 32, 32, i // 64).transpose(1, 2).contiguous())
    return torch.cat(qs), torch.cat(ss)


def _scales(x, bits):
    """x [.., 64] -> one scale per group: the largest weight for int8, the best of nine by squared error for int4."""
    top = x.abs().amax(-1) / (2 ** (bits - 1) - 1)
    if bits == 8:
        return top.to(BF16).float()
    best = err = None
    for f in torch.linspace(0.6, 1.0, 9).tolist():
        s = (top * f).to(BF16).float()
        e = ((x / s.clamp(min=1e-30)[..., None]).round().clamp(-8, 7) * s[..., None] - x).square().sum(-1)
        best, err = (s, e) if best is None else (torch.where(e < err, s, best), torch.minimum(e, err))
    return best


def _gptq(W, H, bits, damp=0.01):
    """W [L, O, I] fp32 (overwritten), H [L, I, I] -> integers [L, O, I], scales [L, O, I/64]. L matrices at once."""
    L, O, I = W.shape
    H = H.clone()
    d = H.diagonal(dim1=-2, dim2=-1)
    d += damp * d.mean(-1, keepdim=True)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    del H
    lo, hi = -8 if bits == 4 else -127, 2 ** (bits - 1) - 1
    Q, S = torch.empty(L, O, I, dtype=torch.int8, device=W.device), torch.empty(L, O, I // 64, device=W.device)
    for a in range(0, I, 64):
        b = a + 64
        B, u, E = W[:, :, a:b].clone(), U[:, a:b, a:b], torch.empty(L, O, 64, device=W.device)
        s = S[:, :, a // 64] = _scales(B, bits)
        inv = 1 / s.clamp(min=1e-30)
        for j in range(64):
            q = (B[:, :, j] * inv).round_().clamp_(lo, hi)
            Q[:, :, a + j] = q.to(torch.int8)
            E[:, :, j] = e = (B[:, :, j] - q * s) / u[:, j, j, None]
            B[:, :, j + 1:] -= e[..., None] * u[:, None, j, j + 1:]
        W[:, :, b:] -= E @ U[:, a:b, b:]
    return Q, S


def _moments(bb, steps=256, B=64, seed=3):
    """{id(weight): mean of x x^T} over the inputs x of every decode matmul, while the model writes B texts."""
    H, buf, linear = {}, {}, bb._linear
    g = torch.Generator(device=bb.embed.device).manual_seed(seed)

    def spy(x, w):
        buf.setdefault(id(w), []).append(x)
        return linear(x, w)

    def sample(logits):
        return torch.multinomial(logits.float().softmax(-1), 1, generator=g)[:, 0]
    ids = torch.randint(0, 248000, (B, 4), generator=g, device=bb.embed.device)
    t = sample(bb.prefill(ids, 4 + steps))
    bb._linear = spy                                          # hides the method; these steps run outside the captured graph
    try:
        for i in range(steps):
            bb.st.ids.copy_(t)
            t = sample(bb._decode_step(bb.st))
            if i % 32 == 31 or i == steps - 1:
                for k, v in buf.items():
                    x = torch.cat(v).float()
                    H[k] = H[k].addmm_(x.t(), x) if k in H else x.t() @ x
                buf.clear()
    finally:
        del bb._linear
        bb._drop_state()
    return {k: h / (steps * B) for k, h in H.items()}


@torch.no_grad()
def refine(bb):
    """Replaces the plainly rounded weights of a finished backbone (bb.q8, bb.head4)."""
    H, groups = _moments(bb), {}
    for L in bb.layers:                                       # equal shapes are done together
        for k in ("proj", "mlp", "down", "out"):
            groups.setdefault((k, L[k].shape), []).append(L[k])
    for (k, _), ws in groups.items():
        Q, S = _gptq(torch.stack([(w if k == "out" else w.t()).float() for w in ws]), torch.stack([H.pop(id(w)) for w in ws]), 8)
        for w, q, s in zip(ws, Q, S):
            bb.q8[id(w)] = _pack(q, s, 8)
        del Q, S
    h = H.pop(id(bb.embed))[None]
    for bits in (8, 4):
        Q, S = _gptq(bb.embed.t().float()[None].clone(), h, bits)
        if bits == 8:
            bb.q8[id(bb.embed)] = _pack(Q[0], S[0], 8)
        else:
            bb.head4 = _pack(Q[0], S[0], 4)
        del Q, S
    torch.cuda.empty_cache()
