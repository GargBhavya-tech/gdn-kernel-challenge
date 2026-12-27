"""Qwen3.5-0.8B backbone: fused projections, the custom kernels, and a CUDA-graph decode step with static caches.

Matmuls run in `mm`: bf16 on GPUs with native bf16, fp16 otherwise (bf16 weights are converted once, in __init__).
The residual stream and every activation are rounded to bf16 at the same places as in the base model.
"""
import torch
import torch.nn.functional as F

import gdn_lib as G
import gdn_quant

BF16 = torch.bfloat16
GDN_OUT = 6144 + 2048 + 16 + 16          # fused [qkv | z | a | b]
ZAB = GDN_OUT - 6144                     # prefill computes [z | a | b] apart from qkv
A_OFF, B_OFF = 2048 * 2, 2064 * 2        # byte offsets of a, b inside a [z | a | b] row
# Rows per call of the prefill matmuls. Small outputs stay in the L2 cache, and the speed of cuBLAS depends on the row count in
# steps, so every matrix has its own best size (L4 under constant load, tools/time_steps.py rows).
MLP_SLICE = 768
CONV_SLICE = 256                         # qkv projection + convolution of sequences up to CONV_LONG tokens
CONV_STEP, CONV_LONG = 896, 1024         # and of longer ones
ZAB_SLICE = 768
OUT_SLICE = 896
HEAD_MARGIN = 8.0                        # batch 1: logits within this distance of the best are recomputed in int8
GPTQ = True                              # False: plain rounding (the backbone is then built about 12 s sooner on an L4)
LAZY = 9                                 # pending state updates per layer (LAZY in gdn_kernels.cu)
Q8_MAX_B = 2                             # decode batches up to this size: int8 weights with gemv8 (T4: gemm8tc wins from 3)
TC8_MAX_B = 16                           # up to this batch, the int8 weights on tensor cores (gemm8tc) for every matmul
TC8_HEAD_MAX_B = 32                      # and up to this one for the LM head (T4: 1.28 against 2.10 ms at batch 32)
if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
    TC8_MAX_B = TC8_HEAD_MAX_B = 64      # L4: faster than cuBLAS bf16 at every batch from 3 to 64
TC8_OUT_MAX_B = 32                       # except the output projections, where cuBLAS wins above this batch (L4, 64: 0.60, 0.68 ms)
BUCKET = 64                            # cache length granularity
ROPE_LEN = 8192
MAX_PREFILL_TOKENS = 65536               # larger prefills run in batch slices (sequences are independent) to bound memory


def _quantize(w):
    """w [O, I] -> int8 weights and bf16 scales (one per output and 64 inputs), in the layout of gemv8 in gdn_kernels.cu."""
    qs, ss = [], []
    for part in w.split(8192):
        o, i = part.shape
        x = part.float().view(o, i // 64, 64)
        s = (x.abs().amax(-1) / 127).to(BF16)
        q = (x / s.float().clamp(min=1e-30)[..., None]).round().clamp(-127, 127).to(torch.int8)
        qs.append(q.view(o // 32, 32, i // 16, 16).transpose(1, 2).contiguous())
        ss.append(s.view(o // 32, 32, i // 64).transpose(1, 2).contiguous())
    return torch.cat(qs), torch.cat(ss)


def _quantize4(w):
    """w [O, I] -> int4 weights, two per byte, and bf16 scales (one per output and 64 inputs) in the layout of head4 in
    gdn_kernels.cu. Each scale is the best of nine candidates by squared error."""
    qs, ss = [], []
    for part in w.split(8192):
        o, i = part.shape
        x = part.float().view(o, i // 64, 64)
        top, best, err = x.abs().amax(-1) / 7, None, None
        for f in torch.linspace(0.6, 1.0, 9).tolist():
            s = (top * f).to(BF16)
            q = (x / s.float().clamp(min=1e-30)[..., None]).round().clamp(-8, 7)
            e = (q * s.float()[..., None] - x).square().sum(-1)
            if best is None:
                best, sc, err = q, s, e
            else:
                m = e < err
                best, sc, err = torch.where(m[..., None], q, best), torch.where(m, s, sc), torch.where(m, e, err)
        q = best.to(torch.int32).view(o, i // 2, 2) & 15
        q = (q[..., 0] | q[..., 1] << 4).to(torch.uint8)
        qs.append(q.view(o // 32, 32, i // 32, 16).transpose(1, 2).contiguous())
        ss.append(sc.view(o // 32, 32, i // 64).transpose(1, 2).contiguous())
    return torch.cat(qs), torch.cat(ss)


def _rows(x, w, n):
    """x @ w, n rows of x at a time."""
    rows = x.view(-1, x.shape[-1])
    y = torch.empty(rows.shape[0], w.shape[1], dtype=x.dtype, device=x.device)
    for i in range(0, rows.shape[0], n):
        torch.matmul(rows[i:i + n], w, out=y[i:i + n])
    return y.view(*x.shape[:-1], -1)


class _State:
    """Static buffers of one batch shape; with `graph`, also the captured decode step that uses them."""

    def __init__(self, bb, B, cap):
        dev = bb.embed.device
        self.key, self.graph, self.logits = (B, cap), None, None
        self.conv = {i: torch.zeros(B, 4, 6144, dtype=BF16, device=dev) for i in bb.gdn_layers}      # token n in row n % 4
        if cap:                                  # recurrent states, see gdn_layer in gdn_kernels.cu
            def z(*shape, dtype=torch.float32):
                return {i: torch.zeros(B, 16, *shape, dtype=dtype, device=dev) for i in bb.gdn_layers}
            self.sq, self.cs = z(43, 128, dtype=torch.int32), z(128)     # 10-bit entries, three per word
            self.pk, self.pd, self.om = z(LAZY, 128, dtype=BF16), z(LAZY, 128), z(LAZY)
        if cap:                                  # keys and values: int8, one fp32 scale per vector
            def c(*shape, dtype):
                return {i: torch.zeros(B, bb.kv, cap, *shape, dtype=dtype, device=dev) for i in bb.attn_layers}
            self.k, self.v = c(bb.hd, dtype=torch.int8), c(bb.hd, dtype=torch.int8)
            self.ks, self.vs = c(dtype=torch.float32), c(dtype=torch.float32)
        self.ids = torch.zeros(B, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)


class Backbone:
    @torch.no_grad()
    def __init__(self, weights, dims):
        self.d = d = dims
        native = torch.cuda.is_bf16_supported(including_emulation=False)
        self.fmt, self.mm = (0, BF16) if native else (1, torch.float16)
        self.heads, self.kv, self.hd, self.rd = d.n_heads, d.n_kv_heads, d.head_dim, d.rotary_dim
        self.gdn_layers, self.attn_layers = d.gdn_layers, d.attn_layers
        W = weights

        def fused(prefix, names):
            # stored transposed, [I, O]: cuBLAS picks faster kernels for x @ w at decode batch sizes (T4: 9.1 against
            # 11.1 ms for all matmuls of a batch-32 step)
            return torch.cat([W.pop(f"{prefix}{n}.weight") for n in names]).to(self.mm).t().contiguous()

        def out_proj(name):
            # stored [O, I]: for this shape (1024 x 2048) that order is the faster one (T4, batch 32: 0.022 against 0.029 ms)
            return W.pop(name).to(self.mm).contiguous()

        def norm(name):
            return W.pop(name).to(BF16).contiguous()

        self.embed = W.pop("embed_tokens.weight").to(torch.float16).t().contiguous()    # [1024, vocab], LM head and lookup
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = dict(gdn=t == "linear_attention", in_norm=norm(p + "input_layernorm.weight"),
                     post_norm=norm(p + "post_attention_layernorm.weight"),
                     mlp=fused(p + "mlp.", ("gate_proj", "up_proj")), down=fused(p + "mlp.", ("down_proj",)))
            if L["gdn"]:
                q = p + "linear_attn."
                L.update(proj=fused(q, ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")), out=out_proj(q + "out_proj.weight"),
                         conv_w=W.pop(q + "conv1d.weight").squeeze(1).contiguous(),
                         A_log=W.pop(q + "A_log").float().contiguous(), dt_bias=W.pop(q + "dt_bias").float().contiguous(),
                         norm_w=W.pop(q + "norm.weight").float().contiguous())
            else:
                q = p + "self_attn."
                L.update(proj=fused(q, ("q_proj", "k_proj", "v_proj")), out=out_proj(q + "o_proj.weight"),
                         q_norm=norm(q + "q_norm.weight"), k_norm=norm(q + "k_norm.weight"))
            self.layers.append(L)
        last = self.layers[-1]
        if not last["gdn"]:                      # key and value columns alone, see _last_rows
            last["proj_kv"] = last["proj"][:, 2 * self.heads * self.hd:].contiguous()
        self.q8 = {id(w): _quantize(w.t().contiguous()) for L in self.layers for w in (L["proj"], L["mlp"], L["down"])}
        self.q8.update({id(L["out"]): _quantize(L["out"]) for L in self.layers})
        self.q8[id(self.embed)] = _quantize(self.embed.t().contiguous())          # for the LM head
        self.head4 = _quantize4(self.embed.t().contiguous())                      # and its int4 scan at batch 1
        self.best = torch.zeros(1, dtype=torch.int32, device=self.embed.device)
        dev0 = self.embed.device                 # gemm8tc scratch: 64-bit partial sums and counters, left zero by every call
        self.g8ws = torch.zeros(64 * 8224, dtype=torch.float32, device=dev0)
        self.g8cnt = torch.zeros(1024, dtype=torch.int32, device=dev0)
        final = norm("norm.weight")
        # every sublayer output is added and immediately normalized for the next sublayer
        self.next_norm = [L["in_norm"] for L in self.layers[1:]] + [final]
        dev = self.embed.device
        inv = 1.0 / (d.rope_theta ** (torch.arange(0, self.rd, 2, dtype=torch.float, device=dev) / self.rd))
        freqs = torch.arange(ROPE_LEN, dtype=torch.float, device=dev)[:, None] * inv[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos, self.sin = emb.cos().to(BF16), emb.sin().to(BF16)
        self.arange = torch.arange(ROPE_LEN, device=dev)
        self.st = None
        if GPTQ:
            gdn_quant.refine(self)               # better rounding of the same int8 and int4 weights

    # ------------------------------------------------------------------ building blocks
    def _linear(self, x, w):
        """The matmul of x [.., I] with a weight stored [I, O], or [O, I] for the output projections (no weight is square, so
        the shape tells which). Decode inputs are [B, I]: small batches use the int8 copy of w."""
        oi = w.shape[1] == x.shape[-1]
        O = w.shape[0] if oi else w.shape[1]
        B = x.shape[0] if x.dim() == 2 else 1 << 30
        tc = B <= (min(TC8_MAX_B, TC8_OUT_MAX_B) if oi else TC8_MAX_B) or (w is self.embed and B <= TC8_HEAD_MAX_B)
        if B > Q8_MAX_B and not tc:
            return _rows(x, w.t(), OUT_SLICE) if oi else x @ w
        q, s = self.q8[id(w)]
        y = torch.empty(x.shape[0], O, dtype=x.dtype, device=x.device)
        if B > Q8_MAX_B:
            G.gemm8tc(q.data_ptr(), s.data_ptr(), x.data_ptr(), y.data_ptr(), self.g8ws.data_ptr(), self.g8cnt.data_ptr(),
                      x.shape[1], O, B, int(x.dtype == torch.float16), self.g8ws.numel())
            return y
        G.gemv8(q.data_ptr(), s.data_ptr(), x.data_ptr(), y.data_ptr(), x.shape[1], O, x.shape[0], int(x.dtype == torch.float16))
        return y

    def _embed(self, ids):
        """Rows of the embedding for token ids of any shape; the table is stored transposed."""
        return self.embed.index_select(1, ids.reshape(-1)).t().contiguous().view(*ids.shape, self.embed.shape[0])

    def _add_norm(self, h, x, w):
        n = torch.empty(h.shape, dtype=self.mm, device=h.device)
        G.add_norm(h.data_ptr(), 0 if x is None else x.data_ptr(), w.data_ptr(), n.data_ptr(), h.numel() // 1024,
                   self.d.eps, self.fmt)
        return n

    def _head(self, x):
        """Logits [B, vocab] of one token per sequence, x [B, 1024] in fp16: a decode step, or the last token of a prefill."""
        if x.shape[0] > 1:
            return self._linear(x, self.embed)
        y = torch.empty(1, self.embed.shape[1], dtype=torch.float16, device=x.device)
        (q4, s4), (q8, s8) = self.head4, self.q8[id(self.embed)]
        G.head4(q4.data_ptr(), s4.data_ptr(), q8.data_ptr(), s8.data_ptr(), x.data_ptr(), y.data_ptr(), self.best.data_ptr(),
                x.shape[1], y.shape[1], HEAD_MARGIN)
        return y

    def _mlp_rows(self, L, n):
        """The MLP of a prefill, n [B, T, 1024]. A slice of rows at a time through the same two buffers: the wide
        intermediates stay in the L2 cache."""
        x, dev = n.view(-1, 1024), n.device
        S = min(MLP_SLICE, x.shape[0])
        y = torch.empty(x.shape[0], 1024, dtype=self.mm, device=dev)
        g, u = torch.empty(S, 7168, dtype=self.mm, device=dev), torch.empty(S, 3584, dtype=self.mm, device=dev)
        for i in range(0, x.shape[0], S):
            m = min(S, x.shape[0] - i)
            torch.matmul(x[i:i + m], L["mlp"], out=g[:m])
            G.swiglu(g.data_ptr(), u.data_ptr(), m, self.fmt)
            torch.matmul(u[:m], L["down"], out=y[i:i + m])
        return y.view(n.shape)

    def _conv_rows(self, i, L, x, st, B, T, b0):
        """qkv projection and causal convolution of a prefill, x [B*T, 1024] -> [B*T, 6144] bf16, in slices like _mlp_rows.
        Short sequences go several at a time; a long one is cut, with its last 3 rows kept in front of the next piece."""
        w, f = L["proj"][:, :6144], self.fmt
        qkv = torch.empty(B * T, 6144, dtype=BF16, device=x.device)
        ns, step = max(1, CONV_SLICE // T), min(T, CONV_SLICE if T <= CONV_LONG else CONV_STEP)
        p = torch.empty(3 + ns * step, 6144, dtype=self.mm, device=x.device)
        for s in range(0, B, ns):
            k = min(ns, B - s)
            for t0 in range(0, T, step):
                m, r0 = min(step, T - t0), s * T + t0
                torch.matmul(x[r0:r0 + k * m], w, out=p[3:3 + k * m])
                G.conv1d_prefill(p[3:].data_ptr(), L["conv_w"].data_ptr(), qkv[r0:].data_ptr(), st.conv[i][b0 + s:].data_ptr(),
                                 k, m, 1536, int(t0 > 0), f)
                if t0 + m < T:
                    p[:3].copy_(p[m:m + 3])
        return qkv

    def _mlp(self, L, n):
        if n.dim() == 3:
            return self._mlp_rows(L, n)
        g = self._linear(n, L["mlp"])
        u = torch.empty(*n.shape[:-1], 3584, dtype=self.mm, device=n.device)
        G.swiglu(g.data_ptr(), u.data_ptr(), n.numel() // 1024, self.fmt)
        return self._linear(u, L["down"])

    def _gdn(self, i, L, n, st, T, b0=0):
        """n [B, 1024] (decode, T is None) or [B, T, 1024] (prefill of batch rows b0..).
        Reads/writes st.conv[i] and the recurrent state of layer i."""
        B, dev, f = n.shape[0], n.device, self.fmt
        A, dt = L["A_log"].data_ptr(), L["dt_bias"].data_ptr()
        y = torch.empty(*n.shape[:-1], 2048, dtype=self.mm, device=dev)
        if T is None:
            p = self._linear(n, L["proj"])
            pp = p.data_ptr()
            G.gdn_layer(pp, st.conv[i].data_ptr(), L["conv_w"].data_ptr(), A, dt, st.sq[i].data_ptr(), st.cs[i].data_ptr(),
                        st.pk[i].data_ptr(), st.pd[i].data_ptr(), st.om[i].data_ptr(), st.pos.data_ptr(),
                        L["norm_w"].data_ptr(), y.data_ptr(), B, self.d.eps, self.gdn_layers.index(i) % LAZY, f)
            return self._linear(y, L["out"])
        rows = B * T
        x = n.view(rows, 1024)
        p = _rows(x, L["proj"][:, 6144:], ZAB_SLICE)
        pp = p.data_ptr()
        qkv = self._conv_rows(i, L, x, st, B, T, b0)
        o = torch.empty(rows, 2048, dtype=BF16, device=dev)
        S = torch.empty(B, 16, 128, 128, dtype=torch.float32, device=dev)
        G.gdn_prefill_any(qkv.data_ptr(), pp + A_OFF, pp + B_OFF, A, dt, o.data_ptr(), S.data_ptr(), B, T, ZAB, f)
        if st.key[1]:                            # decode steps will follow
            c = st.conv[i][b0:b0 + B]            # conv1d_prefill wrote [B, 6144, 4], oldest first
            c.copy_(c.reshape(B, 6144, 4).roll(T % 4, 2).transpose(1, 2))
            G.gdn_pack(S.data_ptr(), st.sq[i][b0:].data_ptr(), st.cs[i][b0:].data_ptr(), st.om[i][b0:].data_ptr(), B)
        del S, qkv
        G.gated_rmsnorm(o.data_ptr(), pp, L["norm_w"].data_ptr(), y.data_ptr(), rows * 16, self.d.eps, ZAB // 4, f)
        del p, o
        return self._linear(y, L["out"])

    def _attn_qkv(self, L, n, kc, vc, T, pos):
        """n: B*T rows of 1024 -> the fused projection rows and q [B, heads, T, hd] (mm dtype). Writes the keys and values
        of these T tokens into kc, vc [B, kv, cap, hd], from position 0 (pos None) or pos (a one-element GPU tensor)."""
        rows = n.numel() // 1024
        p = self._linear(n, L["proj"])
        q = torch.empty(rows // T, self.heads, T, self.hd, dtype=self.mm, device=n.device)
        G.attn_qkv(p.data_ptr(), L["q_norm"].data_ptr(), L["k_norm"].data_ptr(), self.cos.data_ptr(), self.sin.data_ptr(),
                   0 if pos is None else pos.data_ptr(), q.data_ptr(), kc.data_ptr(), vc.data_ptr(), T, kc.shape[2], rows,
                   self.d.eps, self.fmt)
        return p, q

    def _attn_out(self, L, p, out, T):
        """p: fused projection rows; out [B, heads, T, hd]."""
        if out.stride(-1) != 1:
            out = out.contiguous()
        sb, sh, st = (s // 4 for s in out.stride()[:3])
        y = torch.empty(*p.shape[:-1], self.heads * self.hd, dtype=self.mm, device=p.device)
        G.attn_gate(p.data_ptr(), out.data_ptr(), y.data_ptr(), out.shape[0] * T, T, sb, sh, st, self.fmt)
        return self._linear(y, L["out"])

    def _attn_prefill(self, i, L, n, st, T, b0):
        B, rep = n.shape[0], self.heads // self.kv
        kc, vc = (torch.empty(B, self.kv, T, self.hd, dtype=self.mm, device=n.device) for _ in range(2))
        p, q = self._attn_qkv(L, n, kc, vc, T, None)
        self._cache(i, st, kc, vc, T, b0)
        if self.fmt and G.TENSOR_CORES:          # no flash attention in PyTorch without bf16 support
            out = torch.empty_like(q)
            G.attn_fa(q.data_ptr(), kc.data_ptr(), vc.data_ptr(), out.data_ptr(), B, T, kc.shape[2])
        else:
            k, v = (x[:, :, None, :T].expand(-1, -1, rep, -1, -1).reshape(B, self.heads, T, self.hd) for x in (kc, vc))
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.hd ** -0.5)
        return self._attn_out(L, p, out, T)

    def _cache(self, i, st, kc, vc, T, b0):
        """Stores the keys and values of a prefill in the int8 cache, if decode steps will follow."""
        if st.key[1]:
            heads, cap = kc.shape[0] * self.kv, st.key[1]
            G.kv8_pack(kc.data_ptr(), st.k[i][b0:].data_ptr(), st.ks[i][b0:].data_ptr(), heads, T, cap, self.fmt)
            G.kv8_pack(vc.data_ptr(), st.v[i][b0:].data_ptr(), st.vs[i][b0:].data_ptr(), heads, T, cap, self.fmt)

    def _attn_decode(self, i, L, n, st):
        B, cap, dev = n.shape[0], st.key[1], n.device
        k, v, ks, vs, pos = (x.data_ptr() for x in (st.k[i], st.v[i], st.ks[i], st.vs[i], st.pos))
        p = self._linear(n, L["proj"])
        q = torch.empty(B, self.heads, 1, self.hd, dtype=self.mm, device=dev)
        G.attn_qkv8(p.data_ptr(), L["q_norm"].data_ptr(), L["k_norm"].data_ptr(), self.cos.data_ptr(), self.sin.data_ptr(), pos,
                    q.data_ptr(), k, v, ks, vs, cap, B, self.d.eps, self.fmt)
        # the heads that share a key/value head read it together
        s = torch.empty(B * self.kv, self.heads // self.kv, cap, dtype=torch.float32, device=dev)
        G.attn8_score(q.data_ptr(), k, ks, pos, s.data_ptr(), B * self.kv, cap, self.fmt)
        s = s.softmax(-1)
        part = torch.empty(B * self.kv * -(-cap // 128) * 1024, dtype=torch.float32, device=dev)
        out = torch.empty_like(q)
        G.attn8_value(s.data_ptr(), v, vs, pos, part.data_ptr(), out.data_ptr(), B * self.kv, cap, self.fmt)
        return self._attn_out(L, p, out, 1)

    def _attend(self, q, k, v):
        """Attention of one query token per head, q [B, heads, 1, hd], over k, v [B, kv, positions, hd]."""
        B = q.shape[0]
        q = (q * self.hd ** -0.5).reshape(B, self.kv, self.heads // self.kv, self.hd)
        s = (q @ k.transpose(-1, -2)).float()
        return (s.softmax(-1).to(self.mm) @ v).reshape(B, self.heads, 1, self.hd)

    def _last_rows(self, i, L, h, n, st, T, b0):
        """The last layer of a prefill, if it is an attention layer. Only the last token's output is used, so the other
        tokens need nothing but their keys and values. Returns the final hidden state [B, 1024] of the last token."""
        B = n.shape[0]
        kc, vc = (torch.empty(B, self.kv, T, self.hd, dtype=self.mm, device=n.device) for _ in range(2))
        G.attn_kv((n @ L["proj_kv"]).data_ptr(), L["k_norm"].data_ptr(), self.cos.data_ptr(), self.sin.data_ptr(), kc.data_ptr(),
                  vc.data_ptr(), T, kc.shape[2], B * T, self.d.eps, self.fmt)
        h, n = h[:, -1:].contiguous(), n[:, -1:].contiguous()
        p, q = self._attn_qkv(L, n, kc, vc, 1, self.arange[T - 1:T])
        n = self._add_norm(h, self._attn_out(L, p, self._attend(q, kc, vc), 1), L["post_norm"])
        self._cache(i, st, kc, vc, T, b0)
        return self._add_norm(h, self._mlp(L, n), self.next_norm[i])[:, 0]

    def _prefill_rows(self, ids, st, T, b0):
        """Prefill of batch rows b0 .. b0 + len(ids): fills their part of the state, returns their last-token logits."""
        h = self._embed(ids).to(BF16).contiguous()
        n = self._add_norm(h, None, self.layers[0]["in_norm"])
        for i, L in enumerate(self.layers):
            if "proj_kv" in L:
                return self._head(self._last_rows(i, L, h, n, st, T, b0).to(torch.float16))
            x = self._gdn(i, L, n, st, T, b0) if L["gdn"] else self._attn_prefill(i, L, n, st, T, b0)
            n = self._add_norm(h, x, L["post_norm"])
            del x
            n = self._add_norm(h, self._mlp(L, n), self.next_norm[i])
        return self._head(n[:, -1].to(torch.float16))

    # ------------------------------------------------------------------ decode
    def _decode_step(self, st):
        h = self._embed(st.ids).to(BF16).contiguous()
        n = self._add_norm(h, None, self.layers[0]["in_norm"])
        for i, L in enumerate(self.layers):
            x = self._gdn(i, L, n, st, None) if L["gdn"] else self._attn_decode(i, L, n, st)
            n = self._add_norm(h, x, L["post_norm"])
            n = self._add_norm(h, self._mlp(L, n), self.next_norm[i])
        st.pos.add_(1)
        return self._head(n.to(torch.float16))

    def _drop_state(self):
        if self.st is not None:
            torch.cuda.synchronize()             # the graph may still be running
            self.st = None

    def _decode_state(self, B, cap):
        if self.st is None or self.st.key != (B, cap) or self.st.graph is None:
            self._drop_state()
            st = _State(self, B, cap)
            self._decode_step(st)                # lazy initialization must happen outside the capture
            st.pos.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                st.logits = self._decode_step(st)
            st.graph, self.st = g, st
        return self.st

    # ------------------------------------------------------------------ interface
    @torch.no_grad()
    def prefill(self, input_ids, max_len):
        B, T = input_ids.shape
        if max_len > T:
            st = self._decode_state(B, -(-max_len // BUCKET) * BUCKET)
        else:                                    # no decode steps will follow: no key/value caches, no graph
            self._drop_state()
            st = self.st = _State(self, B, 0)
        step = max(1, MAX_PREFILL_TOKENS // T)
        out = [self._prefill_rows(input_ids[b0:b0 + step], st, T, b0) for b0 in range(0, B, step)]
        st.pos.fill_(T)
        return out[0] if len(out) == 1 else torch.cat(out)

    @torch.no_grad()
    def decode(self, input_ids):
        st = self.st
        st.ids.copy_(input_ids)
        st.graph.replay()
        return st.logits.clone()
