"""Qwen3.5-0.8B backbone: fused projections, the custom kernels, and a CUDA-graph decode step with static caches.

Matmuls run in `mm`: bf16 on GPUs with native bf16, fp16 otherwise (bf16 weights are converted once, in __init__).
The residual stream and every activation are rounded to bf16 at the same places as in the base model.
"""
import torch
import torch.nn.functional as F

import gdn_lib as G

BF16 = torch.bfloat16
GDN_OUT = 6144 + 2048 + 16 + 16          # fused [qkv | z | a | b]
STRIDE4 = GDN_OUT // 4
Z_OFF, A_OFF, B_OFF = 6144 * 2, 8192 * 2, 8208 * 2       # byte offsets inside a fused row
LAZY = 9                                 # pending state updates per layer (LAZY in gdn_kernels.cu)
Q8_MAX_B = 2                             # decode batches up to this size: int8 weights with gemv8 (T4: gemm8tc wins from 3)
TC8_MAX_B = 16                           # up to this batch, the int8 weights on tensor cores (gemm8tc) for every matmul
TC8_HEAD_MAX_B = 32                      # and up to this one for the LM head (T4: 1.28 against 2.10 ms at batch 32)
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


class _State:
    """Static buffers of one batch shape; with `graph`, also the captured decode step that uses them."""

    def __init__(self, bb, B, cap):
        dev = bb.embed.device
        self.key, self.graph, self.logits = (B, cap), None, None
        self.conv = {i: torch.zeros(B, 6144, 4, dtype=BF16, device=dev) for i in bb.gdn_layers}
        if cap:                                  # recurrent states, see gdn_layer in gdn_kernels.cu
            def z(*shape, dtype=torch.float32):
                return {i: torch.zeros(B, 16, *shape, dtype=dtype, device=dev) for i in bb.gdn_layers}
            self.sq, self.cs = z(128, 128, dtype=torch.float16), z(128)
            self.pk, self.pd, self.om = z(LAZY, 128, dtype=BF16), z(LAZY, 128), z(LAZY)
        shape = (B, bb.kv, cap, bb.hd)
        self.k = {i: torch.zeros(shape, dtype=bb.mm, device=dev) for i in bb.attn_layers} if cap else {}
        self.v = {i: torch.zeros(shape, dtype=bb.mm, device=dev) for i in bb.attn_layers} if cap else {}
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
        self.q8 = {id(w): _quantize(w.t().contiguous()) for L in self.layers for w in (L["proj"], L["mlp"], L["down"])}
        self.q8.update({id(L["out"]): _quantize(L["out"]) for L in self.layers})
        self.q8[id(self.embed)] = _quantize(self.embed.t().contiguous())          # for the LM head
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

    # ------------------------------------------------------------------ building blocks
    def _linear(self, x, w):
        """The matmul of x [.., I] with a weight stored [I, O], or [O, I] for the output projections (no weight is square, so
        the shape tells which). Decode inputs are [B, I]: small batches use the int8 copy of w."""
        oi = w.shape[1] == x.shape[-1]
        O = w.shape[0] if oi else w.shape[1]
        B = x.shape[0] if x.dim() == 2 else 1 << 30
        tc = B <= TC8_MAX_B or (w is self.embed and B <= TC8_HEAD_MAX_B)
        if B > Q8_MAX_B and not tc:
            return F.linear(x, w) if oi else x @ w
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

    def _mlp(self, L, n):
        g = self._linear(n, L["mlp"])
        u = torch.empty(*n.shape[:-1], 3584, dtype=self.mm, device=n.device)
        G.swiglu(g.data_ptr(), u.data_ptr(), n.numel() // 1024, self.fmt)
        return self._linear(u, L["down"])

    def _gdn(self, i, L, n, st, T, b0=0):
        """n [B, 1024] (decode, T is None) or [B, T, 1024] (prefill of batch rows b0..).
        Reads/writes st.conv[i] and the recurrent state of layer i."""
        B, dev, f = n.shape[0], n.device, self.fmt
        p = self._linear(n, L["proj"])
        pp, A, dt = p.data_ptr(), L["A_log"].data_ptr(), L["dt_bias"].data_ptr()
        y = torch.empty(*n.shape[:-1], 2048, dtype=self.mm, device=dev)
        if T is None:
            G.gdn_layer(pp, st.conv[i].data_ptr(), L["conv_w"].data_ptr(), A, dt, st.sq[i].data_ptr(), st.cs[i].data_ptr(),
                        st.pk[i].data_ptr(), st.pd[i].data_ptr(), st.om[i].data_ptr(), st.pos.data_ptr(),
                        L["norm_w"].data_ptr(), y.data_ptr(), B, self.d.eps, self.gdn_layers.index(i) % LAZY, f)
            return self._linear(y, L["out"])
        rows = B * T
        qkv = torch.empty(rows, 6144, dtype=BF16, device=dev)
        o = torch.empty(rows, 2048, dtype=BF16, device=dev)
        G.conv1d_prefill(pp, L["conv_w"].data_ptr(), qkv.data_ptr(), st.conv[i][b0:].data_ptr(), B, T, STRIDE4, f)
        S = torch.empty(B, 16, 128, 128, dtype=torch.float32, device=dev)
        G.gdn_prefill_any(qkv.data_ptr(), pp + A_OFF, pp + B_OFF, A, dt, o.data_ptr(), S.data_ptr(), B, T, GDN_OUT, f)
        if st.key[1]:                            # decode steps will follow
            G.gdn_pack(S.data_ptr(), st.sq[i][b0:].data_ptr(), st.cs[i][b0:].data_ptr(), st.om[i][b0:].data_ptr(), B)
        del S, qkv
        G.gated_rmsnorm(o.data_ptr(), pp + Z_OFF, L["norm_w"].data_ptr(), y.data_ptr(), rows * 16, self.d.eps, STRIDE4, f)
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
        if i in st.k:
            kc, vc = st.k[i][b0:b0 + B], st.v[i][b0:b0 + B]
        else:
            kc, vc = (torch.empty(B, self.kv, T, self.hd, dtype=self.mm, device=n.device) for _ in range(2))
        p, q = self._attn_qkv(L, n, kc, vc, T, None)
        if self.fmt and T >= ATTN_MIN_T:
            out = causal_attention(q, kc, vc, T, self.hd ** -0.5)
        else:
            k, v = (x[:, :, None, :T].expand(-1, -1, rep, -1, -1).reshape(B, self.heads, T, self.hd) for x in (kc, vc))
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.hd ** -0.5)
        return self._attn_out(L, p, out, T)

    def _attn_decode(self, i, L, n, st, hide):
        B, rep = n.shape[0], self.heads // self.kv
        p, q = self._attn_qkv(L, n, st.k[i], st.v[i], 1, st.pos)
        # heads sharing a key/value head are rows of one batched matmul, so keys and values are never repeated
        q = (q * self.hd ** -0.5).reshape(B, self.kv, rep, self.hd)
        s = q @ st.k[i].transpose(-1, -2)
        s = s.float().masked_fill(hide, float("-inf")).softmax(-1).to(self.mm)
        return self._attn_out(L, p, (s @ st.v[i]).reshape(B, self.heads, 1, self.hd), 1)

    def _prefill_rows(self, ids, st, T, b0):
        """Prefill of batch rows b0 .. b0 + len(ids): fills their part of the state, returns their last-token logits."""
        h = self._embed(ids).to(BF16).contiguous()
        n = self._add_norm(h, None, self.layers[0]["in_norm"])
        for i, L in enumerate(self.layers):
            x = self._gdn(i, L, n, st, T, b0) if L["gdn"] else self._attn_prefill(i, L, n, st, T, b0)
            n = self._add_norm(h, x, L["post_norm"])
            del x
            n = self._add_norm(h, self._mlp(L, n), self.next_norm[i])
        return n[:, -1].to(torch.float16) @ self.embed

    # ------------------------------------------------------------------ decode
    def _decode_step(self, st):
        h = self._embed(st.ids).to(BF16).contiguous()
        hide =self.arange[:st.key[1]] > st.pos
        n = self._add_norm(h, None, self.layers[0]["in_norm"])
        for i, L in enumerate(self.layers):
            x = self._gdn(i, L, n, st, None) if L["gdn"] else self._attn_decode(i, L, n, st, hide)
            n = self._add_norm(h, x, L["post_norm"])
            n = self._add_norm(h, self._mlp(L, n), self.next_norm[i])
        st.pos.add_(1)
        return self._linear(n.to(torch.float16), self.embed)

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
