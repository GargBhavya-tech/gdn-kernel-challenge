"""Qwen3.5-0.8B backbone: fused projections, the custom kernels, and a CUDA-graph decode step with static caches.

Matmuls run in `mm`: bf16 on GPUs with native bf16, fp16 otherwise (bf16 weights are converted once, in __init__).
The residual stream and every activation are rounded to bf16 at the same places as in the base model.
"""
import torch
import torch.nn.functional as F

import gdn_lib as G
from gdnbench.model import rmsnorm_zc, rotate_half

BF16 = torch.bfloat16
GDN_OUT = 6144 + 2048 + 16 + 16          # fused [qkv | z | a | b]
STRIDE4 = GDN_OUT // 4
Z_OFF, A_OFF, B_OFF = 6144 * 2, 8192 * 2, 8208 * 2       # byte offsets inside a fused row
BUCKET = 64                              # cache length granularity
ROPE_LEN = 8192
MAX_PREFILL_TOKENS = 65536               # larger prefills run in batch slices (sequences are independent) to bound memory


class _State:
    """Static buffers of one batch shape; with `graph`, also the captured decode step that uses them."""

    def __init__(self, bb, B, cap):
        dev = bb.embed.device
        self.key, self.graph, self.logits = (B, cap), None, None
        self.conv = {i: torch.zeros(B, 6144, 4, dtype=BF16, device=dev) for i in bb.gdn_layers}
        self.ssm = {i: torch.zeros(B, 16, 128, 128, dtype=torch.float32, device=dev) for i in bb.gdn_layers}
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
            return torch.cat([W.pop(f"{prefix}{n}.weight") for n in names]).to(self.mm).contiguous()

        def norm(name):
            return W.pop(name).to(BF16).contiguous()

        self.embed = W.pop("embed_tokens.weight").to(self.mm)
        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            L = dict(gdn=t == "linear_attention", in_norm=norm(p + "input_layernorm.weight"),
                     post_norm=norm(p + "post_attention_layernorm.weight"),
                     mlp=fused(p + "mlp.", ("gate_proj", "up_proj")), down=fused(p + "mlp.", ("down_proj",)))
            if L["gdn"]:
                q = p + "linear_attn."
                L.update(proj=fused(q, ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")), out=fused(q, ("out_proj",)),
                         conv_w=W.pop(q + "conv1d.weight").squeeze(1).contiguous(),
                         A_log=W.pop(q + "A_log").float().contiguous(), dt_bias=W.pop(q + "dt_bias").float().contiguous(),
                         norm_w=W.pop(q + "norm.weight").float().contiguous())
            else:
                q = p + "self_attn."
                L.update(proj=fused(q, ("q_proj", "k_proj", "v_proj")), out=fused(q, ("o_proj",)),
                         q_norm=norm(q + "q_norm.weight"), k_norm=norm(q + "k_norm.weight"))
            self.layers.append(L)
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
    def _add_norm(self, h, x, w):
        n = torch.empty(h.shape, dtype=self.mm, device=h.device)
        G.add_norm(h.data_ptr(), 0 if x is None else x.data_ptr(), w.data_ptr(), n.data_ptr(), h.numel() // 1024,
                   self.d.eps, self.fmt)
        return n

    def _mlp(self, L, n):
        g = F.linear(n, L["mlp"])
        u = torch.empty(*n.shape[:-1], 3584, dtype=self.mm, device=n.device)
        G.swiglu(g.data_ptr(), u.data_ptr(), n.numel() // 1024, self.fmt)
        return F.linear(u, L["down"])

    def _gdn(self, i, L, n, st, T, b0=0):
        """n [B, 1024] (decode, T is None) or [B, T, 1024] (prefill of batch rows b0..).
        Reads/writes st.conv[i], st.ssm[i]."""
        B, dev, f = n.shape[0], n.device, self.fmt
        p = F.linear(n, L["proj"])
        pp, A, dt = p.data_ptr(), L["A_log"].data_ptr(), L["dt_bias"].data_ptr()
        rows = n.numel() // 1024
        qkv = torch.empty(rows, 6144, dtype=BF16, device=dev)
        o = torch.empty(rows, 2048, dtype=BF16, device=dev)
        if T is None:
            G.conv1d_decode(pp, st.conv[i].data_ptr(), L["conv_w"].data_ptr(), qkv.data_ptr(), B, STRIDE4, f)
            G.gdn_decode(qkv.data_ptr(), pp + A_OFF, pp + B_OFF, A, dt, st.ssm[i].data_ptr(), o.data_ptr(), B, GDN_OUT, f)
        else:
            G.conv1d_prefill(pp, L["conv_w"].data_ptr(), qkv.data_ptr(), st.conv[i][b0:].data_ptr(), B, T, STRIDE4, f)
            coef = torch.empty(B * 16 * ((T + 3) // 4) * 36, dtype=torch.float32, device=dev)
            G.gdn_prefill(qkv.data_ptr(), pp + A_OFF, pp + B_OFF, A, dt, coef.data_ptr(), o.data_ptr(),
                          st.ssm[i][b0:].data_ptr(), B, T, GDN_OUT, f)
            del coef
        del qkv
        y = torch.empty(*n.shape[:-1], 2048, dtype=self.mm, device=dev)
        G.gated_rmsnorm(o.data_ptr(), pp + Z_OFF, L["norm_w"].data_ptr(), y.data_ptr(), rows * 16, self.d.eps, STRIDE4, f)
        del p, o
        return F.linear(y, L["out"])

    def _qkv_attn(self, L, n, cos, sin):
        """n [B, T, 1024] -> q [B, heads, T, hd], k, v [B, kv, T, hd] (rotated, mm dtype), gate [B, T, heads*hd]."""
        B, T, _ = n.shape
        H, K, D, rd = self.heads, self.kv, self.hd, self.rd
        p = F.linear(n, L["proj"]).to(BF16)
        qg, k, v = p.split((2 * H * D, K * D, K * D), dim=-1)
        q, gate = qg.view(B, T, H, 2 * D).chunk(2, dim=-1)
        q = rmsnorm_zc(q, L["q_norm"], self.d.eps).transpose(1, 2)
        k = rmsnorm_zc(k.view(B, T, K, D), L["k_norm"], self.d.eps).transpose(1, 2)
        v = v.view(B, T, K, D).transpose(1, 2)
        q = torch.cat((q[..., :rd] * cos + rotate_half(q[..., :rd]) * sin, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * cos + rotate_half(k[..., :rd]) * sin, k[..., rd:]), dim=-1)
        return q.to(self.mm), k.to(self.mm), v.to(self.mm), gate.reshape(B, T, -1)

    def _attn_out(self, L, out, gate):
        return F.linear((out.to(BF16) * torch.sigmoid(gate)).to(self.mm), L["out"])

    def _attn_prefill(self, i, L, n, st, T, b0):
        B, rep = n.shape[0], self.heads // self.kv
        q, k, v, gate = self._qkv_attn(L, n, self.cos[None, None, :T], self.sin[None, None, :T])
        if i in st.k:
            st.k[i][b0:b0 + B, :, :T] = k
            st.v[i][b0:b0 + B, :, :T] = v
        k, v = (x[:, :, None].expand(-1, -1, rep, -1, -1).reshape(B, self.heads, T, self.hd) for x in (k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.hd ** -0.5)
        return self._attn_out(L, out.transpose(1, 2).reshape(B, T, -1), gate)

    def _attn_decode(self, i, L, n, st, cos, sin, hide):
        B, rep = n.shape[0], self.heads // self.kv
        q, k, v, gate = self._qkv_attn(L, n[:, None], cos, sin)
        st.k[i].index_copy_(2, st.pos, k)
        st.v[i].index_copy_(2, st.pos, v)
        # heads sharing a key/value head are rows of one batched matmul, so keys and values are never repeated
        q = (q * self.hd ** -0.5).reshape(B, self.kv, rep, self.hd)
        s = q @ st.k[i].transpose(-1, -2)
        s = s.float().masked_fill(hide, float("-inf")).softmax(-1).to(self.mm)
        return self._attn_out(L, (s @ st.v[i]).reshape(B, 1, -1), gate)[:, 0]

    def _prefill_rows(self, ids, st, T, b0):
        """Prefill of batch rows b0 .. b0 + len(ids): fills their part of the state, returns their last-token logits."""
        h = F.embedding(ids, self.embed).to(BF16).contiguous()
        n = self._add_norm(h, None, self.layers[0]["in_norm"])
        for i, L in enumerate(self.layers):
            x = self._gdn(i, L, n, st, T, b0) if L["gdn"] else self._attn_prefill(i, L, n, st, T, b0)
            n = self._add_norm(h, x, L["post_norm"])
            del x
            n = self._add_norm(h, self._mlp(L, n), self.next_norm[i])
        return F.linear(n[:, -1], self.embed)

    # ------------------------------------------------------------------ decode
    def _decode_step(self, st):
        h = F.embedding(st.ids, self.embed).to(BF16)
        cos, sin = self.cos[st.pos][None, None], self.sin[st.pos][None, None]
        hide = self.arange[:st.key[1]] > st.pos
        n = self._add_norm(h, None, self.layers[0]["in_norm"])
        for i, L in enumerate(self.layers):
            x = self._gdn(i, L, n, st, None) if L["gdn"] else self._attn_decode(i, L, n, st, cos, sin, hide)
            n = self._add_norm(h, x, L["post_norm"])
            n = self._add_norm(h, self._mlp(L, n), self.next_norm[i])
        st.pos.add_(1)
        return F.linear(n, self.embed)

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
