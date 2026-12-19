"""Textual variants of the gdn_pipe_kernel of 9a04239 (gdn_pipe_old.cu); "constants" is the one now in the submission. Used by tools/tune_pipe.py on a GPU and by
experiments/test_pipe_variants.py on the emulator.

block inverse: the 16 x 16 triangle is cut into 8 x 8 blocks, L = [A 0; B C]. The helper solves for inv(A), inv(C) and -inv(C) B
    at the same time, 7 serial steps instead of 15. The state warps then compute U0 = r0 inv(A)^T and, from [U0, r1], U1: the
    same two multiplies, now one after the other.
wide loads: the operands of one lane for two consecutive multiplies lie next to each other, so one 16-byte load replaces four
    4-byte loads. This reorders the key dimensions: accumulator n, lane pair tid holds word pw(n, tid).
three tiles, early a, b, spread: see there; they build on the first two."""
import os

INVERSE = [
    ("hw == PH - 4 && lane < PT) {\n                const int c = lane;\n                float x[PT];",
     "hw == PH - 4) {\n                // lanes 0-7: inv(A), 8-15: inv(C), 16-23: -inv(C) B, 24-31: the zero block\n"
     "                const int c = lane & 15, hi = (lane >> 3) == 1 || (lane >> 3) == 2 ? 8 : 0;\n                float x[8];"),
    ("for (int u = 0; u < PT; ++u) x[u] = u == c ? 1.f : 0.f;",
     "for (int i = 0; i < 2; ++i) {\n"
     "                    const float4 v = ((const float4*)lt[c & 7])[2 + i];\n"
     "                    const bool m = (lane >> 3) == 2;\n"
     "                    x[4 * i] = m ? -v.x : hi + 4 * i == c ? 1.f : 0.f;\n"
     "                    x[4 * i + 1] = m ? -v.y : hi + 4 * i + 1 == c ? 1.f : 0.f;\n"
     "                    x[4 * i + 2] = m ? -v.z : hi + 4 * i + 2 == c ? 1.f : 0.f;\n"
     "                    x[4 * i + 3] = m ? -v.w : hi + 4 * i + 3 == c ? 1.f : 0.f;\n"
     "                }"),
    ("for (int s = 0; s < PT - 1; ++s) {\n                    float l[PT];", "for (int s = 0; s < 7; ++s) {\n                    float l[8];"),
    ("for (int i = (s + 1) / 4; i < 4; ++i) {\n                        const float4 v = ((const float4*)lt[s])[i];",
     "for (int i = (s + 1) / 4; i < 2; ++i) {\n                        const float4 v = ((const float4*)lt[hi + s])[hi / 4 + i];"),
    ("for (int u = s + 1; u < PT; ++u) x[u] -= l[u] * x[s];", "for (int u = s + 1; u < 8; ++u) x[u] -= l[u] * x[s];"),
    ("for (int u = 0; u < PT; ++u) li[u * PT + c] = pone<P>(x[u]);", "for (int u = 0; u < 8; ++u) li[(hi + u) * PT + c] = pone<P>(x[u]);"),
    ("pmma<P>(U[j], A, Bm);\n                }\n                pacc<P>(U[0], U[1], A);",
     "pmma<P>(U[j], A, Bm);\n                    A[2 * j] = ppack<P>(U[j][0], U[j][1]);           // [U0, r1], then [U0, U1]\n"
     "                    A[2 * j + 1] = ppack<P>(U[j][2], U[j][3]);\n                }"),
]
WIDE_GRAM = [
    ("""                for (int blk = 0; blk < 8; ++blk) {
                    u32 A[4], Bm[2];
#pragma unroll
                    for (int i = 0; i < 4; ++i) A[i] = ab[rot(g + (i & 1) * 8, blk * 8 + tid + (i >> 1) * 4)];
#pragma unroll
                    for (int i = 0; i < 2; ++i) Bm[i] = kb[rot(j * 8 + g, blk * 8 + tid + i * 4)];
                    pmma<P>(blk & 1 ? C2 : C, A, Bm);
                }
""", """                for (int bp = 0; bp < 4; ++bp) {             // any order of the 128 dimensions gives the same sum
                    const uint4 a0 = *(const uint4*)&ab[rot(g, bp * 16 + tid * 4)], a1 = *(const uint4*)&ab[rot(g + 8, bp * 16 + tid * 4)];
                    const uint4 bv = *(const uint4*)&kb[rot(j * 8 + g, bp * 16 + tid * 4)];
                    const u32 A0[4] = {a0.x, a1.x, a0.y, a1.y}, A1[4] = {a0.z, a1.z, a0.w, a1.w}, B0[2] = {bv.x, bv.y}, B1[2] = {bv.z, bv.w};
                    pmma<P>(C, A0, B0);
                    pmma<P>(C2, A1, B1);
                }
"""),
]
WIDE_STATE = [
    ("""                for (int blk = 0; blk < 8; ++blk) {          // S^T k, S^T q
                    u32 A[4];
                    pacc<P>(S[2 * blk], S[2 * blk + 1], A);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        u32 Bq[2], Bk[2];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int at = rot(j * 8 + g, blk * 8 + tid + i * 4);
                            Bq[i] = qb[at];
                            Bk[i] = kb[at];
                        }
                        pmma<P>(Yk[j], A, Bk);
                        pmma<P>(Yq[j], A, Bq);
                    }
                }
""", """                for (int bp = 0; bp < 4; ++bp) {             // S^T k, S^T q
                    u32 A0[4], A1[4];
                    pacc<P>(S[4 * bp], S[4 * bp + 1], A0);
                    pacc<P>(S[4 * bp + 2], S[4 * bp + 3], A1);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int at = rot(j * 8 + g, bp * 16 + tid * 4);
                        const uint4 x = *(const uint4*)&kb[at], y = *(const uint4*)&qb[at];
                        const u32 k0[2] = {x.x, x.y}, k1[2] = {x.z, x.w}, q0[2] = {y.x, y.y}, q1[2] = {y.z, y.w};
                        pmma<P>(Yk[j], A0, k0);
                        pmma<P>(Yq[j], A0, q0);
                        pmma<P>(Yk[j], A1, k1);
                        pmma<P>(Yq[j], A1, q1);
                    }
                }
"""),
    ("""                for (int n = 0; n < 16; ++n) {               // S^T <- Dc S^T + U K; the B operand is K^T, read from K
                    u32 Bm[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int t = i * 8 + tid * 2, kw = n * 4 + g / 2;
                        Bm[i] = __byte_perm(kb[rot(t, kw)], kb[rot(t + 1, kw)], g & 1 ? 0x7632 : 0x5410);
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) S[n][i] *= Dc;
                    pmma<P>(S[n], A, Bm);
                }
""", """                for (int bp = 0; bp < 4; ++bp) {             // S^T <- Dc S^T + U K; the B operand is K^T, read from K
                    u32 Bm[4][2];
                    const u32 sel = g & 1 ? 0x7632 : 0x5410;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int t = i * 8 + tid * 2, kw = bp * 16 + (g / 2) * 4;
                        const uint4 x = *(const uint4*)&kb[rot(t, kw)], y = *(const uint4*)&kb[rot(t + 1, kw)];
                        Bm[0][i] = __byte_perm(x.x, y.x, sel);
                        Bm[1][i] = __byte_perm(x.y, y.y, sel);
                        Bm[2][i] = __byte_perm(x.z, y.z, sel);
                        Bm[3][i] = __byte_perm(x.w, y.w, sel);
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) S[4 * bp + e][i] *= Dc;
                        pmma<P>(S[4 * bp + e], A, Bm[e]);
                    }
                }
"""),
    ("out[(n * 8 + tid * 2 + (i & 1)) * D + (i >> 1) * 8] = S[n][i];",
     "out[(((n >> 2) * 16 + tid * 4 + (n & 3)) * 2 + (i & 1)) * D + (i >> 1) * 8] = S[n][i];"),
]
THREE_TILES = [                                        # after WIDE_GRAM; t < 8 with s >= 8 is never used, so its tiles are left out
    ("""if (live && hw < 4) {
                const int j = hw & 1;
                const u32* kb = (const u32*)sk[r1];
                const u32* ab = hw < 2 ? kb : (const u32*)sq[r1];
""", """if (live && hw < 3) {                            // rows 0-7 | 8-15 of A: K | K, K 8-15 | Q 8-15, Q | Q
                const int j = hw == 1;
                const u32* kb = (const u32*)sk[r1];
                const u32 *lo = hw == 2 ? (const u32*)sq[r1] : kb, *up = hw ? (const u32*)sq[r1] : kb;
"""),
    ("a0 = *(const uint4*)&ab[rot(g, bp * 16 + tid * 4)], a1 = *(const uint4*)&ab[rot(g + 8, bp * 16 + tid * 4)];",
     "a0 = *(const uint4*)&lo[rot(j * 8 + g, bp * 16 + tid * 4)], a1 = *(const uint4*)&up[rot(8 + g, bp * 16 + tid * 4)];"),
    ("""                float* G = (float*)(hw < 2 ? kk : qk);
#pragma unroll
                for (int i = 0; i < 4; ++i) G[(j * 8 + tid * 2 + (i & 1)) * PT + g + (i >> 1) * 8] = C[i] + C2[i];
""", """                float *G0 = (float*)(hw == 2 ? qk : kk), *G1 = (float*)(hw ? qk : kk);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int s = j * 8 + tid * 2 + i;
                    G0[s * PT + j * 8 + g] = C[i] + C2[i];
                    G1[s * PT + 8 + g] = C[2 + i] + C2[2 + i];
                }
"""),
]
EARLY_AB = [                                           # a and b travel one chunk ahead of q, k and v: nothing waits for them
    ("    for (int ch = -2; ch < nc; ++ch) {\n", """    u32 la = 0, lb = 0;                                                       // raw a, b of chunk ch + 2
    if (helper && hw == 3 && lane < PT && lane < T) {
        la = pa[(size_t)lane * as];
        lb = pb[(size_t)lane * as];
    }
    for (int ch = -2; ch < nc; ++ch) {
"""),
    ("            u32 la = 0, lb = 0;\n            const uint4 zero", "            const uint4 zero"),
    ("""            const bool lin = hw == 3 && l0 + lane < T && lane < PT;
            if (lin) {
                la = pa[(size_t)(l0 + lane) * as];
                lb = pb[(size_t)(l0 + lane) * as];
            }
""", """@AB@                if (lane < PT && l0 + PT + lane < T) {
                    la = pa[(size_t)(l0 + PT + lane) * as];
                    lb = pb[(size_t)(l0 + PT + lane) * as];
                }
            }
"""),
]
_AB = """            if (hw == 3) {                                   // padding tokens: no decay, no update
                const float av = fmt ? load1<1>((u16)la) : load1<0>((u16)la), bv = fmt ? load1<1>((u16)lb) : load1<0>((u16)lb);
                float pre = lin ? -expf(A_log[h]) * softplus(av + dt[h]) : 0.f, tot = pre;
#pragma unroll
                for (int off = 1; off < PT; off <<= 1) {     // prefix sum over the tokens
                    const float x = __shfl_xor_sync(0xffffffffu, tot, off);
                    if (lane & off) pre += x;
                    tot += x;
                }
                if (lane < PT) {
                    sg[p0][lane] = pre;
                    sb[p0][lane] = lin ? sigmoid(bv) : 0.f;
                }
            }
"""
EARLY_AB.insert(0, (_AB, ""))
EARLY_AB[-1] = (EARLY_AB[-1][0], EARLY_AB[-1][1].replace("@AB@", _AB[:-len("            }\n")].replace(
    "                const float av", "                const bool lin = lane < PT && l0 + lane < T;\n                const float av", 1)))
SPREAD = [                                             # warps 0, 4, 8 share a scheduler: give the second half of L, Qd to others
    ("hw == PH - 4) {\n                // lanes", "hw == PH - 1) {\n                // lanes"),
    ("if (live && (hw & 3) == 0) {", "const int role = hw < 4 ? hw : (hw + 2) & 3;\n            if (live && role == 0) {"),
    ("if (live && (hw & 3) == 1) {", "if (live && role == 1) {"),
]
NEW = {"block inverse": INVERSE, "wide gram": WIDE_GRAM, "wide state": WIDE_STATE, "wide both": WIDE_GRAM + WIDE_STATE,
       "all three": INVERSE + WIDE_GRAM + WIDE_STATE}
A3 = NEW["all three"]
NEW.update({"three tiles": A3 + THREE_TILES, "early a, b": A3 + EARLY_AB, "spread": A3 + SPREAD, "tiles, a, b": A3 + THREE_TILES + EARLY_AB,
            "all six": A3 + THREE_TILES + EARLY_AB + SPREAD})
T3 = A3 + THREE_TILES                                  # the submission since 345a5f5; the next ones build on it
CONSTS = [                                             # decay rate and offset of the head are read and computed once
    ("    const bool helper = w >= VT;\n", "    const bool helper = w >= VT;\n    const float rate = helper ? -expf(A_log[h]) : 0.f, dth = helper ? dt[h] : 0.f;\n"),
    ("-expf(A_log[h]) * softplus(av + dt[h])", "rate * softplus(av + dth)"),
]
SCALARS = [("if (live && hw == 2 && lane < PT) {", "if (live && hw == PH - 2 && lane < PT) {")]      # 8 helpers: warp 6, which has no tile
CHAINS = [                                             # four chains of two multiplies
    ("C2[4] = {0.f, 0.f, 0.f, 0.f};     // two shorter chains",
     "C2[4] = {0.f, 0.f, 0.f, 0.f}, C3[4] = {0.f, 0.f, 0.f, 0.f}, C4[4] = {0.f, 0.f, 0.f, 0.f};"),
    ("                    pmma<P>(C, A0, B0);\n                    pmma<P>(C2, A1, B1);\n",
     "                    pmma<P>(bp & 1 ? C3 : C, A0, B0);\n                    pmma<P>(bp & 1 ? C4 : C2, A1, B1);\n"),
    ("G0[s * PT + j * 8 + g] = C[i] + C2[i];", "G0[s * PT + j * 8 + g] = (C[i] + C2[i]) + (C3[i] + C4[i]);"),
    ("G1[s * PT + 8 + g] = C[2 + i] + C2[2 + i];", "G1[s * PT + 8 + g] = (C[2 + i] + C2[2 + i]) + (C3[2 + i] + C4[2 + i]);"),
]
SPLIT = [                                              # 8 helpers: each tile on two warps, half the dimensions each
    ("__shared__ float4 kk[PT][4], qk[PT][4];", "__shared__ float4 kk[PH / 4 * PT][4], qk[PH / 4 * PT][4];"),
    ("if (live && hw < 3) {", "if (live && (hw & 3) < 3) {"),
    ("const int j = hw == 1;", "const int tl = hw & 3, half = hw >> 2, j = tl == 1;"),
    ("*lo = hw == 2 ? (const u32*)sq[r1] : kb, *up = hw ? (const u32*)sq[r1] : kb;", "*lo = tl == 2 ? (const u32*)sq[r1] : kb, *up = tl ? (const u32*)sq[r1] : kb;"),
    ("for (int bp = 0; bp < 4; ++bp) {             // any", "for (int bq = 0; bq < 16 / PH; ++bq) {\n                    const int bp = bq + half * 2;      // any"),
    ("*G0 = (float*)(hw == 2 ? qk : kk), *G1 = (float*)(hw ? qk : kk);", "*G0 = (float*)(tl == 2 ? qk : kk) + half * 256, *G1 = (float*)(tl ? qk : kk) + half * 256;"),
    ("K1[t * 17] + L2_EPS), gt", "both(K1, t * 17) + L2_EPS), gt"),
    ("* K1[s * PT + t] : 0.f;", "* both(K1, s * PT + t) : 0.f;"),
    ("* ((const float*)qk)[s * PT + t] : 0.f);", "* both((const float*)qk, s * PT + t) : 0.f);"),
    ("rsqrtf(((const float*)kk)[t * 17] + L2_EPS)", "rsqrtf(both((const float*)kk, t * 17) + L2_EPS)"),
    ("    const bool helper = w >= VT;\n", "    const bool helper = w >= VT;\n    auto both = [](const float* m, int i) { return PH == 8 ? m[i] + m[i + 256] : m[i]; };\n"),
]
INV_LAST = [("hw == PH - 4) {\n                // lanes", "hw == PH - 1) {\n                // lanes")]
MORE = {"three tiles": T3, "constants": T3 + CONSTS, "scalars on 6": T3 + SCALARS, "four chains": T3 + CHAINS, "split gram": T3 + SPLIT,
        "split, inverse last": T3 + SPLIT + INV_LAST, "constants, scalars": T3 + CONSTS + SCALARS,
        "constants, scalars, chains": T3 + CONSTS + SCALARS + CHAINS,
        "constants, scalars, split": T3 + CONSTS + SCALARS + SPLIT, "constants, scalars, split, last": T3 + CONSTS + SCALARS + SPLIT + INV_LAST}


def apply(src, edits):
    """src with its single-pass kernel replaced by the old one (gdn_pipe_old.cu) plus the edits."""
    at = src.index("// ===== single-pass gdn_prefill")
    end = src.find("// ===== int8-weight GEMM on fp16", at)
    s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn_pipe_old.cu"), encoding="utf8").read()
    for a, b in edits:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    return src[:at] + s + (src[end:] if end >= 0 else "")
