"""Plain int8 rounding with a searched scale: per group of 64 weights, the best of nine by squared error. Same format as the
submission. It does not help (REPORT.md 0p); the submission uses GPTQ, see my_submission/gdn_quant.py."""
import torch

from gdn_quant import BF16, _pack


def all_mse(bb):
    out = {}
    for w, oi in [(L[k], k == "out") for L in bb.layers for k in ("proj", "mlp", "down", "out")] + [(bb.embed, False)]:
        qs, ss = [], []
        for x in (w if oi else w.t()).split(8192):
            x, best = x.float().view(x.shape[0], -1, 64), None
            for f in torch.linspace(0.85, 1.0, 9).tolist():
                s = (x.abs().amax(-1) / 127 * f).to(BF16).float()
                e = ((x / s.clamp(min=1e-30)[..., None]).round().clamp(-127, 127) * s[..., None] - x).square().sum(-1)
                best, err = (s, e) if best is None else (torch.where(e < err, s, best), torch.minimum(e, err))
            qs.append((x / best.clamp(min=1e-30)[..., None]).round().clamp(-127, 127).flatten(1).to(torch.int8))
            ss.append(best)
        out[id(w)] = _pack(torch.cat(qs), torch.cat(ss), 8)
    return out
