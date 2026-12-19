#!/usr/bin/env python3
"""Builds dist/my_submission.zip: the submission without caches, build files and score reports. Checks what the rules ask
for first. Run from the project root after a full evaluation."""
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUB = ROOT / "my_submission"
KERNELS = ["conv1d_prefill", "conv1d_decode", "gdn_prefill", "gdn_decode", "gated_rmsnorm"]
FILES = ["README.md", "solution.py", "gdn_lib.py", "gdn_backbone.py", "gdn_quant.py", "gdn_kernels.cu"]
FILES += [f"docs/{n}.pdf" for n in KERNELS + ["backbone"]]

missing = [f for f in FILES if not (SUB / f).is_file()]
if missing:
    sys.exit(f"missing: {missing}")
solution = (SUB / "solution.py").read_text(encoding="utf8")
missing = [k for k in KERNELS if f"def {k}(" not in solution]
if missing or "Backbone" not in solution:
    sys.exit(f"solution.py: missing {missing or 'Backbone'}")
try:
    import pymupdf
    for n in KERNELS + ["backbone"]:
        with pymupdf.open(SUB / f"docs/{n}.pdf") as d:
            if len(d) != 1:
                sys.exit(f"docs/{n}.pdf has {len(d)} pages, the limit is 1")
except ImportError:
    print("pymupdf is not installed: PDF page counts not checked")
out = ROOT / "dist" / "my_submission.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(SUB / f, f"my_submission/{f}")
print(f"{out}: {len(FILES)} files, {out.stat().st_size / 1024:.0f} KB")
