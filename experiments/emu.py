"""Compiles a .cu file against emu.h with g++ and loads it, so CUDA kernels can be tested on the CPU (Windows, MSYS2 g++)."""
import ctypes
import hashlib
import os
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def _launches(src):
    """kernel<<<grid, block, shared, stream>>>(args)  ->  emu_launch(grid, block, shared, [&] { kernel(args); })"""
    while True:
        m = re.search(r"([A-Za-z_]\w*(?:<[^<>;]*>)?)<<<", src)
        if not m:
            return src
        e = src.index(">>>(", m.end())
        cfg, depth, parts, cur = src[m.end():e], 0, [], ""
        for c in cfg:
            depth += (c in "([") - (c in ")]")
            if c == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += c
        parts.append(cur)
        i, depth = e + 4, 1
        while depth:
            depth += (src[i] == "(") - (src[i] == ")")
            i += 1
        args = src[e + 4:i - 1]
        sh = parts[2] if len(parts) > 2 else "0"
        src = src[:m.start()] + f"emu_launch({parts[0]}, {parts[1]}, {sh}, [&] {{ {m.group(1)}({args}); }})" + src[i:]


def build(*files, flags=()):
    src = "\n".join(open(f, encoding="utf8").read() for f in files)
    src = re.sub(r"#include <cuda\w*\.h>", "", src)
    src = re.sub(r"extern __shared__ float (\w+)\[\];", r"float* \1 = (float*)emu_shared;", src)
    src = _launches(src)
    src = src.replace('extern "C" int', 'extern "C" __declspec(dllexport) int')
    src = '#include "emu.h"\n' + src
    key = hashlib.sha256((src + open(os.path.join(HERE, "emu.h")).read() + repr(flags)).encode()).hexdigest()[:12]
    out = os.path.join(tempfile.gettempdir(), f"emu_{key}.dll")
    if not os.path.exists(out):
        cpp = out[:-4] + ".cpp"
        open(cpp, "w", encoding="utf8").write(src)
        r = subprocess.run([r"C:\msys64\ucrt64\bin\g++.exe", "-O2", "-std=c++17", "-mf16c", "-mavx2", "-mfma", "-ffp-contract=off",
                            "-w", "-shared", "-static", "-I", HERE, *flags, "-o", out, cpp], capture_output=True, text=True,
                           env={**os.environ, "PATH": r"C:\msys64\ucrt64\bin;" + os.environ["PATH"]})
        if r.returncode:
            raise RuntimeError(r.stderr[:4000])
    return ctypes.CDLL(out)
