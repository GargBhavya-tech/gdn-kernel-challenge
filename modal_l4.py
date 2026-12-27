"""Every test of my_submission on an L4 (the scoring GPU) through Modal, in one container, so paid GPU time goes to tests only.

    modal run modal_l4.py --prep-only                 # CPU only, no GPU: model weights, tokenizer and WikiText into a Volume
    modal run modal_l4.py                             # the default steps on an L4 (about 25 minutes, about $0.35)
    modal run modal_l4.py --steps kernels,e2e         # only some steps
    modal run modal_l4.py --fetch                     # copy the logs of the last GPU run here (if the run was cut off)

Logs land in notes/results/l4/ (and on the Volume, step by step, so a cut-off run keeps what finished).
Based on modal_eval.py from GDN_GPU_and_Scoring.pdf: same image, same Volume name.
"""
import datetime
import pathlib

import modal

HERE = pathlib.Path(__file__).parent
IGNORE = ["**/.git", "**/.git/**", "**/__pycache__", "**/.build", "**/score*.json", "*.bundle", "*.tar.xz", "notes/results/l4/**"]
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")  # includes nvcc
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub", "datasets", "tokenizers<1")
    .env({"HF_HOME": "/models/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(HERE, "/root/handout", ignore=IGNORE)
)
weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)
app = modal.App("gdn-l4", image=image)

# name: (shell command run in /root/handout, time limit in seconds). Estimates are for an L4.
STEPS = {
    "env": ("nvidia-smi; nvcc --version | tail -2; python -c \"import torch; print('torch', torch.__version__, torch.version.cuda,"
            " torch.cuda.get_device_name(0), torch.cuda.get_device_capability(), 'native bf16',"
            " torch.cuda.is_bf16_supported(including_emulation=False))\"", 120),
    # compile the kernels for the L4 (CUDA 13); if this fails, the run stops here instead of failing every step
    "build": ("python -c \"import sys; sys.path[:0] = ['.', 'my_submission']; import gdn_lib; print('build ok')\"", 300),
    # the five kernels at the scored shapes: correctness checks and times (~3 min)
    "kernels": ("python tools/l4_eval.py my_submission --kernels-only --quick --out /tmp/kernels.json", 1200),
    # the backbone: development-set correctness, then the five scored scenarios against the baseline (~6 min)
    "e2e": ("python tools/l4_eval.py my_submission --e2e-only --quick --out /tmp/e2e.json", 1800),
    # odd shapes, history independence, memory release, global state (~4 min)
    "audit": ("python tools/gpu_audit.py", 1200),
    # decode 32 steps timed as scored, per matmul choice, and profiles of all five scenarios (~4 min)
    "sweep": ("python tools/l4_sweep.py", 1200),
    # top-1 at batch 1 on WikiText: the int8 path, now in real bf16 (~4 min)
    "b1": ("python tools/batch1_audit.py", 1200),
    # every gdn_prefill kernel: correct or not, and time per shape (~3 min)
    "pipe": ("python tools/bench_pipe.py", 1200),
    # not in the default list
    "acc": ("python tools/acc_tc8.py", 1200),                                        # int8 decode against cuBLAS, batches 8 to 64
    "probe": ("python tools/probe_ideas.py speed", 900),                              # speed limits: memory, slices, FP8
    "probe_acc": ("python tools/probe_ideas.py prefill decode", 1500),                # accuracy with simulated number formats
    "tune8": ("python tools/tune_gemm8tc.py", 1200),                                   # int8 decode matmul, build variants
    "archs": ("for a in 75 80 86 89 90; do nvcc -O3 -std=c++17 -arch=sm_$a -shared -Xcompiler -fPIC -o /tmp/k$a.so"
              " my_submission/gdn_kernels.cu 2>/tmp/e$a && echo sm_$a compiles || { echo sm_$a FAILED; cat /tmp/e$a; } & done; wait", 900),
    "gemm88": ("python tools/bench_gemm88.py", 900),                                  # rejected int8 x int8 prefill matmul
    "ab": ("python tools/ab_l4.py ab_old my_submission", 1800),                       # scored scenarios, old against new folder
    "ab_prev": ("python tools/ab_l4.py ab_prev my_submission", 1800),
    "same": ("python tools/same_output.py ab_prev ab_prev my_submission", 1200),     # bit-identical logits?
    "hard": ("python tools/hard_acc.py", 2400),                                       # hard accuracy test, cost of each approximation
    "hard_quick": ("python tools/hard_acc.py --quick", 1500),
    "hard_quant": ("python tools/hard_acc.py --quant", 2400),                         # ways to choose the int8 weights
    "time3": ("python tools/time_steps.py decode prefill", 1500),                    # head rechecks; prefill settings under constant load
    "hard_own": ("python tools/hard_acc.py --own", 1500),                            # only the submission as it is
    "slices": ("python tools/time_steps.py slices", 900),                            # finer search of the prefill slice sizes
    "next": ("python tools/probe_next.py power strassen", 900),                       # speed probes: power cap, Strassen
    "next_fp8": ("python tools/probe_next.py fp8", 1200),                             # FP8 prefill, layer by layer (simulated)
    "power": ("python tools/probe_power.py", 900),                                   # weights that switch fewer bits, under the power cap
    "state": ("python tools/tune_state.py ab_old", 900),                             # decode layer: fp16 against 10-bit state
    "long": ("python tools/gpu_audit.py --hard --base-rows 8", 1500),                 # 64 x 4096 + 256 decode steps against the base model
    "long_old": ("SUBMISSION=ab_old python tools/gpu_audit.py --hard --base-rows 8", 1500),
    "hard_old": ("SUBMISSION=ab_old python tools/hard_acc.py --own", 1500),          # hard_own for the folder ab_old
    "head": ("python tools/probe_head.py", 900),                                     # two-step LM head at batch 64: speed, candidates, KL
    "tune_head": ("python tools/tune_head.py", 900),                                 # variants of the int4 scan at batch 64
    "kv": ("python tools/hard_acc.py --kv", 2400),                                   # accuracy with 4 to 6 bits in the key/value cache (simulated)
    "w6": ("python tools/hard_acc.py --w6", 2400),                                   # accuracy with 6-bit layer weights (simulated)
    "kv_time": ("python tools/probe_kv.py", 900),                                    # how much of a batch-64 step the cache reads cost
    "tune": ("python tools/tune_pipe.py", 1200),                                     # what each part of the prefill kernel costs
    "tune_new": ("python tools/tune_pipe.py new", 1200),                             # block inverse and wide loads in that kernel
    "tune_more": ("python tools/tune_pipe.py more", 1200),                           # second round of candidates
    "tune_left": ("python tools/tune_pipe.py left", 1200),                           # what still costs time after those two
    "full": ("python tools/l4_eval.py my_submission --out /tmp/full.json", 2400),     # without --quick (~8 min)
    "robust": ("python tools/robust.py", 1800),                                       # memory growth, largest case
}
DEFAULT = "env,build,pipe,kernels,e2e,audit,sweep,b1"


@app.function(cpu=4.0, memory=16384, volumes={"/models": weights}, timeout=3600)
def prep() -> str:
    """No GPU: everything the GPU steps would otherwise download."""
    from huggingface_hub import hf_hub_download, snapshot_download

    p = snapshot_download("Qwen/Qwen3.5-0.8B")
    hf_hub_download("Qwen/Qwen3.5-0.8B", "tokenizer.json")
    from datasets import load_dataset
    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    weights.commit()
    size = sum(f.stat().st_size for f in pathlib.Path(p).rglob("*") if f.is_file())
    return f"prep done: model {size / 2**30:.2f} GiB at {p}"


@app.function(gpu="L4", volumes={"/models": weights}, timeout=3600)
def run(steps: str, stamp: str) -> dict:
    import os
    import subprocess
    import threading
    import time

    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3.5-0.8B")                  # already in the Volume after prep: a quick check
    os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"   # no downloads on GPU time
    logdir = pathlib.Path("/models/logs") / stamp
    logdir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in steps.split(","):
        cmd, limit = STEPS[name]
        print(f"\n######## {name}: {cmd}", flush=True)
        t0, lines = time.time(), []
        p = subprocess.Popen(cmd, shell=True, cwd="/root/handout", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        watchdog = threading.Timer(limit, p.kill)            # also ends a step that hangs without printing
        watchdog.start()
        try:
            for line in p.stdout:                           # streamed to the local terminal as it comes
                print(line, end="", flush=True)
                lines.append(line)
            p.wait(timeout=30)
        except Exception as e:
            p.kill()
            lines.append(f"\n[runner error: {e}]\n")
        finally:
            watchdog.cancel()
        if time.time() - t0 >= limit:
            lines.append(f"\n[killed after {limit} s]\n")
        rec = dict(rc=p.returncode, seconds=round(time.time() - t0, 1), log="".join(lines))
        js = pathlib.Path(f"/tmp/{name}.json")
        if js.exists():
            rec["json"] = js.read_text()
        print(f"######## {name}: exit {rec['rc']} after {rec['seconds']} s", flush=True)
        (logdir / f"{name}.log").write_text(rec["log"])
        if "json" in rec:
            (logdir / f"{name}.json").write_text(rec["json"])
        weights.commit()                                    # finished steps survive a cut-off run
        out[name] = rec
        if name == "build" and rec["rc"] != 0:
            print("######## build failed: stopping, the other steps need the kernels", flush=True)
            break
    return out


@app.function(volumes={"/models": weights})
def fetch_logs() -> dict:
    runs = sorted(pathlib.Path("/models/logs").glob("*"))
    if not runs:
        return {}
    return {"stamp": runs[-1].name, **{f.name: f.read_text() for f in runs[-1].iterdir()}}


def _save(stamp, files):
    d = HERE / "notes" / "results" / "l4"
    d.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (d / f"{stamp}_{name}").write_text(text, encoding="utf-8")
    print(f"\nsaved {len(files)} files to {d}")


@app.local_entrypoint()
def main(steps: str = DEFAULT, prep_only: bool = False, fetch: bool = False, skip_prep: bool = False):
    if fetch:
        r = fetch_logs.remote()
        stamp = r.pop("stamp", "none")
        return _save(stamp, r)
    unknown = [s for s in steps.split(",") if s not in STEPS]
    if unknown:
        raise SystemExit(f"unknown steps {unknown}; choose from {list(STEPS)}")
    if not skip_prep:
        print(prep.remote())
    if prep_only:
        return
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    r = run.remote(steps, stamp)
    files = {}
    for name, rec in r.items():
        files[f"{name}.log"] = rec["log"]
        if "json" in rec:
            files[f"{name}.json"] = rec["json"]
    _save(stamp, files)
    print("\n" + "\n".join(f"{n:<8} exit {rec['rc']}  {rec['seconds']:7.1f} s" for n, rec in r.items()))
    print("total GPU-step time", round(sum(rec["seconds"] for rec in r.values()) / 60, 1), "min")
