#!/bin/bash
# Historical (written 1 December, for a T4): compares main with the gpu-pending branch. For the current code use modal_l4.py.
# Two copies of the project: $1 = main branch, $2 = gpu-pending branch.
A=$(realpath "$1"); B=$(realpath "$2")
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'native bf16', torch.cuda.is_bf16_supported(including_emulation=False))"
which nvcc || ls /usr/local/cuda/bin/nvcc || { echo "NO NVCC"; exit 1; }
python -c "import huggingface_hub as h; h.snapshot_download('Qwen/Qwen3.5-0.8B')" 2>&1 | tail -1
F='FAIL|all odd|history|all checks|build|rror'
cd "$B"; echo "== pending: audit";      python tools/gpu_audit.py 2>&1 | grep -E "$F"
echo "== pending: audit, bf16";          python tools/gpu_audit.py --force-bf16 2>&1 | grep -E "$F"
cd "$A"; echo "== main: batch 1, bf16";  python "$B/tools/batch1_audit.py" --force-bf16 2>&1 | grep -E 'top1|rror|dtype'
echo "== main: batch 1, default";        python "$B/tools/batch1_audit.py" 2>&1 | grep -E 'top1|rror|dtype'
for r in 1 2; do for d in "$A" "$B"; do cd "$d"; echo "== e2e $(basename $d)"; python evaluate.py my_submission --e2e-only 2>&1 | grep -E 'e2e|end-to|FAIL|rror'; done; done
cd "$B"; echo "== tensor-core prefill";  python tools/bench_tc.py 2>&1 | grep -v Warning
cd "$A"; echo "== main: kernels";        python evaluate.py my_submission --kernels-only 2>&1 | grep -E '\[|x$|rror'
echo NEXTDONE
