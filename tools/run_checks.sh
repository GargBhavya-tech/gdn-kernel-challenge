#!/bin/bash
# Basic check of my_submission on a GPU machine: bash tools/run_checks.sh
# Uses the handout's shapes; tools/l4_eval.py has the scored ones, and modal_l4.py runs the full set of tests on an L4.
# The --force-bf16 runs matter on a T4 only: a GPU with native bf16, such as the L4, uses bf16 by default.
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'native bf16', torch.cuda.is_bf16_supported(including_emulation=False))"
which nvcc || ls /usr/local/cuda/bin/nvcc || { echo "NO NVCC"; exit 1; }
python -c "import huggingface_hub as h; h.snapshot_download('Qwen/Qwen3.5-0.8B')" 2>&1 | tail -1
echo "== batch 1, bf16";  python tools/batch1_audit.py --force-bf16 2>&1 | grep -E 'top1|rror|dtype'
echo "== batch 1, default"; python tools/batch1_audit.py 2>&1 | grep -E 'top1|rror|dtype'
echo "== audit, bf16";    python tools/gpu_audit.py --force-bf16 2>&1 | grep -E 'FAIL|all odd|history|all checks|build|rror'
echo "== audit, default"; python tools/gpu_audit.py 2>&1 | grep -E 'FAIL|all odd|history|all checks|build|rror'
echo "== evaluate";       python evaluate.py my_submission 2>&1 | grep -E 'e2e|correct|FAIL|rror|x$'
echo CHECKSDONE
