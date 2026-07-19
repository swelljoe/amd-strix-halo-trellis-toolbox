#!/usr/bin/env bash
[ -t 1 ] || return 0
printf '\n\033[1;36mTRELLIS.2 toolbox\033[0m  (gfx1151 / ROCm 7.2.4)\n'
printf '  torch      : %s\n' "$(python -c 'import torch;print(torch.__version__)' 2>/dev/null || echo '?')"
printf '  attention  : %s (sparse: %s)\n' "$ATTN_BACKEND" "$SPARSE_ATTN_BACKEND"
printf '  HF cache   : %s\n' "$HF_HOME"
printf '\n  Run the demo:\n'
printf '    cd ~/src/TRELLIS.2_rocm && python app.py\n\n'
