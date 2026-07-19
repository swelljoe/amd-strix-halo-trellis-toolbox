#!/usr/bin/env bash
# ROCm runtime tuning for gfx1151 (Strix Halo).

export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm
export HIP_PLATFORM=amd

# NOTE: deliberately no HSA_OVERRIDE_GFX_VERSION. Both the ROCm 7.2.4 packages
# and the official rocm7.2 torch wheels ship real gfx1151 code objects, so the
# override commonly copy-pasted for Strix Halo is unnecessary here (11.5.1 just
# maps back to gfx1151 anyway) and would only obscure a genuine arch mismatch.

# Unified memory: Strix Halo has a 512MB VRAM carve-out and ~124GB GTT, so the
# GPU must be able to page host memory. app.py sets this too, but exporting it
# here covers example.py and interactive use.
export HSA_XNACK=1

# AOTriton attention kernels list gfx1151 as experimental; opt in explicitly.
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

# hipBLASLt has known gfx1151 gaps and falls back to hipBLAS (ROCm/ROCm#5643).
# Left disabled by default; flip to 1 to benchmark once your ROCm build has the
# gfx1151 hipBLASLt improvements.
export TORCH_BLAS_PREFER_HIPBLASLT=${TORCH_BLAS_PREFER_HIPBLASLT:-0}
