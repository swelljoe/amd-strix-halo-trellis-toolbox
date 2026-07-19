#!/usr/bin/env bash
# TRELLIS.2 backend selection.

# Attention: flash-attn's CK-tile backend is CDNA-only and cannot build for
# gfx1151, so sdpa is the default. The Triton flash-attn backend is installed
# and can be tried with ATTN_BACKEND=flash_attn, but note that gfx1151 matches
# neither is_cdna() nor is_rdna() in flash_attn_triton_amd/utils.py, so its
# autotuner raises "Unknown Device Type" -- leave AUTOTUNE off.
export ATTN_BACKEND=${ATTN_BACKEND:-sdpa}
export SPARSE_ATTN_BACKEND=${SPARSE_ATTN_BACKEND:-$ATTN_BACKEND}
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE

# Sparse conv backend. flex_gemm is TRELLIS.2's default and is built into this
# image; spconv/torchsparse are not installed.
export SPARSE_CONV_BACKEND=${SPARSE_CONV_BACKEND:-flex_gemm}

# Allocator: expandable segments reduce fragmentation across the multi-stage
# shape -> texture pipeline.
export PYTORCH_HIP_ALLOC_CONF=${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}

# OpenEXR support for the HDRI environment maps app.py loads.
export OPENCV_IO_ENABLE_OPENEXR=1

# Model weights land in the host-mounted cache, so they survive image rebuilds.
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
