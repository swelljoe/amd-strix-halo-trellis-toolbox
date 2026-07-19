# TRELLIS.2 toolbox for AMD Strix Halo (gfx1151)

A [toolbox](https://containertoolbx.org/) container that runs
[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) image-to-3D generation on an
AMD Ryzen AI MAX+ 395 (Radeon 8060S, gfx1151) under ROCm — without touching or
depending on the host's ROCm installation.

Built against the [`rocm` branch fork](https://github.com/Cardboard-box-a/TRELLIS.2_rocm)
that ports TRELLIS.2's CUDA extensions to HIP.

![A screenshot of the demo app showing an old stone building converted to 3D glb](/static/demo-app-screenshot.png)

## Quick start

```sh
./create-toolbox.sh          # builds the image, creates the toolbox
toolbox enter trellis2
cd ~/src/TRELLIS.2_rocm && python app.py
```

The first run downloads the 4B model from HuggingFace into the host-mounted
cache, so it survives image rebuilds.

### One-time HuggingFace prerequisite

TRELLIS.2 uses DINOv3 as its image conditioner, and
[`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
is a **manually gated** repo. You must request access on that page and be
approved, then be logged in (`hf auth login`). Without it the pipeline fails at
`Trellis2ImageTo3DPipeline.from_pretrained` with a 403 `GatedRepoError`.

Note that `HfApi().model_info()` returns successfully for this repo even
*without* access — the metadata is public and only file downloads are gated, so
that is not a valid way to check. Test with an actual fetch:

```sh
python -c "from huggingface_hub import hf_hub_download as d; \
  print(d('facebook/dinov3-vitl16-pretrain-lvd1689m','config.json'))"
```

The token lives in the bind-mounted HF cache, so logging in on the host or in
the toolbox works either way.

Overrides: `TRELLIS_SRC` (default `~/src/TRELLIS.2_rocm`), `HF_CACHE`
(default `~/.cache/huggingface`), `NAME`, `IMAGE`, `SKIP_BUILD=1`.

## Design

The TRELLIS source is **not** baked into the image — it is bind-mounted, so you
can edit the fork and re-run without rebuilding. The image carries only the
dependency stack and the compiled extensions.

### Why system ROCm rather than TheRock

The obvious choice on Strix Halo is AMD's TheRock nightly wheels, since gfx1151
is not in ROCm's official support matrix. That turns out to be the wrong call
here:

| | torch version | ROCm | gfx1151 kernels |
|---|---|---|---|
| `download.pytorch.org/whl/rocm7.2` | 2.12.0 / 2.13.0 | 7.2 | yes |
| `rocm.nightlies.amd.com/v2/gfx1151` | 2.9.1 | 7.13/7.14 | yes |

The official ROCm 7.2 wheels have included `gfx1151` in `PYTORCH_ROCM_ARCH` for
several releases, and they ship a *newer* torch than TheRock's gfx1151 index —
which also matches the `torch==2.12.0+rocm7.2` pin in the fork's
`conda-env.yaml`. So the image uses official wheels, and installs system ROCm
7.2.4 from `repo.radeon.com` purely as the **build toolchain** for the native
extensions, version-matched to what those wheels were compiled against.

The Dockerfile asserts `gfx1151 ∈ torch.cuda.get_arch_list()` right after
installing torch, so a wheel regression fails the build immediately rather than
after five extension compiles.

### Native extensions

All five build ahead-of-time, so `podman build` needs no GPU passthrough. But
CuMesh, FlexGEMM and o-voxel default `GPU_ARCHS` to `native`, which would
misdetect in a GPU-less build container — hence the explicit pins.

| Extension | Arch variable | Needed for |
|---|---|---|
| FlexGEMM-rocm | `GPU_ARCHS` | sparse conv (default backend) + `Mesh` grid_sample |
| o-voxel | `GPU_ARCHS` | GLB export, FlexiDualGrid VAE decode |
| CuMesh | `GPU_ARCHS` | `Mesh.simplify()` / `fill_holes()` |
| nvdiffrast-hip | `PYTORCH_ROCM_ARCH` | `app.py` preview rendering |
| nvdiffrec (renderutils) | `PYTORCH_ROCM_ARCH` | `app.py` HDRI shaded modes |

`example.py` as committed needs only the first three; `app.py` needs all five.

Two upstream quirks the Dockerfile works around:

* **CuMesh** defaults `ROCM_PATH` to `/opt/rocm/core-7.11` and passes it as
  `--hip-path` (`setup.py:64`). That path does not exist here, so `ROCM_PATH`
  is set explicitly.
* **flash-attn** `v2.7.3-cktile` asserts on a CDNA-only arch allowlist
  (`gfx90a/940/941/942`), so its CK backend cannot build for gfx1151 — nor, for
  what it's worth, for the `gfx1201` the fork's `setup.sh` passes.

### Attention backend

`ATTN_BACKEND` defaults to **`sdpa`**, not flash-attn. The CK-tile backend is
unbuildable on gfx1151 (above); the Triton backend is installed and can be
selected with `ATTN_BACKEND=flash_attn`, but keep
`FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=FALSE` — gfx1151 matches neither
`is_cdna()` nor `is_rdna()` in `flash_attn_triton_amd/utils.py`, so autotuning
raises `Unknown Device Type`.

Note that `trellis2/modules/sparse/attention/windowed_attn.py` has no `sdpa`
branch and would raise `UnboundLocalError` rather than a clean error. This does
not affect image-to-3D — every model it builds uses `attn_mode='full'` — but it
means sdpa is not a universal fallback for the texturing or training paths.

### Memory

This machine reports 512 MB dedicated VRAM and ~124 GB GTT, so the GPU pages
host memory; `HSA_XNACK=1` is exported for that. Watch out for `app.py:18`:

```python
torch.cuda.set_per_process_memory_fraction(0.90)
```

That fraction is computed against what HIP reports as total device memory. If
that resolves to the 512 MB carve-out rather than GTT, the 4B model cannot
allocate and the line needs patching or removing.

There is deliberately **no** `HSA_OVERRIDE_GFX_VERSION`. Both the ROCm 7.2.4
packages and the torch wheels ship real gfx1151 code objects, so the override
commonly copy-pasted for Strix Halo is unnecessary (11.5.1 maps back to gfx1151
anyway) and would only mask a genuine arch mismatch.
