# TRELLIS.2 toolbox for AMD Strix Halo (gfx1151 / Ryzen AI MAX+ 395).
#
# Design notes:
#   * System ROCm 7.2.4 from repo.radeon.com supplies the *build* toolchain
#     (hipcc, hipcub, rocprim). It is version-matched to what the official
#     PyTorch rocm7.2 wheels were compiled against.
#   * torch itself ships its own ROCm runtime inside the wheel, so at runtime
#     the system ROCm is largely unused -- it exists so the five native
#     extensions can be compiled.
#   * The official rocm7.2 wheels already include gfx1151 in PYTORCH_ROCM_ARCH,
#     so no TheRock nightly is needed (TheRock's gfx1151 index is pinned to the
#     older torch 2.9.1).
#   * TRELLIS source is NOT baked in -- bind-mount it via the toolbox.

FROM registry.fedoraproject.org/fedora:43

ARG PYTHON=python3.12
ARG GPU_ARCH=gfx1151

# --- ROCm 7.2.4 repo ---------------------------------------------------------
RUN <<'EOF'
tee /etc/yum.repos.d/rocm.repo <<REPO
[ROCm-7.2.4]
name=ROCm7.2.4
baseurl=https://repo.radeon.com/rocm/rhel10/7.2.4/main
enabled=1
priority=50
gpgcheck=1
gpgkey=https://repo.radeon.com/rocm/rocm.gpg.key
REPO
EOF

# --- Build toolchain + ROCm dev packages ------------------------------------
# hipcub/rocprim are required by CuMesh (DeviceRadixSort) and o-voxel.
# NB: do not add --exclude='*-doc*' here. It filters out tesseract-tessdata-doc,
# which transitively makes ffmpeg-free uninstallable. --nodocs is enough.
RUN dnf -y --nodocs --setopt=install_weak_deps=False \
      --exclude='*samples*' \
      install \
      ${PYTHON} ${PYTHON}-devel \
      gcc gcc-c++ make cmake ninja-build git-core patch rsync \
      libatomic libstdc++ libgcc libgomp libdrm-devel \
      ffmpeg-free mesa-libGL libglvnd-glx libXi libXrandr libXinerama libXcursor \
      bash ca-certificates curl vim sudo procps-ng \
      rocm-llvm rocm-device-libs rocm-core hip-runtime-amd hip-devel \
      rocblas rocblas-devel hipblas hipblas-devel \
      hipcub-devel rocprim-devel rocthrust-devel \
      rocminfo radeontop \
 && dnf clean all && rm -rf /var/cache/dnf/*

# CuMesh's setup.py defaults ROCM_PATH to a nonexistent /opt/rocm/core-7.11 and
# passes it as --hip-path, so ROCM_PATH must be set explicitly for the build.
ENV ROCM_PATH=/opt/rocm \
    HIP_PATH=/opt/rocm \
    HIP_PLATFORM=amd \
    PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH

# --- Python venv -------------------------------------------------------------
RUN ${PYTHON} -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH \
    PIP_NO_CACHE_DIR=1
RUN python -m pip install --upgrade pip "setuptools<71" wheel

# --- PyTorch (ROCm 7.2, includes gfx1151) ------------------------------------
# Large layer (~6GB wheel); kept early and standalone so it caches across rebuilds.
RUN python -m pip install \
      --index-url https://download.pytorch.org/whl/rocm7.2 \
      torch==2.12.0 torchvision==0.27.0

# Fail the build immediately if this image's torch cannot target this GPU,
# rather than discovering it after the extensions have been compiled.
# NB: use _cuda_getArchFlags(), not torch.cuda.get_arch_list(). The latter
# returns [] when torch.cuda.is_available() is False, which it always is during
# a build (no /dev/kfd), so it would report a false negative. _cuda_getArchFlags
# reads the arch list baked into the wheel and needs no GPU.
ARG GPU_ARCH
RUN python - "$GPU_ARCH" <<'PY'
import sys, torch
want = sys.argv[1]
archs = (torch._C._cuda_getArchFlags() or "").split()
print("torch", torch.__version__, "hip", torch.version.hip)
print("wheel arch list:", archs)
if want not in archs:
    sys.exit(f"FATAL: torch wheel lacks {want}; has {archs}")
print(f"OK: {want} present in wheel")
PY

# --- Python dependencies -----------------------------------------------------
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

# --- Native GPU extensions ---------------------------------------------------
# CuMesh / FlexGEMM / o-voxel read GPU_ARCHS (default "native", which would
# misdetect in a GPU-less build container). nvdiffrast-hip / nvdiffrec pass no
# arch flags and inherit PyTorch's PYTORCH_ROCM_ARCH. All five build AOT, so no
# GPU passthrough is needed at build time.
ENV GPU_ARCHS=${GPU_ARCH} \
    PYTORCH_ROCM_ARCH=${GPU_ARCH}

# Headers pulled in transitively by torch's C++ extension API rather than by the
# extensions themselves: torch/include/ATen/hip/HIPContextLight.h includes
# hipsparse/hipsparse.h, and the surrounding ATen headers reach the rest. torch
# bundles these libraries' runtime .so files, so only the headers are missing.
RUN dnf -y --nodocs --setopt=install_weak_deps=False --exclude='*samples*' install \
      hipsparse-devel rocsparse-devel hipblaslt-devel \
      hipsolver-devel rocsolver-devel hipfft-devel rocfft-devel \
      hiprand-devel rocrand-devel miopen-hip-devel rccl-devel \
 && dnf clean all && rm -rf /var/cache/dnf/*

WORKDIR /opt/extensions

RUN git clone --recursive https://github.com/Cardboard-box-a/FlexGEMM-rocm.git FlexGEMM \
 && python -m pip install ./FlexGEMM --no-build-isolation

RUN git clone --recursive https://github.com/Cardboard-box-a/o-voxel.git o-voxel \
 && python -m pip install ./o-voxel --no-build-isolation

RUN git clone --recursive https://github.com/Cardboard-box-a/CuMesh.git CuMesh \
 && python -m pip install ./CuMesh --no-build-isolation

RUN git clone --recursive https://github.com/Cardboard-box-a/nvdiffrast-hip.git nvdiffrast-hip \
 && python -m pip install ./nvdiffrast-hip --no-build-isolation

RUN git clone --recursive -b renderutils https://github.com/Cardboard-box-a/nvdiffrec.git nvdiffrec \
 && python -m pip install ./nvdiffrec --no-build-isolation

# flash-attn: the CK-tile backend is CDNA-only (its setup.py asserts on an
# allowlist of gfx90a/940/941/942), so it cannot build for gfx1151 at all.
# The Triton backend is pure-Python and installs without compilation. It is
# available but NOT the default -- see 02-trellis-envs.sh.
ENV FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
RUN git clone https://github.com/ROCm/flash-attention.git flash-attention \
 && cd flash-attention && git checkout -q tags/v2.7.3-cktile \
 && python -m pip install . --no-build-isolation \
 || echo "WARNING: flash-attn install failed; ATTN_BACKEND=sdpa remains the default"

# --- Shell environment -------------------------------------------------------
COPY scripts/00-venv.sh          /etc/profile.d/00-venv.sh
COPY scripts/01-rocm-envs.sh     /etc/profile.d/01-rocm-envs.sh
COPY scripts/02-trellis-envs.sh  /etc/profile.d/02-trellis-envs.sh
COPY scripts/99-toolbox-banner.sh /etc/profile.d/99-toolbox-banner.sh
COPY scripts/zz-venv-last.sh     /etc/profile.d/zz-venv-last.sh
RUN chmod 0644 /etc/profile.d/*.sh \
 && printf 'ulimit -S -c 0\n' > /etc/profile.d/90-nocoredump.sh \
 && chmod 0644 /etc/profile.d/90-nocoredump.sh

RUN chmod -R a+rwX /opt/venv \
 && find /opt/venv -type d -name __pycache__ -prune -exec rm -rf {} + \
 && python -m pip cache purge || true

WORKDIR /opt
CMD ["/bin/bash"]
