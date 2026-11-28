#!/bin/bash
# One-time setup: fetch the pinned upstream code, apply the RefGAP patches, build the Python environments.
#   bash scripts/setup.sh [code|envs|joyai|all]      (default: all)
# Needs: git, uv (https://docs.astral.sh/uv/), conda (JoyAI env + CUDA 13 compiler for flash-attn), an NVIDIA driver that
# supports CUDA 13 (LoomVideo/Qwen env), gcc. CUDA_ARCHS=80 builds for A100, 90 for H100.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$REFGAP_ROOT"
WHAT=${1:-all}
UV=${UV:-uv}
UVI="$UV pip install --index-strategy unsafe-best-match"

code() {
  git submodule update --init --recursive
  for r in JoyAI-Video-Edit LoomVideo VACE; do
    if git -C third_party/$r apply --check "$REFGAP_ROOT/patches/$r.patch" 2>/dev/null; then
      git -C third_party/$r apply "$REFGAP_ROOT/patches/$r.patch"; echo "[setup] patched $r"
    elif git -C third_party/$r apply --reverse --check "$REFGAP_ROOT/patches/$r.patch" 2>/dev/null; then
      echo "[setup] $r already patched"
    else
      echo "[setup] ERROR: patches/$r.patch does not apply to third_party/$r (is the submodule at refgap_v1?)" >&2; exit 1
    fi
  done
  # LoomVideo and JoyAI read their weights from fixed in-repo paths
  mkdir -p "$REFGAP_MODELS/LoomVideo" "$REFGAP_MODELS/JoyAI"
  ln -sfn "$REFGAP_MODELS/LoomVideo" third_party/LoomVideo/checkpoints
  mkdir -p third_party/JoyAI-Video-Edit/deploy/deps
  ln -sfn "$REFGAP_MODELS/JoyAI" third_party/JoyAI-Video-Edit/deploy/deps/checkpoints
}

mkenv() {  # name python-version requirements-file
  local v=$REFGAP_VENVS/$1
  [ -x $v/bin/python ] || $UV venv --python "$2" "$v"
  VIRTUAL_ENV=$v $UVI -r "$3"
}

envs() {
  # FLUX.2-klein, FLUX.2-klein-base, OmniGen2  (torch 2.6, CUDA 12.4)
  mkenv omnigen2 3.11 envs/omnigen2.txt
  # LoomVideo + Qwen-Image-Edit-2509  (torch 2.12, CUDA 13.0); flash-attn has no wheel for torch 2.12 -> build it
  mkenv loom 3.11 envs/loom.txt
  if ! $REFGAP_VENVS/loom/bin/python -c "import flash_attn" 2>/dev/null; then
    # torch 2.12 is built for CUDA 13.0, so flash-attn must be compiled with a CUDA 13.0 toolchain (taken from conda)
    eval "$(conda shell.bash hook)"
    [ -x $REFGAP_VENVS/cuda13/bin/nvcc ] || conda create -y -p $REFGAP_VENVS/cuda13 -c conda-forge cuda-version=13.0 \
        cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev
    VIRTUAL_ENV=$REFGAP_VENVS/loom $UVI setuptools wheel ninja packaging psutil einops
    local CU=$REFGAP_VENVS/cuda13 TG=$REFGAP_VENVS/cuda13/targets/x86_64-linux   # conda puts the CUDA headers/libs here
    VIRTUAL_ENV=$REFGAP_VENVS/loom CUDA_HOME=$CU PATH=$CU/bin:$PATH CPATH=$TG/include${CPATH:+:$CPATH} \
      LIBRARY_PATH=$TG/lib:$CU/lib${LIBRARY_PATH:+:$LIBRARY_PATH} FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=${CUDA_ARCHS:-80} MAX_JOBS=${MAX_JOBS:-16} \
      $UV pip install --no-build-isolation flash-attn==2.7.4.post1
  fi
  VIRTUAL_ENV=$REFGAP_VENVS/loom $UV pip install --no-deps -e third_party/LoomVideo
  # Wan2.1-VACE-1.3B  (torch 2.5.1, CUDA 12.4); Wan2.1 itself comes from the pinned fork via envs/vace.txt
  mkenv vace 3.10 envs/vace.txt
  VIRTUAL_ENV=$REFGAP_VENVS/vace $UV pip install --no-deps -e third_party/VACE
  # scoring: AdaFace / ArcFace / LPIPS / DINO (GPU) and MediaPipe (CPU)
  mkenv eval 3.10 envs/eval_adaface.txt
  # onnxruntime and onnxruntime-gpu share files; keep only the GPU build so insightface detects faces on the GPU
  VIRTUAL_ENV=$REFGAP_VENVS/eval $UV pip uninstall onnxruntime onnxruntime-gpu
  VIRTUAL_ENV=$REFGAP_VENVS/eval $UV pip install --no-deps onnxruntime-gpu==1.23.2
  mkenv eval_mediapipe 3.10 envs/eval_mediapipe.txt
  # every video is encoded with the ffmpeg bundled in imageio-ffmpeg 0.6.0 (ffmpeg 7.0.2), as in the paper; env.sh puts it on PATH
  mkdir -p $REFGAP_VENVS/bin
  ln -sfn "$($REFGAP_VENVS/eval/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" $REFGAP_VENVS/bin/ffmpeg
  $REFGAP_VENVS/bin/ffmpeg -version | head -1
}

joyai() {
  # conda env + compiled joyomni_ops (see third_party/JoyAI-Video-Edit/setup_env.sh). CUDA_ARCHS=80 for A100, 90 for H100.
  ENV_PREFIX=$REFGAP_VENVS/joyai bash third_party/JoyAI-Video-Edit/setup_env.sh
}

case $WHAT in
  code) code ;; envs) envs ;; joyai) joyai ;;
  all) code; envs; joyai ;;
  *) echo "usage: $0 [code|envs|joyai|all]"; exit 1 ;;
esac
echo "[setup] $WHAT done"
