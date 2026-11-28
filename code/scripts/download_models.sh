#!/bin/bash
# Download every model at the exact Hugging Face revision used in the paper.
#   bash scripts/download_models.sh [klein kleinb omnigen2 qwen vace loom joyai eval]   (default: all)
# FLUX.2-klein models are gated: accept the license on their HF pages and `hf auth login` first.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PY=${PY:-$REFGAP_VENVS/eval/bin/python}      # any env with huggingface_hub
M=$REFGAP_MODELS; mkdir -p "$M"
dl() {  # repo revision local_dir [patterns...]
  local repo=$1 rev=$2 dir=$3; shift 3
  $PY - "$repo" "$rev" "$dir" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, d, *pats = sys.argv[1:]
snapshot_download(repo_id=repo, revision=rev, local_dir=d, allow_patterns=pats or None, max_workers=8)
print("[dl]", repo, "@", rev[:8], "->", d)
PY
}
ALL="klein kleinb omnigen2 qwen vace loom joyai eval"
for m in ${@:-$ALL}; do case $m in
  klein)    dl black-forest-labs/FLUX.2-klein-4B      e7b7dc27f91deacad38e78976d1f2b499d76a294 $M/FLUX.2-klein-4B ;;
  kleinb)   dl black-forest-labs/FLUX.2-klein-base-4B a3b4f4849157f664bdbc776fd7453c2783562f4d $M/FLUX.2-klein-base-4B ;;
  omnigen2) dl OmniGen2/OmniGen2                      df5dca8a981d74e6c3af214c145f5c735fe72367 $M/OmniGen2 ;;
  qwen)     dl Qwen/Qwen-Image-Edit-2509              d3968ef930e841f4c73640fb8afa3b306a78167e $M/Qwen-Image-Edit-2509 ;;
  vace)     dl Wan-AI/Wan2.1-VACE-1.3B                574e6a744642ce3bee319afc31496b88bde8aac4 $M/Wan2.1-VACE-1.3B ;;
  loom)     dl MSALab/LoomVideo                       c0635a307d33fbab2dbbab999c5bc9badc8a92aa $M/LoomVideo/LoomVideo "RL/*"
            dl Qwen/Qwen3-VL-8B-Instruct              0c351dd01ed87e9c1b53cbc748cba10e6187ff3b $M/LoomVideo/Qwen3-VL-8B-Instruct
            dl Wan-AI/Wan2.2-TI2V-5B-Diffusers        b8fff7315c768468a5333511427288870b2e9635 $M/LoomVideo/Wan2.2-TI2V-5B-Diffusers ;;
  joyai)    ( cd "$REFGAP_ROOT/third_party/JoyAI-Video-Edit" && $PY dl_weights.py ) ;;   # -> deploy/deps/checkpoints -> $M/JoyAI
  eval)     # scoring weights from their original sources: AdaFace IR-50 MS1MV2 (official Google Drive link of
            # github.com/mk-minchul/AdaFace) and the MediaPipe face landmarker (float16 v1). DINOv2, LPIPS and the
            # insightface detector are fetched by their packages on first use.
            mkdir -p "$REFGAP_WEIGHTS"; W=$REFGAP_WEIGHTS
            [ -s $W/adaface_ir50_ms1mv2.ckpt ] || ${UV:-uv} tool run gdown==5.2.0 1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI -O $W/adaface_ir50_ms1mv2.ckpt
            [ -s $W/face_landmarker.task ] || curl -fL -o $W/face_landmarker.task \
              https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
            ( cd $W && md5sum -c - <<'MD5' )
8c95425e7713759bc69f3b2f203e9603  adaface_ir50_ms1mv2.ckpt
b0e7274907a1644404fef66b28dd6d85  face_landmarker.task
MD5
            ;;
  *) echo "unknown model $m"; exit 1 ;;
esac; done
