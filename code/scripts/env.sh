# Source this file before running anything:  source scripts/env.sh
# Every path can be overridden by exporting it before sourcing.
export REFGAP_ROOT=${REFGAP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export REFGAP_DATA=${REFGAP_DATA:-$REFGAP_ROOT/data}            # benchmarks/ (FF++, ViViD, bg150) live here
export REFGAP_HSB=${REFGAP_HSB:-$REFGAP_DATA/HeadSwapBench}      # flat HeadSwapBench dir: inpaint/ gt_frames/ ref/ masks ...
export REFGAP_MODELS=${REFGAP_MODELS:-$REFGAP_ROOT/models}       # model weights
export REFGAP_WEIGHTS=${REFGAP_WEIGHTS:-$REFGAP_MODELS/eval_weights}   # AdaFace / ArcFace / MediaPipe weights
export REFGAP_OUT=${REFGAP_OUT:-$REFGAP_ROOT/outputs}            # generations + scores
export REFGAP_VENVS=${REFGAP_VENVS:-$REFGAP_ROOT/.venvs}         # python envs created by setup.sh
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
export PATH=$REFGAP_VENVS/bin:$PATH                             # pinned ffmpeg 7.0.2 (scripts/setup.sh envs)

# The RefGAP rule used for every backbone in the paper: gamma_edit = 0.6, gamma_keep = 0.8.
# Layer set from the binary layer rule (Sec. 3): back half when the base model shows a band, otherwise all layers.
refgap_cfg() {
  local layers
  case "$1" in
    klein)               layers=half ;;      # FLUX.2-klein-4B: blocks 12-24
    vace|loom)           layers=15-29 ;;     # Wan-VACE-1.3B, LoomVideo
    kleinb|omnigen2|qwen|joyai) layers=all ;;
    *) echo "unknown backbone $1" >&2; return 1 ;;
  esac
  echo "0,$layers,head,tmode=powerlayer,gamma=0.6,rneg=0.8"
}
