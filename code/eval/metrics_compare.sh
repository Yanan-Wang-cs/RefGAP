#!/usr/bin/env bash
# =============================================================================
# metrics_compare.sh — score a set of predicted clips against ground truth,
# frame by frame, with the full DirectSwap metric suite.
#
# This merges the two old metric systems (data/human_check/eval +
# train/compare_method/eval) into one entry point. Metrics produced:
#
#   face_sim (AdaFace)        ↑   identity, MS1MV2 IR-50
#   face_sim (ArcFace)        ↑   identity, IResNet-100 (same aligned crop)
#   head_sim                  ↑   whole-head ViT appearance (hair/shape included)
#   expr_sim                  ↑   cosine of the 51 ARKit blendshapes
#   kpt_err                   ↓   478 landmarks, L2 normalised by inter-ocular
#   blink L1                  ↓   |Δ mean(eyeBlinkL,R)|          (≈ OpenFace AU45)
#   mouth-open L1             ↓   |Δ jawOpen|                    (≈ AU25/AU26)
#   euler MSE (head-norm)     ↓   roll/pitch/yaw MSE after removing each stream's
#                                 own per-clip mean angle — cancels the constant
#                                 offset MediaPipe reads off two differently
#                                 shaped heads, so it scores head MOTION, not
#                                 head geometry. Raw euler MSE reported too.
#   LPIPS / SSIM / PSNR       ↓/↑/↑
#   tLPIPS                    ↓   temporal-change difference vs gt
#   FID                       ↓   per subset: Clip+* / ID* / WDA* (+ other, all)
#
# USAGE — edit the CONFIG block below, then:
#     bash metrics_compare.sh                 # everything
#     bash metrics_compare.sh aggregate       # re-make the tables only
#     bash metrics_compare.sh face image      # only these stages
#
# Re-running skips clips whose json already exists (OVERWRITE=1 recomputes).
# Outputs land in $OUT_DIR: per-clip json per stage, per_clip.csv, summary.md.
# =============================================================================
set -uo pipefail
umask 002

# ============================== CONFIG =======================================
# Edit the defaults here. Every value can also be overridden for one run from
# the environment, e.g.  PRED=/path/to/out OUT_DIR=/tmp/x bash metrics_compare.sh
#
# Clips to score. Either two DIRECTORIES of same-named clips, or two single
# .mp4 files. Only names present on BOTH sides are scored.
PRED="${PRED:?set PRED to the dir of predicted clips}"
GT="${GT:-$REFGAP_HSB/gt_frames}"

OUT_DIR="${OUT_DIR:?set OUT_DIR}"
LABEL="${LABEL:-}"            # report title; empty = basename of OUT_DIR

# Where to run. Empty GPU_NODE/CPU_NODE = run on the current host (use that when
# you are already inside an allocation). Otherwise the job id of your running
# allocation on that node is looked up automatically and srun --overlap is used.
GPU_NODE="${GPU_NODE-}"   # e.g. gpumid-40, gpuhigh-07, "" for local
GPUS="${GPUS:-0 1 2}"              # cuda ids to use on GPU_NODE
PROCS_PER_GPU="${PROCS_PER_GPU:-1}"  # concurrent shards per card (80G A100: 3-4)
CPU_NODE="${CPU_NODE-}"       # CPU allocation for the MediaPipe stage, "" local
NCPU="${NCPU:-32}"                 # mediapipe shards (each pinned to one core)

USE_ARCFACE="${USE_ARCFACE:-1}"    # 0 = AdaFace only (skips the IResNet-100 pass)
# Frames actually scored, per stage. Identity/appearance metrics are flat within
# a clip -- at stride 4 face_sim moves by ~0.002 (0.7%) and costs 3.4x less -- so
# they are sampled, while the pixel/temporal metrics keep every frame (tLPIPS at
# stride N would measure change over N frames, not one).
STRIDE_FACE="${STRIDE_FACE:-1}"
STRIDE_HEADSIM="${STRIDE_HEADSIM:-1}"
STRIDE_IMAGE="${STRIDE_IMAGE:-1}"
STRIDE_MEDIAPIPE="${STRIDE_MEDIAPIPE:-1}"

DUMP_STATS="${DUMP_STATS:-0}"      # 1 = the MediaPipe stage also writes stats/,
                                   #     the raw dump dataset_analyse.sh consumes
                                   #     (same pass, no extra cost)

CLIP_LIST="${CLIP_LIST:-}"    # optional txt of clip names to restrict to
MAX_FRAMES="${MAX_FRAMES:-0}" # 0 = all frames; N = only the first N per clip
OVERWRITE="${OVERWRITE:-0}"   # 1 = recompute clips that already have json
# =============================================================================

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB="$HERE/lib"
DS_ROOT="$(cd "$HERE/.." && pwd)"
# The two existing environments are reused on purpose (multi-GB; no point
# duplicating them). Override here if you move them.
PY_GPU="${PY_GPU:-$REFGAP_ROOT/.venvs/eval/bin/python}"
PY_CPU="${PY_CPU:-$REFGAP_ROOT/.venvs/eval_mediapipe/bin/python}"

GPU_STAGES=(face headsim image)
CPU_STAGES=(mediapipe)
ALL_STAGES=(face headsim mediapipe image aggregate)

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=("${ALL_STAGES[@]}")
want() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

LOGS="$OUT_DIR/logs"
mkdir -p "$LOGS"
[ -z "$LABEL" ] && LABEL="$(basename "$OUT_DIR")"
EXTRA=()
[ -n "$CLIP_LIST" ] && EXTRA+=(--list "$CLIP_LIST")
[ "$MAX_FRAMES" -gt 0 ] && EXTRA+=(--max-frames "$MAX_FRAMES")
[ "$OVERWRITE" = 1 ] && EXTRA+=(--overwrite)

for p in "$PRED" "$GT"; do
  [ -e "$p" ] || { echo "[error] not found: $p" >&2; exit 1; }
done

# ---- how many pairs are there? (shard counts are clamped to it) -------------
if [ -f "$PRED" ]; then NPAIR=1
else NPAIR=$(find "$PRED" -maxdepth 1 -name '*.mp4' | wc -l); fi
[ "$NPAIR" -gt 0 ] || { echo "[error] no .mp4 under $PRED" >&2; exit 1; }

# ---- resolve slurm job ids --------------------------------------------------
jobid_on() {   # <node> -> job id of MY running allocation there
  squeue -u "$USER" -h -t RUNNING -w "$1" -o "%i" 2>/dev/null | head -1
}
GPU_JID=""; CPU_JID=""
if [ -n "$GPU_NODE" ]; then
  GPU_JID=$(jobid_on "$GPU_NODE")
  [ -n "$GPU_JID" ] || { echo "[error] no running allocation of $USER on $GPU_NODE" >&2; exit 1; }
fi
if [ -n "$CPU_NODE" ]; then
  CPU_JID=$(jobid_on "$CPU_NODE")
  [ -n "$CPU_JID" ] || { echo "[error] no running allocation of $USER on $CPU_NODE" >&2; exit 1; }
fi

# one slot = one concurrent worker; a card can host several
GPU_ARR=()
for ((r = 0; r < PROCS_PER_GPU; r++)); do for g in $GPUS; do GPU_ARR+=("$g"); done; done
NGPU=${#GPU_ARR[@]}
[ "$NGPU" -gt "$NPAIR" ] && NGPU=$NPAIR
NCPU_USE=$NCPU
[ "$NCPU_USE" -gt "$NPAIR" ] && NCPU_USE=$NPAIR

echo "=============================================================="
echo " pred     : $PRED"
echo " gt       : $GT"
echo " pairs    : $NPAIR"
echo " out      : $OUT_DIR"
echo " stages   : ${STAGES[*]}"
echo " gpu      : ${GPU_NODE:-<local>} jid=${GPU_JID:--} slots=[${GPU_ARR[*]:0:$NGPU}]"
echo " arcface  : $([ "$USE_ARCFACE" = 1 ] && echo on || echo off)"
echo " cpu      : ${CPU_NODE:-<local>} jid=${CPU_JID:--} shards=$NCPU_USE"
echo "=============================================================="

# ---- launchers --------------------------------------------------------------
gpu_run() {   # <cuda_id> <logfile> <cmd...>
  local dev=$1 log=$2; shift 2
  if [ -n "$GPU_JID" ]; then
    # 不要再用 --export 钉卡。slurm 的 gres 插件会在 step 内把 CUDA_VISIBLE_DEVICES
    # 重设成该 step 分到的全部卡(实测 4 个 step 全是 TresPerNode=gres/gpu:4), 把这里
    # 的覆盖冲掉 —— 于是 dev_arg 返回的 0 让四个 shard 全落到物理 0 卡上, 表现为
    # nvidia-smi 里只有 0 卡有负载、整体慢 4 倍。改成 step 内全卡可见, 由 python 用
    # 物理卡号选卡(见 dev_arg), srun 与本机两种模式就统一了。
    srun --jobid="$GPU_JID" --overlap -n1 --cpus-per-task=4 \
         --export=ALL "$@" >"$log" 2>&1
  else
    # local: leave CUDA_VISIBLE_DEVICES alone and select with --device <dev>
    "$@" >"$log" 2>&1
  fi
}
cpu_run() {   # <core> <logfile> <cmd...>
  local core=$1 log=$2; shift 2
  if [ -n "$CPU_JID" ]; then
    # --cpu-bind=none first, then taskset: MediaPipe/XNNPACK sizes its thread
    # pool off the HARDWARE core count, so every shard must be pinned to one
    # core BEFORE it starts or the node thrashes (see the CPU-pinning note).
    srun --jobid="$CPU_JID" --overlap -n1 --cpu-bind=none \
         taskset -c "$core" "$@" >"$log" 2>&1
  else
    # 本机模式按本进程允许的 CPU 列表取第 core 个(slurm 作业的 cgroup 不一定含 0 号核)
    local cpus=($(local_cpus))
    taskset -c "${cpus[$((core % ${#cpus[@]}))]}" "$@" >"$log" 2>&1
  fi
}
# 本进程允许的 CPU 号, 每行一个 (展开 Cpus_allowed_list 的 a-b,c 写法)
local_cpus() {
  awk '/^Cpus_allowed_list/{n=split($2,r,",");for(i=1;i<=n;i++){split(r[i],b,"-");if(b[2]=="")b[2]=b[1];for(c=b[1];c<=b[2];c++)print c}}' /proc/self/status
}

stride_of() {   # <stage> -> frames-per-sample for that stage
  case $1 in
    face)      echo "$STRIDE_FACE" ;;
    headsim)   echo "$STRIDE_HEADSIM" ;;
    image)     echo "$STRIDE_IMAGE" ;;
    mediapipe) echo "$STRIDE_MEDIAPIPE" ;;
    *)         echo 1 ;;
  esac
}

# 卡号一律用物理编号: srun step 内和本机都看得到全部 GPU(不再钉 CUDA_VISIBLE_DEVICES)。
dev_arg() { echo "$1"; }

# cores available WHERE the CPU shards run (not on the login node): pinning has
# to spread over the compute node's cores, or two shards land on the same one.
ncores_avail() {
  local n=""
  [ -n "$CPU_JID" ] && n=$(squeue -h -j "$CPU_JID" -o "%C" 2>/dev/null | tr -d ' ')
  # 不用 nproc: 它会受 OMP_NUM_THREADS 影响(=1 时只报 1 核, 所有分片挤到同一核)
  [ -n "$n" ] && [ "$n" -gt 0 ] 2>/dev/null && echo "$n" || local_cpus | wc -l
}

# ---- GPU stages: one slot per gpu, each slot walks its shard of every stage --
run_gpu_stages() {
  local stages=("$@") pids=() s
  [ ${#stages[@]} -eq 0 ] && return 0
  echo "[gpu] stages=${stages[*]} shards=$NGPU"
  for ((s = 0; s < NGPU; s++)); do
    (
      local dev=${GPU_ARR[$s]} stage rc extra
      for stage in "${stages[@]}"; do
        extra=(--frame-stride "$(stride_of "$stage")")
        [ "$stage" = face ] && [ "$USE_ARCFACE" != 1 ] && extra+=(--backbones adaface)
        echo "  [gpu$dev] $stage shard $s/$NGPU -> $LOGS/${stage}_s${s}.log"
        gpu_run "$dev" "$LOGS/${stage}_s${s}.log" \
          "$PY_GPU" "$LIB/eval_${stage}.py" \
            --gt-dir "$GT" --pred-dir "$PRED" --out-dir "$OUT_DIR" \
            --device "$(dev_arg "$dev")" \
            --num-shards "$NGPU" --shard-index "$s" "${extra[@]}" "${EXTRA[@]}"
        rc=$?
        [ $rc -ne 0 ] && echo "  [FAIL] $stage shard $s (rc=$rc, $LOGS/${stage}_s${s}.log)"
      done
    ) &
    pids+=($!)
  done
  wait ${pids[@]+"${pids[@]}"}
  echo "[gpu] done"
}

# ---- CPU stage: many single-core shards ------------------------------------
run_cpu_stages() {
  local stages=("$@") pids=() s ncore
  [ ${#stages[@]} -eq 0 ] && return 0
  ncore=$(ncores_avail)
  echo "[cpu] stages=${stages[*]} shards=$NCPU_USE cores=$ncore"
  for ((s = 0; s < NCPU_USE; s++)); do
    (
      local stage rc extra core=$((s % ncore))
      for stage in "${stages[@]}"; do
        extra=(--frame-stride "$(stride_of "$stage")")
        [ "$stage" = mediapipe ] && [ "$DUMP_STATS" = 1 ] && extra+=(--dump-stats)
        cpu_run "$core" "$LOGS/${stage}_s${s}.log" \
          "$PY_CPU" "$LIB/eval_${stage}.py" \
            --gt-dir "$GT" --pred-dir "$PRED" --out-dir "$OUT_DIR" \
            --num-shards "$NCPU_USE" --shard-index "$s" "${extra[@]}" "${EXTRA[@]}"
        rc=$?
        [ $rc -ne 0 ] && echo "  [FAIL] $stage shard $s (rc=$rc, $LOGS/${stage}_s${s}.log)"
      done
    ) &
    pids+=($!)
  done
  wait ${pids[@]+"${pids[@]}"}
  echo "[cpu] done"
}

# ---- go ---------------------------------------------------------------------
SEL_GPU=(); for s in "${GPU_STAGES[@]}"; do want "$s" && SEL_GPU+=("$s"); done
SEL_CPU=(); for s in "${CPU_STAGES[@]}"; do want "$s" && SEL_CPU+=("$s"); done

# CPU and GPU sides are independent -> run them concurrently.
gpu_pid=""; cpu_pid=""
if [ ${#SEL_GPU[@]} -gt 0 ]; then run_gpu_stages "${SEL_GPU[@]}" & gpu_pid=$!; fi
if [ ${#SEL_CPU[@]} -gt 0 ]; then run_cpu_stages "${SEL_CPU[@]}" & cpu_pid=$!; fi
[ -n "$gpu_pid" ] && wait "$gpu_pid"
[ -n "$cpu_pid" ] && wait "$cpu_pid"

# FID: shards wrote sufficient statistics; sum them into the per-subset FIDs.
# Done on a GPU: the final 2048x2048 eigendecomposition takes minutes on CPU and
# would saturate the login node.
if want image && [ "$NGPU" -gt 1 ]; then
  echo "[fid] merging $NGPU shard(s)"
  gpu_run "${GPU_ARR[0]}" "$LOGS/merge_fid.log" \
    "$PY_GPU" "$LIB/merge_fid.py" --out-dir "$OUT_DIR" \
      --device "$(dev_arg "${GPU_ARR[0]}")"
  grep -E "^\[fid\]|^\[done\]|^\[warn\]" "$LOGS/merge_fid.log"
fi

if want aggregate; then
  echo "[aggregate]"
  "$PY_CPU" "$LIB/aggregate.py" --out-dir "$OUT_DIR" --label "$LABEL"
fi

echo "[all done] -> $OUT_DIR/summary.md"
