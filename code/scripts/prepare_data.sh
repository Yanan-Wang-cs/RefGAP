#!/bin/bash
# Prepare the four benchmarks of the paper from their original sources.
#   bash scripts/prepare_data.sh hsb      # HeadSwapBench test+val (+ RefGAP masks)       -> $REFGAP_HSB             (gated HF dataset)
#   bash scripts/prepare_data.sh tryon    # ViViD-90 try-on set (downloads ViViD, 32 GB)  -> $REFGAP_DATA/benchmarks/vivid_{unpaired90,mid90}
#   bash scripts/prepare_data.sh bg       # background swap 150 (needs hsb; downloads SUN397 shards, 3.6 GB) -> $REFGAP_DATA/benchmarks/bg_ds_static
#   bash scripts/prepare_data.sh ffpp     # FF++ face swap 1000 pairs, built from the official FF++ release (see below)
# Request access to yananwang-MBZUAI/HeadSwapBench on Hugging Face and run `hf auth login` first. Run setup.sh envs first
# (the builders use the eval envs and the pinned ffmpeg).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PE=$REFGAP_VENVS/eval/bin/python; PC=$REFGAP_VENVS/eval_mediapipe/bin/python; PL=$REFGAP_VENVS/loom/bin/python
DL=$REFGAP_DATA/_download; mkdir -p $DL $REFGAP_DATA/benchmarks
hfdl(){  # repo revision local_dir patterns...
  $PE -c "import sys; from huggingface_hub import snapshot_download as s; s(repo_id=sys.argv[1], revision=sys.argv[2], repo_type='dataset', local_dir=sys.argv[3], allow_patterns=sys.argv[4:], max_workers=8)" "$@"; }

case ${1:?hsb|tryon|bg|ffpp} in
hsb)
  # One flat directory with the 1040 test and 40 validation clips (the layout all scripts read):
  #   inpaint/ gt_frames/ ref/ gt_masks/ inpaint_head_mask/ ref_head_mask/ vace_input/ vace_mask/ (+ bgswap150_person_mask/)
  # HSB_LOCAL=<dir>: use an existing copy of the HF dataset (same layout: test/*.tar val/*.tar) instead of downloading
  H=${HSB_LOCAL:-$DL/HeadSwapBench}
  [ -n "${HSB_LOCAL:-}" ] || hfdl yananwang-MBZUAI/HeadSwapBench main $H "test/*" "val/*" "metadata/*"
  for split in test val; do
    for t in $H/$split/*.tar; do
      mod=$(basename $t .tar); mkdir -p $REFGAP_HSB/$mod; tar -xf $t -C $REFGAP_HSB/$mod
    done
  done
  for m in inpaint gt_frames ref gt_masks inpaint_head_mask ref_head_mask vace_input vace_mask; do
    n=$(ls $REFGAP_HSB/$m | wc -l); echo "[hsb] $m: $n files"; [ $n -ge 1080 ] || echo "[hsb] WARNING: expected 1080 (1040 test + 40 val)"
  done
  n=$(ls $REFGAP_HSB/bgswap150_person_mask | wc -l); echo "[hsb] bgswap150_person_mask: $n files"; [ $n -eq 150 ] || echo "[hsb] WARNING: expected 150" ;;
tryon)
  # ViViD (Apache-2.0) from Hugging Face; only the 180 videos/masks/garment images the benchmark uses are unpacked.
  V=$REFGAP_DATA/benchmarks/ViViD
  hfdl alibaba-yuanjing-aigclab/ViViD a185550ba9bd48461a75bd6d66381fcc15bc837a $DL/ViViD "ViViD.zip"
  $PE - $DL/ViViD/ViViD.zip $V $REFGAP_ROOT/lists <<'PY'
import sys, zipfile, json, os
z, out, L = sys.argv[1:]; Z = zipfile.ZipFile(z)
names = [l.strip().replace(".mp4", "") for l in open(f"{L}/vivid_unpaired90.txt") if l.strip()]
pairs = json.load(open(f"{L}/vivid_unpaired_pairs.json"))
need = {f"{c}/test_pairs.txt" for c in ("upper_body", "lower_body", "dresses")}
for n in names:
    c, v, _ = n.split("__"); need |= {f"{c}/videos/{v}_detail.mp4", f"{c}/agnostic_mask/{v}_detail.mp4"}
    pc, pv, _ = pairs[n].split("__"); need.add(f"{pc}/images/{pv}_in_xl.jpg")
got = 0
for m in Z.namelist():                      # members are ViViD/<category>/...
    rel = m.split("/", 1)[1] if "/" in m else m
    if rel in need:
        p = f"{out}/{rel}"; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(Z.read(m)); got += 1
print(f"[tryon] unpacked {got}/{len(need)} ViViD files"); assert got == len(need), sorted(need - {m.split('/', 1)[1] for m in Z.namelist()})[:5]
PY
  $PE $REFGAP_ROOT/data_prep/build_benchmarks.py tryon --vivid $V ;;
bg)
  # 150 HeadSwapBench test clips (needs `prepare_data.sh hsb`) x 30 SUN397 scenes; SUN397 test shards from Hugging Face.
  S=$REFGAP_DATA/benchmarks/sun397
  hfdl tanganke/sun397 9c4afd6174afa3974f209a0ef099dbbe244dfd27 $S README.md \
    data/test-00000-of-00018.parquet data/test-00002-of-00018.parquet data/test-00003-of-00018.parquet \
    data/test-00005-of-00018.parquet data/test-00008-of-00018.parquet data/test-00009-of-00018.parquet \
    data/test-00011-of-00018.parquet data/test-00014-of-00018.parquet data/test-00017-of-00018.parquet
  $PL $REFGAP_ROOT/data_prep/build_benchmarks.py bg --sun397 $S ;;
ffpp)
  # 1) Request FaceForensics++ at https://github.com/ondyari/FaceForensics and download (c23 videos):
  #      python download-FaceForensics.py $REFGAP_DATA/benchmarks/FFpp -d original -c c23 -t videos
  #      python download-FaceForensics.py $REFGAP_DATA/benchmarks/FFpp -d FaceSwap -c c23 -t videos
  F=$REFGAP_DATA/benchmarks/FFpp; FS=$REFGAP_DATA/benchmarks/ffpp_faceswap_full
  [ -d $F/original_sequences/youtube/c23/videos ] || { echo "put FF++ under $F first (see comments)"; exit 1; }
  cd $REFGAP_ROOT/data_prep
  # 2) official FaceSwap pairs <tgt>_<src>: target = first 33 frames, face-ellipse masks, reference = source face, gallery per identity
  NP=${NP:-$(nproc)}; for k in $(seq 0 $((NP-1))); do CUDA_VISIBLE_DEVICES= $PE build_ffpp.py --out $FS --pairs 1100 --frames 33 --shard $k/$NP > $FS.build_$k.log 2>&1 & done; wait
  CUDA_VISIBLE_DEVICES= $PE build_ffpp.py --out $FS --pairs 1100 --frames 33     # single pass: writes list.txt
  # 3) neutral-expression reference frame from the source video (MediaPipe blendshapes). Each shard is pinned to one of
  #    the cores this process may use: unpinned parallel MediaPipe processes silently miss faces.
  CPUS=($($PC -c "import os; print(*sorted(os.sched_getaffinity(0)))")); NC=${#CPUS[@]}
  for k in $(seq 0 $((NC-1))); do FFPP_SET=$FS taskset -c ${CPUS[$k]} $PC build_ffpp_ref_neutral.py $k/$NC > $FS.neutral_$k.log 2>&1 & done; wait
  echo "[ffpp] $(cat $FS.neutral_*.log | grep -c nofrace) pairs without a MediaPipe face keep the frame-0 reference (21 in the paper set)"
  # 4) face-centred square crop (side = 2x median face height) resized to 512x512, first 1000 pairs
  FFPP_SET=$FS $PE build_ffpp_crop.py 1000 2.0
  diff <(sed 's/\.mp4$//' $FS'_crop/list.txt') $REFGAP_ROOT/lists/ffpp_crop1000.txt > /dev/null \
    && echo "[ffpp] ffpp_faceswap_full_crop matches the paper's 1000 pairs" || echo "[ffpp] WARNING: pair list differs from lists/ffpp_crop1000.txt" ;;
*) echo "usage: $0 hsb|tryon|bg|ffpp"; exit 1 ;;
esac
