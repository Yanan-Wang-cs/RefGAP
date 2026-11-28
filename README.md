# Mind the RefGAP: Correcting Reference Attention in Diffusion-Based Visual Editing

**English** | [中文](#中文说明)

[**Paper (arXiv)**](https://arxiv.org/abs/2609.35708) · [**Project page**](https://yanan-wang-cs.github.io/RefGAP/) · [**HeadSwapBench (HF)**](https://huggingface.co/datasets/yananwang-MBZUAI/HeadSwapBench)

RefGAP is a training-free correction of reference attention for reference-guided editors. It is a small attention hook:
edit-region queries get a bias on their attention to the reference tokens that grows with the reference-attention deficit of
the layer (γ_edit = 0.6), and the other queries get the opposite correction (γ_keep = 0.8). One fixed rule picks the layer set.
The same two constants are used for all seven backbones and all four tasks in the paper.

`code/` contains **only our code**: the RefGAP hooks, the patches to each backbone, and the scripts for generation,
evaluation and data preparation. Each backbone's official code is pulled as a git submodule from our fork, pinned to the
exact commit we used, so upstream changes cannot break reproduction. The project page is `index.html` + `assets/` at the root.
All commands below run inside `code/`, and all paths are relative to it.

---

## Contents

0. [Quick start: Table 1 from our per-clip scores](#0-quick-start-table-1-from-our-per-clip-scores)
1. [Our results](#1-our-results)
2. [Code and environments](#2-code-and-environments)
3. [Models: where to download](#3-models-where-to-download)
4. [Data: where to download](#4-data-where-to-download)
5. [What we changed in each backbone](#5-what-we-changed-in-each-backbone)
6. [Generate](#6-generate)
7. [Evaluate](#7-evaluate)
8. [Protocol per task and backbone](#8-protocol-per-task-and-backbone)
9. [Notes on exact reproduction](#9-notes-on-exact-reproduction)
10. [Folder layout](#10-folder-layout)

---

## 0. Quick start: Table 1 from our per-clip scores

```bash
git clone https://github.com/Yanan-Wang-cs/RefGAP && cd RefGAP/code
pip install numpy
python eval/make_table.py               # Table 1 from results/paper_scores, checked cell by cell against the paper (Section 9)
python eval/make_table.py --ci 10000    # + paired clustered bootstrap intervals (appendix, supp_main_ci)
```

## 1. Our results

`results/paper_scores/{headswap,faceswap,tryon,bgswap}.json` hold the per-clip scores behind every cell of Table 1 for
all seven backbones and both arms (`base` = unmodified model, `refgap` = with RefGAP); `paper_table.json` holds the numbers
printed in the paper. The bootstrap clustering units (subject / identity / garment / scene) are in `lists/units.json`.

We do not release the generated videos and images: they show real people from the benchmark sources. Examples are on the
[project page](https://yanan-wang-cs.github.io/RefGAP/). To check our numbers end to end, regenerate any cell with
Sections 2–6, score it with Section 7, and compare with our per-clip scores:

```bash
python eval/make_table.py --scores outputs/scores       # your Table 1, checked against the paper
```

## 2. Code and environments

Tested on Linux with NVIDIA A100 80 GB GPUs, CUDA driver ≥ 12.4 (≥ 13.0 for the LoomVideo/Qwen env),
[uv](https://docs.astral.sh/uv/) and conda (JoyAI env, and the CUDA 13 compiler used to build flash-attn). Every generation
process uses one GPU.

```bash
git clone https://github.com/Yanan-Wang-cs/RefGAP && cd RefGAP/code
bash scripts/setup.sh code     # submodules at the pinned commits + apply patches/*.patch
bash scripts/setup.sh envs     # uv envs: omnigen2, loom, vace, eval, eval_mediapipe (exact versions in envs/*.txt)
bash scripts/setup.sh joyai    # conda env for JoyAI-Video-Edit + compiles joyomni_ops (CUDA_ARCHS=80 for A100, 90 for H100)
```

All paths are set in `scripts/env.sh`. The defaults are folders inside `code/` (`data/`, `models/`, `outputs/`, `.venvs/`);
override any of them by exporting `REFGAP_DATA`, `REFGAP_HSB`, `REFGAP_MODELS`, `REFGAP_WEIGHTS`, `REFGAP_OUT` or
`REFGAP_VENVS` before running a script. If your conda reports a broken `libmamba` solver, run with `CONDA_SOLVER=classic`.

| Env | Used for | torch / CUDA | Packages |
|---|---|---|---|
| `omnigen2` | FLUX.2-klein, FLUX.2-klein-base, OmniGen2 | 2.6 / 12.4 | `envs/omnigen2.txt` |
| `loom` | LoomVideo, Qwen-Image-Edit-2509 | 2.12 / 13.0 | `envs/loom.txt` (+ flash-attn 2.7.4 built from source) |
| `vace` | Wan-VACE 1.3B | 2.5.1 / 12.4 | `envs/vace.txt` |
| `joyai` (conda) | JoyAI-Video-Edit | see `third_party/JoyAI-Video-Edit/setup_env.sh` | `envs/joyai.txt` |
| `eval`, `eval_mediapipe` | scoring | — | `envs/eval_adaface.txt`, `envs/eval_mediapipe.txt` |

## 3. Models: where to download

```bash
bash scripts/download_models.sh                 # all of them, at the exact revisions below
bash scripts/download_models.sh vace eval       # or only some: klein kleinb omnigen2 qwen vace loom joyai eval
```

FLUX.2-klein models are gated: accept their license on Hugging Face and run `hf auth login` first.

| Backbone | Weights | Revision |
|---|---|---|
| FLUX.2-klein-4B | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | `e7b7dc27` |
| FLUX.2-klein-base-4B | [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | `a3b4f484` |
| OmniGen2 | [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) | `df5dca8a` |
| Qwen-Image-Edit-2509 | [Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) | `d3968ef9` |
| Wan-VACE 1.3B | [Wan-AI/Wan2.1-VACE-1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B) | `574e6a74` |
| LoomVideo (RL) | [MSALab/LoomVideo](https://huggingface.co/MSALab/LoomVideo) + [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) + [Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | `c0635a30` / `0c351dd0` / `b8fff731` |
| JoyAI-Video-Edit | [jdopensource/JoyAI-Video-Edit](https://huggingface.co/jdopensource/JoyAI-Video-Edit) + [XiaomiMiMo/MiMo-VL-7B-RL-2508](https://huggingface.co/XiaomiMiMo/MiMo-VL-7B-RL-2508) | `e14d9ac5` / `4bfb2707` |

Scoring weights (`download_models.sh eval`, checked by md5): AdaFace IR-50 MS1MV2 from the
[official AdaFace link](https://github.com/mk-minchul/AdaFace#pretrained-models) and the MediaPipe
[face landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task).
DINOv2 ViT-B/14, LPIPS and the insightface `buffalo_l` detector are fetched by their packages on first use.
Table 1 uses AdaFace only; the ArcFace columns of the appendix need an IResNet-100 ArcFace backbone
(`$REFGAP_WEIGHTS/arcface_iresnet100.pt`) and `USE_ARCFACE=1`.

We do not change any model weights: RefGAP is training-free.

## 4. Data: where to download

| Task | Benchmark | Source | How to get it |
|---|---|---|---|
| Head swap | HeadSwapBench test (1040 clips) + validation (40 clips), with the RefGAP head masks | [yananwang-MBZUAI/HeadSwapBench](https://huggingface.co/datasets/yananwang-MBZUAI/HeadSwapBench) (gated: request access) | `bash scripts/prepare_data.sh hsb` |
| Face swap | FF++ FaceSwap pairs, 1000 pairs, face-centred 512² crops, 33 frames | [FaceForensics++](https://github.com/ondyari/FaceForensics) (request access) | download c23 `original` + `FaceSwap` to `data/benchmarks/FFpp`, then `bash scripts/prepare_data.sh ffpp` |
| Try-on | ViViD, 90 clips (30 per category), garments permuted within category | [ViViD](https://huggingface.co/datasets/alibaba-yuanjing-aigclab/ViViD) (32 GB zip) | `bash scripts/prepare_data.sh tryon` |
| Background swap | 150 static single-person HeadSwapBench test clips × 30 SUN397 scenes | HeadSwapBench + [SUN397](https://huggingface.co/datasets/tanganke/sun397) (9 test shards, 3.6 GB) | `bash scripts/prepare_data.sh bg` (after `hsb`) |

Run `hf auth login` after HeadSwapBench access is approved. `prepare_data.sh hsb` unpacks HeadSwapBench into one flat
folder (`$REFGAP_HSB`: `inpaint/ gt_frames/ ref/ gt_masks/ inpaint_head_mask/ ref_head_mask/ vace_input/ vace_mask/
bgswap150_person_mask/`); if you already downloaded the dataset, pass it with `HSB_LOCAL=<dir>`.

Which clips, garment pairs, edited frames and scenes make up each benchmark is fixed by the files in `lists/`, and
`data_prep/build_benchmarks.py` builds the try-on and background-swap sets from the original data in one pass.
`prepare_data.sh ffpp` rebuilds the FF++ pairs and checks the pair list against `lists/ffpp_crop1000.txt`. With the pinned
ffmpeg (Section 2), every file of all four benchmarks comes out byte-identical to the one used in the paper (we checked this
by running the steps above from scratch).
The scripts we used to select the clips in the first place are kept in `data_prep/original_selection/` for reference;
they are not needed to reproduce the benchmarks.

## 5. What we changed in each backbone

### 5.1 The RefGAP hook (same in every backbone)

In each hooked attention layer, the keys are split into reference-image tokens (K_ref) and all other tokens (K_rest).
The hook runs attention twice (two flash-attention calls, one per key set), keeps the two log-sum-exps, and merges the
two outputs exactly as one softmax would:

```
logit_ρ   = LSE_ref − LSE_rest                    # per query; ρ = sigmoid(logit_ρ) = attention mass on the reference
ρ_edit    = mean of ρ over edit-region queries     # per layer and step
ρ_keep    = mean of ρ over the other output queries
b_edit    = γ_edit · log(1 / ρ_edit)   on edit-region queries      (γ_edit = 0.6, clamped to [0, 8])
b_keep    = −γ_keep · log(1 / ρ_keep)  on the other output queries (γ_keep = 0.8)
LSE_ref' = LSE_ref + b ;  out = w_rest·O_rest + w_ref·O_ref,  w = softmax over (LSE_rest, LSE_ref')
```

The only input besides the model's own tensors is a mask of the edit region on the output (head / face / garment /
background, from the benchmark), resized to the token grid. With an empty config string the hook is off, and the model
runs unchanged. The config string is the same for every backbone except for the layer set
(`scripts/env.sh`, `refgap_cfg`):

```
0,<layers>,head,tmode=powerlayer,gamma=0.6,rneg=0.8      # gamma = γ_edit, rneg = γ_keep
layers: klein → back half (blocks 12–24); vace, loom → 15–29; kleinb, omnigen2, qwen, joyai → all   (layer rule, Section 5.3)
```

Each hook reads the string from one environment variable: `FLUX2_STEER`, `OMNI_STEER`, `QWEN_STEER`, `EDIT_STEER`
(image-backbone task scripts), `VACE_STEER`, `LOOM_STEER`, or a file for the JoyAI server (`JOY_STEER_FILE`).
The hooks also contain the options used for the ablations and rebuttal baselines (constant bias `b`, `tau`, `cfix`,
`saas`, `kvedit`, `dip`, `diag=` dumps); they are off by default.

### 5.2 Per-backbone changes

| Backbone | Upstream (pinned fork) | Our files | What changed |
|---|---|---|---|
| FLUX.2-klein / klein-base | `diffusers` (pinned in `envs/omnigen2.txt`) | `refgap/imgedit/flux2_steer.py`, `flux2_klein_headswap.py` | the hook replaces the attention processor of the double-stream and single-stream blocks; entry point edits the middle frame |
| OmniGen2 | [RefGAP_OmniGen2](https://github.com/Yanan-Wang-cs/RefGAP_OmniGen2) ← [VectorSpaceLab/OmniGen2](https://github.com/VectorSpaceLab/OmniGen2) `18e6f9d5` | `refgap/imgedit/omnigen2_steer.py`, `omnigen2_headswap.py` | upstream untouched; the hook patches the transformer's attention processors at load time |
| Qwen-Image-Edit-2509 | `diffusers` (pinned in `envs/loom.txt`) | `refgap/imgedit/qwen_steer.py`, `qwen_edit_headswap.py` | hook on the joint attention; native ~1 MP resolution |
| image tasks | — | `refgap/imgedit/imgedit_backends.py`, `refgap/tasks/edit_task_{swap,tryon}.py` | one loader for the four image backbones; face swap / background swap / try-on entry points |
| Wan-VACE 1.3B | [RefGAP_VACE](https://github.com/Yanan-Wang-cs/RefGAP_VACE) ← [ali-vilab/VACE](https://github.com/ali-vilab/VACE) `48eb44f1`; Wan2.1 from [RefGAP_Wan2.1](https://github.com/Yanan-Wang-cs/RefGAP_Wan2.1) `9737cba9` (unchanged) | `patches/VACE.patch` | new `vace/vace_steer.py` (hook); `vace/models/wan/wan_vace.py` passes the edit mask to the hook; new batch script `vace/directswap_swap_generation.py` |
| LoomVideo | [RefGAP_LoomVideo](https://github.com/Yanan-Wang-cs/RefGAP_LoomVideo) ← [Multimedia-Semantic-Analytics-Lab/LoomVideo](https://github.com/Multimedia-Semantic-Analytics-Lab/LoomVideo) `5d196bbe` | `patches/LoomVideo.patch` | new `src/models/transformers/loom_steer.py` (hook), call sites in `loomvideo.py` and `wan22.py`; new batch script `scripts/inference/generate_batch.py` |
| JoyAI-Video-Edit | [RefGAP_JoyAI-Video-Edit](https://github.com/Yanan-Wang-cs/RefGAP_JoyAI-Video-Edit) ← [jd-opensource/JoyAI-Video-Edit](https://github.com/jd-opensource/JoyAI-Video-Edit) `05466236` | `patches/JoyAI-Video-Edit.patch` | hook in `deploy/xvideo/models/dit/dit.py` (config and masks read from files per request); A100 build without FP8/SageAttention (`setup_env.sh`, `deploy/.env.local`, `deploy/run_server.sh`); weight download at pinned revisions (`dl_weights.py`); batch websocket client `bench/ws_client.py`, `bench/serve_joyai.sh` |
| AdaFace (metric) | [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) `c60eaa78` | — | unchanged |

`scripts/setup.sh code` checks out each submodule at the commit above (forks are tagged `refgap_v1`, VACE `refgap-v1`)
and applies the patch. To read our changes to a video backbone, open the `.patch` file in `patches/`.

### 5.3 Choosing the layer set (layer rule)

The layer set is the only setting that differs between backbones. It is not tuned: a fixed rule (Sec. 3) picks it from
one profiling pass of the base model. The `profile` arm runs the base model with the hook on and zero bias on every
layer, and logs ρ_edit and ρ_keep per layer and step on the 40-clip head-swap validation split:

```bash
GPU=0 bash scripts/generate.sh headswap klein profile        # -> $REFGAP_OUT/headswap/klein/profile/diag/<clip>.json
python eval/layer_rule.py $REFGAP_OUT/headswap/klein/profile/diag
python eval/layer_rule.py --paper                             # our seven profiles (results/paper_profiles.json)
```

`layer_rule.py` averages each layer over steps, then over clips, and computes
B = max_l ρ_edit(l) / (ρ_keep(l) + 1e-6) and b̄ = mean_l log(1 / ρ_edit(l)).
If B ≥ 2.7 or b̄ ≥ 3.7, RefGAP corrects the second half of the layers; otherwise it corrects all layers.
The script prints the config string for `refgap_cfg` in `scripts/env.sh`. Our profiles give the layer sets used in the paper:

| Backbone | B | b̄ | Layers |
|---|---|---|---|
| JoyAI-Video-Edit | 2.30* | 2.96* | all |
| LoomVideo | 2.32 | 5.91 | 15–29 |
| FLUX.2-klein | 4.48 | 2.68 | 12–24 |
| FLUX.2-klein-base | 1.88 | 3.24 | all |
| Wan-VACE 1.3B | 5.99 | 3.21 | 15–29 |
| Qwen-Image-Edit | 1.11 | 2.47 | all |
| OmniGen2 | 1.04 | 2.70 | all |

\* Our JoyAI diagnostics recorded only the first two of the 16 temporal chunks per clip. The released hook records all of
them, and `profile` then gives B = 1.46, b̄ = 3.04 on the same 40 clips: still far below both thresholds, so the layer set
(all) is unchanged. The other backbones reproduce our values exactly (OmniGen2 up to its own run-to-run variation).

**A new editor.** Write a hook like the ones above. It needs to: (1) split the attention keys into reference tokens and
the rest; (2) compute logit_ρ per query as in Section 5.1; (3) add b_edit / b_keep to the reference logits; (4) with
`diag=<dir>`, write one json per clip, `{"layers": {"<layer>": {"edit": [ρ_edit per call], "rest": [ρ_keep per call]}}}`.
Then run the profile once on the validation split, run `layer_rule.py`, and use the config it prints. γ_edit, γ_keep and
the two thresholds stay fixed. The paper's three held-out editors (VACE, Qwen-Image-Edit, OmniGen2) were added this way.

## 6. Generate

```bash
source scripts/env.sh
# one cell = one task x backbone x arm (base = unmodified model, refgap = with RefGAP; profile = layer rule, Sec. 5.3)
GPU=0 bash scripts/generate.sh headswap joyai refgap
GPU=1 bash scripts/generate.sh headswap joyai base
# split a cell over several GPUs (round-robin shards; each needs its own PORT)
for k in 0 1 2 3; do GPU=$k PORT=$((29500+k)) SHARD=$k/4 bash scripts/generate.sh faceswap vace refgap & done; wait
```

Tasks: `headswap faceswap tryon bgswap`. Backbones: `joyai loom vace klein kleinb omnigen2 qwen`.
Outputs go to `$REFGAP_OUT/<task>/<backbone>/<arm>/`. Finished clips are skipped, so an interrupted run can be restarted.
`LIST=<file>` runs a subset. The whole table:

```bash
for t in headswap faceswap tryon bgswap; do for b in joyai loom vace klein kleinb omnigen2 qwen; do
  for a in base refgap; do GPU=0 bash scripts/generate.sh $t $b $a; done; done; done
```

## 7. Evaluate

```bash
GPUS="0 1" bash scripts/evaluate.sh headswap joyai   # scores both arms, then writes $REFGAP_OUT/scores/headswap.json
python eval/make_table.py --scores $REFGAP_OUT/scores   # your Table 1, checked against the paper (add --ci 10000 for intervals)
```

`evaluate.sh <task> <backbone>` scores the `base` and `refgap` outputs of one cell against the benchmark, and
`eval/collect_scores.py` writes the per-clip scores in the same format as `results/paper_scores/*.json`, so
`make_table.py` works on your scores and on ours alike.

| Column | Metric | Script |
|---|---|---|
| Head swap ID / Kpt / LPIPS | AdaFace cosine to GT, MediaPipe keypoint error, whole-frame LPIPS | `eval/metrics_compare.sh` (`eval/lib/*`) |
| Head swap Repl. | output face closer to the reference than to the input person | `eval/tasks/hs_changed.py`, `hs_changed_video.py` |
| Face swap ID | AdaFace cosine to the reference shown to the model | `eval/tasks/eval_ffpp_ref.py` |
| Face swap Repl. / Retr. | gallery nearest neighbour (no longer the target / is the source) | `eval/tasks/eval_ffpp_dump.py` |
| Face swap Kpt / LPIPS | MediaPipe keypoints vs. input; LPIPS outside the face | `eval/lib/eval_mediapipe.py`, `eval/tasks/ffpp_quality.py` |
| Try-on DINO / LPIPS | DINOv2 garment similarity to the reference; LPIPS outside the dilated garment mask | `eval/tasks/eval_tryon_dino.py`, `eval_tryon_keep_pc.py` |
| Background DINO / LPIPS | DINOv2 background similarity to the scene; LPIPS inside the person mask | `eval/tasks/eval_taskswap.py` |

Confidence intervals (`--ci`) use a paired bootstrap clustered by subject / identity / garment / scene
(`lists/units.json`).

## 8. Protocol per task and backbone

All seeds are fixed (image backbones 0, VACE 2025, LoomVideo 0, JoyAI 42).

| Backbone | Head swap | Face swap | Try-on | Background swap | Layers |
|---|---|---|---|---|---|
| FLUX.2-klein-4B | middle frame, 512², 4 steps, cfg 1 | frame 16/33 | ViViD-90 frame map, 624×832 | frame 40/65 | 12–24 |
| FLUX.2-klein-base-4B | 50 steps, cfg 4 | same | same | same | all |
| OmniGen2 | 50 steps, text cfg 5, image cfg 2 | same | same | same | all |
| Qwen-Image-Edit-2509 | native ~1 MP grid, 20 steps, true-cfg 4 | native, 40 steps | native, 40 steps | native, 40 steps | all |
| Wan-VACE 1.3B | head-masked input, 121 frames, 30 steps | 33 frames | 65 frames | 65 frames | 15–29 |
| LoomVideo | 121 output frames at 24 fps, 50 steps | 512², src input | 640×832 | 512² | 15–29 |
| JoyAI-Video-Edit | 512² request (504² output), 2 steps, 121 frames | 33 frames | 624×832, 65 frames | 512², 65 frames | all |

Exact prompts, input folders and flags are in `scripts/generate.sh`.

## 9. Notes on exact reproduction

* **ffmpeg**: every video written by the data and scoring scripts is encoded with the ffmpeg bundled in imageio-ffmpeg 0.6.0
  (ffmpeg 7.0.2, linked by `setup.sh envs` and put on `PATH` by `scripts/env.sh`), with the x264 thread count pinned to the
  value the paper files record (x264 output depends on it; `lists/ffpp_x264_threads.txt` lists three FF++ pairs that were
  encoded with a different count). Other ffmpeg builds or thread counts give slightly different pixels.
* All runs use fixed seeds and the pinned versions above, but generation is not bit-exact: JoyAI and OmniGen2 differ
  slightly even between two runs on the same GPU (in our test, mean |Δ| of 0.6–2.4/255 per pixel for most clips, up to
  ~15/255 for one background-swap image), and other GPUs, drivers or kernels add to this. A full re-run reproduces
  Table 1 up to small differences. Our per-clip scores (`results/paper_scores`) are the reference: they reproduce every
  cell of Table 1 except the two noted below.
* **Try-on non-garment LPIPS of JoyAI and LoomVideo**: Table 1 pools all frames of all clips (.099→.101 and .105→.105);
  our per-clip scores average each clip first (.098→.099 and .107→.108). Both are computed on the same outputs,
  and Δ < .005 either way. `make_table.py` flags these two cells.
* **JoyAI head-swap base**: the paper's base videos were generated earlier without a fixed seed. `generate.sh` uses seed 42,
  the same as the RefGAP arm, so a re-run base differs slightly from ours.
* **JoyAI face-swap base** was generated with the hook installed at zero bias (`0,all,head`), not with the hook off. The two
  differ only by the unfused attention path. `generate.sh` uses the hook-off base.
* **OmniGen2 background swap**: the first 30 of the 150 clips used the wording "foreground subject" instead of "people" in
  the prompt, for both arms. `generate.sh` uses one prompt for all 150.
* **Image backbones, background swap**: the edited and scored frame is frame 40 (zero-based) of the 65-frame clip.
* **JoyAI head swap** is scored after a Lanczos resize from 504² to 512² and x264 CRF 16 for both arms (`evaluate.sh` does this).
* **LoomVideo** seeds its sampler per clip, but part of its randomness comes from the global RNG, which is set once per
  process. A clip's output therefore depends on which clips the same process generated before it. With the original
  processing order the outputs are bit-identical to ours; with a different sharding they differ slightly (about 2/255 per pixel).
* **LoomVideo head swap** resamples the 16 fps input to 24 fps. It is scored against a time-aligned ground truth
  (`data_prep/make_loom_aligned.py`, called by `evaluate.sh`).

## 10. Folder layout

Inside `code/`:

```
refgap/imgedit/   RefGAP hooks for diffusers/OmniGen2 backbones + head-swap entry points
refgap/tasks/     image-backbone face swap / background swap / try-on entry points
patches/          our changes to JoyAI-Video-Edit, LoomVideo, VACE (applied by scripts/setup.sh)
third_party/      pinned upstream code (git submodules, filled by scripts/setup.sh code)
scripts/          env.sh, setup.sh, download_models.sh, prepare_data.sh, generate.sh, evaluate.sh
eval/             metric suite (metrics_compare.sh, lib/, tasks/), collect_scores.py, make_table.py, layer_rule.py
data_prep/        benchmark builders (build_benchmarks.py: try-on + background swap; build_ffpp*.py: FF++; original_selection/: how the clips were picked)
lists/            clip lists, garment pairs, scenes, edited frames, bootstrap clustering units
results/          paper_scores/: our per-clip scores and the numbers of Table 1; paper_profiles.json: our layer profiles
envs/             exact package versions of every environment
```

The project page (`index.html`, `assets/`) lives at the root of the repository.

## Citation

```bibtex
@misc{wang2026mindrefgapcorrectingreference,
      title={Mind the RefGAP: Correcting Reference Attention in Diffusion-Based Visual Editing},
      author={Yanan Wang and Shengcai Liao and Guangyi Liu and Xiaodan Liang},
      year={2026},
      eprint={2609.35708},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2609.35708},
}
```

Our code is released for research use. Each submodule keeps its own license, and model weights and datasets
follow their original terms (FLUX.2-klein, Qwen-Image, Wan, LoomVideo, JoyAI, FaceForensics++, ViViD, SUN397, HeadSwapBench).

---

<a id="中文说明"></a>
# 中文说明

[English](#mind-the-refgap-correcting-reference-attention-in-diffusion-based-visual-editing) | **中文**

RefGAP 是一种免训练的参考注意力校正方法，用于参考图引导的编辑模型。实现上是一个注意力 hook：编辑区的 query 对参考图 token 的注意力加一个偏置，偏置大小随该层参考注意力的缺口而变（γ_edit = 0.6）；其余 query 做反向校正（γ_keep = 0.8）。作用的层段由一条固定规则决定。论文中七个骨干、四个任务全部使用这两个常数。

`code/` 目录**只包含我们自己的代码**：RefGAP hook、各骨干的补丁，以及生成、评测和数据预处理脚本。各骨干的官方代码以 git 子模块形式引入，子模块来自我们 fork 的仓库，并锁定在论文使用的 commit 上，因此上游仓库后续的更新或删除不会影响复现。项目主页是根目录下的 `index.html` 和 `assets/`。下文命令都在 `code/` 目录下运行，路径也相对于它。

## 0. 快速开始：用我们的逐条分数复现主表

```bash
git clone https://github.com/Yanan-Wang-cs/RefGAP && cd RefGAP/code
pip install numpy
python eval/make_table.py               # 由 results/paper_scores 输出主表，并逐格与论文核对（见第 9 节）
python eval/make_table.py --ci 10000    # 另加按聚类配对 bootstrap 的 95% 区间（附录 supp_main_ci）
```

## 1. 我们的结果

`results/paper_scores/{headswap,faceswap,tryon,bgswap}.json` 是主表每一格背后的逐条分数（七个骨干，两个臂：`base` = 原模型，`refgap` = 加 RefGAP），`paper_table.json` 是论文里印出的数字，bootstrap 的聚类单元（人物 / 身份 / 服装 / 场景）在 `lists/units.json`。

生成的视频和图像不公开（画面里是测试集来源中的真人），示例见[项目主页](https://yanan-wang-cs.github.io/RefGAP/)。想端到端核对我们的数字，可以按第 2–6 节重新生成任意格子，按第 7 节打分，再与我们的逐条分数比较：

```bash
python eval/make_table.py --scores outputs/scores       # 你自己跑出的主表，并与论文逐格核对
```

## 2. 代码与环境

测试环境为 Linux + NVIDIA A100 80GB，CUDA 驱动 ≥ 12.4（LoomVideo/Qwen 环境需 ≥ 13.0），需要 [uv](https://docs.astral.sh/uv/) 和 conda（JoyAI 环境，以及编译 flash-attn 用的 CUDA 13 编译器）。每个生成进程占一张卡。

```bash
git clone https://github.com/Yanan-Wang-cs/RefGAP && cd RefGAP/code
bash scripts/setup.sh code     # 拉取锁定 commit 的子模块，并打上 patches/*.patch
bash scripts/setup.sh envs     # 建 uv 环境：omnigen2、loom、vace、eval、eval_mediapipe（精确版本见 envs/*.txt）
bash scripts/setup.sh joyai    # JoyAI-Video-Edit 的 conda 环境，并编译 joyomni_ops（A100 用 CUDA_ARCHS=80，H100 用 90）
```

所有路径都在 `scripts/env.sh` 中设置，默认放在 `code/` 下（`data/`、`models/`、`outputs/`、`.venvs/`）。需要改位置时，在运行脚本前 export `REFGAP_DATA`、`REFGAP_HSB`、`REFGAP_MODELS`、`REFGAP_WEIGHTS`、`REFGAP_OUT` 或 `REFGAP_VENVS` 即可。如果 conda 报 `libmamba` 求解器错误，加 `CONDA_SOLVER=classic` 运行。各环境的用途和版本见英文部分第 2 节的表。

## 3. 模型下载

```bash
bash scripts/download_models.sh                 # 按论文所用的版本号下载全部模型
bash scripts/download_models.sh vace eval       # 也可以只下其中几个：klein kleinb omnigen2 qwen vace loom joyai eval
```

FLUX.2-klein 系列需要先在 Hugging Face 页面上同意许可，并 `hf auth login`。各模型的 HF 地址和锁定的版本号见英文部分第 3 节的表。

打分权重（`download_models.sh eval`，下载后按 md5 校验）：AdaFace IR-50 MS1MV2 来自 [AdaFace 官方链接](https://github.com/mk-minchul/AdaFace#pretrained-models)，MediaPipe [人脸关键点模型](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)来自 Google 官方地址；DINOv2 ViT-B/14、LPIPS、insightface `buffalo_l` 检测器在首次使用时由各自的包自动下载。主表只用 AdaFace；附录里的 ArcFace 列需要另备 IResNet-100 ArcFace 权重（`$REFGAP_WEIGHTS/arcface_iresnet100.pt`）并设 `USE_ARCFACE=1`。RefGAP 免训练，不改任何模型权重。

## 4. 数据下载

| 任务 | 测试集 | 来源 | 获取方式 |
|---|---|---|---|
| 换头 | HeadSwapBench 测试集 1040 条 + 验证集 40 条，含 RefGAP 用的头部 mask | [yananwang-MBZUAI/HeadSwapBench](https://huggingface.co/datasets/yananwang-MBZUAI/HeadSwapBench)（需申请） | `bash scripts/prepare_data.sh hsb` |
| 换脸 | FF++ FaceSwap 官方配对，1000 对，以人脸为中心裁成 512²，33 帧 | [FaceForensics++](https://github.com/ondyari/FaceForensics)（需申请） | 把 c23 的 `original` 和 `FaceSwap` 下载到 `data/benchmarks/FFpp`，然后 `bash scripts/prepare_data.sh ffpp` |
| 换装 | ViViD 90 条（每类 30 条），参考服装在同类内打乱配对 | [ViViD](https://huggingface.co/datasets/alibaba-yuanjing-aigclab/ViViD)（32 GB 压缩包） | `bash scripts/prepare_data.sh tryon` |
| 换背景 | HeadSwapBench 测试集中 150 条静态单人片段 × 30 张 SUN397 场景 | HeadSwapBench + [SUN397](https://huggingface.co/datasets/tanganke/sun397)（9 个测试分片，3.6 GB） | `bash scripts/prepare_data.sh bg`（在 `hsb` 之后） |

HeadSwapBench 申请通过后运行 `hf auth login`。`prepare_data.sh hsb` 会把它解压到一个平铺目录（`$REFGAP_HSB`：`inpaint/ gt_frames/ ref/ gt_masks/ inpaint_head_mask/ ref_head_mask/ vace_input/ vace_mask/ bgswap150_person_mask/`）；已经下载过的话，用 `HSB_LOCAL=<目录>` 指定即可。

每个测试集包含哪些片段、服装怎么配对、编辑哪一帧、用哪张场景图，都由 `lists/` 下的文件固定，`data_prep/build_benchmarks.py` 从原始数据一次构建换装和换背景集。`prepare_data.sh ffpp` 重建 FF++ 配对，并检查配对列表是否与 `lists/ffpp_crop1000.txt` 一致。使用锁定的 ffmpeg（第 2 节）时，四个测试集的每个文件都与论文所用的逐字节一致（我们按上面的步骤从头跑过一遍核对）。当初挑选片段用的脚本保留在 `data_prep/original_selection/` 供参考，复现测试集不需要它们。

## 5. 代码改动

### 5.1 RefGAP hook（各骨干相同）

在每个被 hook 的注意力层里，把 key 分成参考图 token（K_ref）和其余 token（K_rest），分别做一次 flash-attention，保留两边的 log-sum-exp，再按单次 softmax 的结果精确合并：

```
logit_ρ   = LSE_ref − LSE_rest                    # 逐 query；ρ = sigmoid(logit_ρ) = 落在参考图上的注意力质量
ρ_edit    = 编辑区 query 的 ρ 均值                 # 逐层、逐步
ρ_keep    = 其余输出 query 的 ρ 均值
b_edit    = γ_edit · log(1 / ρ_edit)   加在编辑区 query 上      （γ_edit = 0.6，截断到 [0, 8]）
b_keep    = −γ_keep · log(1 / ρ_keep)  加在其余输出 query 上    （γ_keep = 0.8）
LSE_ref' = LSE_ref + b ；out = w_rest·O_rest + w_ref·O_ref，w = 对 (LSE_rest, LSE_ref') 做 softmax
```

除模型自身的张量外，唯一的输入是输出上编辑区的 mask（头 / 脸 / 服装 / 背景，来自测试集），缩放到 token 网格。配置字符串为空时 hook 不生效，模型按原样运行。除层段外，所有骨干的配置字符串相同（`scripts/env.sh` 的 `refgap_cfg`）：

```
0,<layers>,head,tmode=powerlayer,gamma=0.6,rneg=0.8      # gamma = γ_edit，rneg = γ_keep
layers：klein → 后半层（12–24 块）；vace、loom → 15–29；kleinb、omnigen2、qwen、joyai → 全部层   （选层规则，见 5.3 节）
```

各 hook 从一个环境变量读配置：`FLUX2_STEER`、`OMNI_STEER`、`QWEN_STEER`、`EDIT_STEER`（图像骨干的任务脚本）、`VACE_STEER`、`LOOM_STEER`；JoyAI 服务端从文件读（`JOY_STEER_FILE`）。hook 里还保留了消融和 rebuttal 基线用到的选项（常数偏置 `b`、`tau`、`cfix`、`saas`、`kvedit`、`dip`、`diag=` 诊断输出），默认都不生效。

### 5.2 各骨干的改动

| 骨干 | 上游（锁定的 fork） | 我们的文件 | 改了什么 |
|---|---|---|---|
| FLUX.2-klein / klein-base | `diffusers`（版本锁定在 `envs/omnigen2.txt`） | `refgap/imgedit/flux2_steer.py`、`flux2_klein_headswap.py` | hook 替换双流块和单流块的注意力处理器；入口脚本编辑中间帧 |
| OmniGen2 | [RefGAP_OmniGen2](https://github.com/Yanan-Wang-cs/RefGAP_OmniGen2) ← [VectorSpaceLab/OmniGen2](https://github.com/VectorSpaceLab/OmniGen2) `18e6f9d5` | `refgap/imgedit/omnigen2_steer.py`、`omnigen2_headswap.py` | 上游代码不改；加载模型时由 hook 替换 transformer 的注意力处理器 |
| Qwen-Image-Edit-2509 | `diffusers`（版本锁定在 `envs/loom.txt`） | `refgap/imgedit/qwen_steer.py`、`qwen_edit_headswap.py` | hook 挂在联合注意力上；原生约 1MP 分辨率 |
| 图像骨干的任务脚本 | — | `refgap/imgedit/imgedit_backends.py`、`refgap/tasks/edit_task_{swap,tryon}.py` | 四个图像骨干共用的加载器；换脸 / 换背景 / 换装入口 |
| Wan-VACE 1.3B | [RefGAP_VACE](https://github.com/Yanan-Wang-cs/RefGAP_VACE) ← [ali-vilab/VACE](https://github.com/ali-vilab/VACE) `48eb44f1`；Wan2.1 用 [RefGAP_Wan2.1](https://github.com/Yanan-Wang-cs/RefGAP_Wan2.1) `9737cba9`（未改） | `patches/VACE.patch` | 新增 `vace/vace_steer.py`（hook）；`vace/models/wan/wan_vace.py` 把编辑区 mask 传给 hook；新增批量脚本 `vace/directswap_swap_generation.py` |
| LoomVideo | [RefGAP_LoomVideo](https://github.com/Yanan-Wang-cs/RefGAP_LoomVideo) ← [Multimedia-Semantic-Analytics-Lab/LoomVideo](https://github.com/Multimedia-Semantic-Analytics-Lab/LoomVideo) `5d196bbe` | `patches/LoomVideo.patch` | 新增 `src/models/transformers/loom_steer.py`（hook），在 `loomvideo.py`、`wan22.py` 中调用；新增批量脚本 `scripts/inference/generate_batch.py` |
| JoyAI-Video-Edit | [RefGAP_JoyAI-Video-Edit](https://github.com/Yanan-Wang-cs/RefGAP_JoyAI-Video-Edit) ← [jd-opensource/JoyAI-Video-Edit](https://github.com/jd-opensource/JoyAI-Video-Edit) `05466236` | `patches/JoyAI-Video-Edit.patch` | hook 在 `deploy/xvideo/models/dit/dit.py`（每个请求从文件读配置和 mask）；去掉 FP8/SageAttention 以在 A100 上编译运行（`setup_env.sh`、`deploy/.env.local`、`deploy/run_server.sh`）；按锁定版本下载权重（`dl_weights.py`）；批量 websocket 客户端 `bench/ws_client.py`、`bench/serve_joyai.sh` |
| AdaFace（指标） | [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) `c60eaa78` | — | 未改 |

`scripts/setup.sh code` 会把每个子模块检出到上表的 commit（fork 上打了 tag `refgap_v1`，VACE 的 tag 是 `refgap-v1`），并打上补丁。视频骨干的具体改动直接看 `patches/` 下对应的 `.patch` 文件。

### 5.3 选层规则

各骨干之间唯一不同的设置是作用的层，它不是调出来的：用原模型跑一遍测量，再由固定规则（论文第 3 节）决定。`profile` 臂运行原模型，hook 打开但所有层偏置为 0，在 40 条换头验证集上记录每层每步的 ρ_edit 和 ρ_keep：

```bash
GPU=0 bash scripts/generate.sh headswap klein profile        # -> $REFGAP_OUT/headswap/klein/profile/diag/<clip>.json
python eval/layer_rule.py $REFGAP_OUT/headswap/klein/profile/diag
python eval/layer_rule.py --paper                             # 我们的七个剖面（results/paper_profiles.json）
```

`layer_rule.py` 先对每层按步平均、再按片段平均，计算 B = max_l ρ_edit(l) / (ρ_keep(l) + 1e-6) 和 b̄ = mean_l log(1 / ρ_edit(l))。B ≥ 2.7 或 b̄ ≥ 3.7 时只修正后半层，否则修正全部层。脚本会打印可直接填进 `scripts/env.sh` 中 `refgap_cfg` 的配置串。七个骨干的结果见英文部分 5.3 节的表，与论文所用层集一致。（JoyAI 例外：我们当时的诊断每条片段只记录了 16 个时间块中的前两个；发布的 hook 记录全部时间块，同样 40 条上得到 B = 1.46、b̄ = 3.04，仍远低于两个阈值，层集（全部层）不变。）

**接入新的编辑模型**：参照上面的 hook 写一个，需要做到：(1) 把注意力的 key 分成参考图 token 和其余 token；(2) 按 5.1 节对每个 query 算 logit_ρ；(3) 把 b_edit / b_keep 加到参考图 logit 上；(4) 设 `diag=<dir>` 时每条片段写一个 json：`{"layers": {"<层号>": {"edit": [每次调用的 ρ_edit], "rest": [每次调用的 ρ_keep]}}}`。然后在验证集上跑一次 profile，运行 `layer_rule.py`，使用它打印的配置。γ_edit、γ_keep 和两个阈值都不变。论文里三个未参与标定的模型（VACE、Qwen-Image-Edit、OmniGen2）就是这样接入的。

## 6. 生成

```bash
source scripts/env.sh
# 一个格子 = 任务 × 骨干 × 臂（base = 原模型，refgap = 加 RefGAP；profile = 选层规则，见 5.3 节）
GPU=0 bash scripts/generate.sh headswap joyai refgap
GPU=1 bash scripts/generate.sh headswap joyai base
# 一个格子分到多张卡上跑（轮转分片；每片用不同的 PORT）
for k in 0 1 2 3; do GPU=$k PORT=$((29500+k)) SHARD=$k/4 bash scripts/generate.sh faceswap vace refgap & done; wait
```

任务：`headswap faceswap tryon bgswap`；骨干：`joyai loom vace klein kleinb omnigen2 qwen`。输出写到 `$REFGAP_OUT/<task>/<backbone>/<arm>/`。已生成的片段会自动跳过，中断后重新运行同一条命令即可续跑；`LIST=<文件>` 只跑其中一部分。跑全表的循环见英文部分第 6 节。

## 7. 评测

```bash
GPUS="0 1" bash scripts/evaluate.sh headswap joyai   # 给两个臂打分，并写入 $REFGAP_OUT/scores/headswap.json
python eval/make_table.py --scores $REFGAP_OUT/scores   # 你自己的主表，并与论文逐格核对（加 --ci 10000 输出区间）
```

`evaluate.sh <task> <backbone>` 对一个格子的 `base`、`refgap` 两个臂打分，`eval/collect_scores.py` 把逐条分数写成与 `results/paper_scores/*.json` 相同的格式，所以 `make_table.py` 对你自己的分数和我们的分数都适用（`--scores outputs/scores`）。每一列对应的指标和脚本见英文部分第 7 节的表。置信区间（`--ci`）用按人物 / 身份 / 服装 / 场景聚类的配对 bootstrap（`lists/units.json`）。

## 8. 各任务、各骨干的设置

见英文部分第 8 节的表格。各任务的 prompt、输入目录和参数都写在 `scripts/generate.sh` 里。随机种子固定：图像骨干为 0，VACE 为 2025，LoomVideo 为 0，JoyAI 为 42。

## 9. 精确复现的说明

* **ffmpeg**：数据和打分脚本写出的所有视频都用 imageio-ffmpeg 0.6.0 自带的 ffmpeg 7.0.2 编码（`setup.sh envs` 建好链接，`scripts/env.sh` 加进 `PATH`），x264 线程数固定为论文文件里记录的值（x264 的输出与线程数有关；`lists/ffpp_x264_threads.txt` 列出了三对用不同线程数编码的 FF++ 片段）。换别的 ffmpeg 版本或线程数，像素会有细微差别。
* 所有生成都使用固定种子和上面锁定的版本，但生成并不逐比特一致：JoyAI 和 OmniGen2 即使在同一张卡上跑两次也有细微差别（我们的测试中，多数片段平均每像素 |Δ| 为 0.6–2.4/255，个别换背景图像约 15/255），换 GPU、驱动或算子实现后差别还会更大。所以完整重跑得到的主表会有很小的出入。以我们的逐条分数（`results/paper_scores`）为准：除下面注明的两格外，它能还原主表的每一格。
* **JoyAI、LoomVideo 换装的非服装区 LPIPS**：论文主表的数是把所有片段的所有帧放在一起平均（.099→.101 和 .105→.105）；我们的逐条分数先对每条片段求均值，再对片段平均（.098→.099 和 .107→.108）。两者基于同一批生成结果，两种口径下的 Δ 都小于 .005。`make_table.py` 会单独标出这两格。
* **JoyAI 换头 base**：论文中的 base 视频是更早生成的，当时没有固定种子。`generate.sh` 用的是种子 42（与 RefGAP 臂相同），所以重跑得到的 base 与我们的会略有不同。
* **JoyAI 换脸 base**：当时是在装上 hook、偏置为 0（`0,all,head`）的状态下生成的，不是完全关掉 hook，两者只差注意力是否走融合算子。`generate.sh` 用的是关掉 hook 的 base。
* **OmniGen2 换背景**：150 条里前 30 条的 prompt 用的是 "foreground subject"，其余是 "people"，两个臂一致。`generate.sh` 对 150 条统一用同一个 prompt。
* **图像骨干换背景**：编辑并评测的是 65 帧中的第 40 帧（从 0 开始计）。
* **JoyAI 换头**：模型输出 504²，打分前两个臂都用 Lanczos 缩放到 512² 并用 x264 CRF 16 重新编码（`evaluate.sh` 会自动处理）。
* **LoomVideo**：采样器每条片段都会用种子重新初始化，但还有一部分随机数取自全局随机状态，而全局状态每个进程只设一次。所以一条片段的输出，取决于同一进程里在它之前生成了哪些片段。按原来的处理顺序重跑，结果与我们的逐比特一致；分片方式不同时会有细微差别（平均每像素约 2/255）。
* **LoomVideo 换头**：模型把 16 fps 的输入重采样为 24 fps，所以对照的是按时间对齐的 GT（`data_prep/make_loom_aligned.py`，由 `evaluate.sh` 调用）。

## 10. 目录结构

见英文部分第 10 节。项目主页（`index.html`、`assets/`）在仓库根目录。

## 引用与许可

引用格式见英文部分。我们的代码仅供研究使用；各子模块保留各自的许可，模型权重和数据集遵循其原始条款。
