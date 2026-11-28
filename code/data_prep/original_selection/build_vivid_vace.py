# -*- coding: utf-8 -*-
"""ViViD → VACE swap_anything 输入 (换装): src_video = 原视频 (衣服区域按 cloth_mask 涂黑), src_mask = cloth_mask (白=重绘), ref = 衣服图 (_in_xl.jpg).
paired: ref = 自己的衣服 (test_pairs 同名); unpaired: ref = test_pairs 里配对的另一件. 取前 N 帧 (默认 65 = 4n+1), 分辨率保持 624x832 (VACE 会按 480*832 面积 letterbox).
用法: python build_vivid_vace.py --out DIR [--list vivid_s.txt] [--per-cat 60] [--frames 65] [--mode paired|unpaired]"""
import os, argparse, cv2, numpy as np, subprocess, tempfile
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--list", default=None); ap.add_argument("--per-cat", type=int, default=60)
ap.add_argument("--frames", type=int, default=65); ap.add_argument("--mode", default="paired"); ap.add_argument("--dilate", type=int, default=9); a = ap.parse_args()
R = os.environ["REFGAP_DATA"] + "/benchmarks/ViViD/ViViD"
for sub in ["vace_input", "vace_mask", "ref", "src", "cloth_mask"]: os.makedirs(f"{a.out}/{sub}", exist_ok=True)
def read(p, n, gray=False):
    c = cv2.VideoCapture(p); fs = []
    while len(fs) < n:
        ok, f = c.read()
        if not ok: break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if gray else f)
    c.release(); return fs
def write(p, frames, fps=25):
    tmp = tempfile.mkdtemp()
    for i, f in enumerate(frames): cv2.imwrite(f"{tmp}/{i:05d}.png", f)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", p], check=True); subprocess.run(["rm", "-rf", tmp])
sel = None
if a.list: sel = set(l.strip().split()[0].replace(".mp4", "").replace("_detail", "") for l in open(a.list) if l.strip())
names = []; k = np.ones((a.dilate, a.dilate), np.uint8)
for cat in ["upper_body", "lower_body", "dresses"]:
    n_cat = 0
    for line in open(f"{R}/{cat}/test_pairs.txt"):
        vid, cloth = line.split(); vid_id = vid.replace("_detail.mp4", ""); cloth_id = cloth.replace("_in_xl.jpg", "")
        if sel is not None and vid_id not in sel: continue
        if a.mode == "paired": cloth_id = vid_id
        name = f"{cat}__{vid_id}__{cloth_id}"
        if os.path.exists(f"{a.out}/vace_input/{name}.mp4"): names.append(name); n_cat += 1; continue
        src = read(f"{R}/{cat}/videos/{vid}", a.frames); cm = read(f"{R}/{cat}/agnostic_mask/{vid}", a.frames, gray=True)   # agnostic_mask = 逐帧人身上的衣服区域 (cloth_mask 是衣服图的 mask)
        ref = cv2.imread(f"{R}/{cat}/images/{cloth_id}_in_xl.jpg")
        if not src or not cm or ref is None: print("skip", name); continue
        T = min(len(src), len(cm)); T = (T - 1) // 4 * 4 + 1
        if T < 17: print("skip short", name); continue
        vin, vm, srcs, cms = [], [], [], []
        for i in range(T):
            m = (cm[i] > 127).astype(np.uint8) * 255; m = cv2.resize(m, (src[i].shape[1], src[i].shape[0])); md = cv2.dilate(m, k); f = src[i].copy(); f[md > 0] = 0
            vin.append(f); vm.append(cv2.cvtColor(md, cv2.COLOR_GRAY2BGR)); srcs.append(src[i]); cms.append(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
        cv2.imwrite(f"{a.out}/ref/{name}.jpg", ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write(f"{a.out}/vace_input/{name}.mp4", vin); write(f"{a.out}/vace_mask/{name}.mp4", vm); write(f"{a.out}/src/{name}.mp4", srcs); write(f"{a.out}/cloth_mask/{name}.mp4", cms)
        names.append(name); n_cat += 1; print("built", name, T, flush=True)
        if sel is None and n_cat >= a.per_cat: break
open(f"{a.out}/list.txt", "w").write("\n".join(names) + "\n"); print("total", len(names))
