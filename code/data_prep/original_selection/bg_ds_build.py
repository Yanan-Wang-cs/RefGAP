# -*- coding: utf-8 -*-
"""DirectSwap 测试集人物换背景集: --names 列表 → <out>/{src,person_mask,vace_input,vace_mask}/<n>.mp4 (前 65 帧 4n+1, 512x512), ref 从 bg_davis_static 的 30 张 SUN397 场景按序配对.
阶段1 (--stage cut): 只切 src (给 SAM3 用); 阶段2 (--stage build): 用 <out>/person_mask_raw/<n>.mp4 生成 person_mask/vace_input/vace_mask + ref + list.txt + pairs.json"""
import os, json, argparse, cv2, numpy as np, subprocess, tempfile, shutil
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--names", required=True); ap.add_argument("--stage", choices=["cut", "build"], required=True); ap.add_argument("--frames", type=int, default=65); ap.add_argument("--dilate", type=int, default=15); a = ap.parse_args()
D = os.environ["REFGAP_HSB"]; B = os.environ["REFGAP_DATA"] + "/benchmarks"
def frames(p, n):
    c = cv2.VideoCapture(p); fs = []
    while len(fs) < n:
        ok, f = c.read()
        if not ok: break
        fs.append(f)
    c.release(); return fs
def write(p, fr, fps=24):
    tmp = tempfile.mkdtemp()
    for i, f in enumerate(fr): cv2.imwrite(f"{tmp}/{i:05d}.png", f)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", p], check=True); subprocess.run(["rm", "-rf", tmp])
names = [l.strip() for l in open(a.names) if l.strip()]
if a.stage == "cut":
    os.makedirs(f"{a.out}/src", exist_ok=True)
    for n in names:
        if os.path.exists(f"{a.out}/src/{n}.mp4"): continue
        fr = frames(f"{D}/gt_frames/{n}.mp4", a.frames); T = (len(fr) - 1) // 4 * 4 + 1; write(f"{a.out}/src/{n}.mp4", fr[:T]); print("cut", n, T, flush=True)
else:
    for sub in ["person_mask", "vace_input", "vace_mask", "ref"]: os.makedirs(f"{a.out}/{sub}", exist_ok=True)
    refs = sorted(os.listdir(f"{B}/bg_davis_static/ref")); pairs = json.load(open(f"{B}/bg_davis_static/pairs.json")); old = json.load(open(f"{B}/bg_davis_static/pairs.json"))
    reflist = [l.strip() for l in open(f"{B}/bg_davis_static/list.txt") if l.strip()]; k = np.ones((a.dilate, a.dilate), np.uint8); out_pairs = {}; kept = []
    for i, n in enumerate(names):
        fr = frames(f"{a.out}/src/{n}.mp4", a.frames); mk = frames(f"{a.out}/person_mask_raw/{n}.mp4", a.frames)
        if len(mk) < len(fr): print("mask short", n, len(mk), len(fr)); continue
        vin, vm, pms = [], [], []
        for f, m in zip(fr, mk):
            m = (cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) > 127).astype(np.uint8) * 255; m = cv2.resize(m, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
            keep = cv2.dilate(m, k); bg = 255 - keep; fi = f.copy(); fi[bg > 0] = 0
            vin.append(fi); vm.append(cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)); pms.append(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
        write(f"{a.out}/vace_input/{n}.mp4", vin); write(f"{a.out}/vace_mask/{n}.mp4", vm); write(f"{a.out}/person_mask/{n}.mp4", pms)
        src_seq = reflist[len(kept) % len(reflist)]; shutil.copy(f"{B}/bg_davis_static/ref/{src_seq}.jpg", f"{a.out}/ref/{n}.jpg"); out_pairs[n] = old[src_seq]; kept.append(n); print("built", n, len(fr), flush=True)
    open(f"{a.out}/list.txt", "w").write("\n".join(kept) + "\n"); json.dump(out_pairs, open(f"{a.out}/pairs.json", "w"), indent=1); print("total", len(kept))
