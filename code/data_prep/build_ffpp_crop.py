# -*- coding: utf-8 -*-
"""FF++ 换脸 "大脸" 子集: 前 N 对, 按 person_mask(脸区椭圆) 的中位框取固定正方窗 (边长 = 2×脸高, 脸约占 1/4 面积), 缩放到 512×512.
输出 <set>_crop/{src,vace_mask,vace_input}/<pair>.mp4 (同一窗口裁剪), ref/gallery 链接到中性参考集. 用法: python build_ffpp_crop.py [N=100] [scale=2.0]"""
import os, sys, cv2, numpy as np, subprocess, tempfile, shutil
S = os.environ.get("FFPP_SET", os.environ["REFGAP_DATA"] + "/benchmarks/ffpp_faceswap"); C = S + "_crop"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 100; SC = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
for d in ["src", "vace_mask", "vace_input"]: os.makedirs(f"{C}/{d}", exist_ok=True)
for d in ["ref", "gallery"]:
    if not os.path.exists(f"{C}/{d}"): os.symlink(f"{S}_neutral/{d}" if d == "ref" else f"{S}/{d}", f"{C}/{d}")
def frames(p):
    c = cv2.VideoCapture(p); fps = c.get(cv2.CAP_PROP_FPS) or 25; out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(f)
    return out, fps
def write(p, fr, fps):
    tmp = tempfile.mkdtemp()
    for i, f in enumerate(fr): cv2.imwrite(f"{tmp}/{i:05d}.png", f)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png", "-c:v", "libx264", "-threads", str(max(1, (fr[0].shape[0] + 15) // 16 // 2)), "-pix_fmt", "yuv420p", "-crf", "12", p], check=True); shutil.rmtree(tmp)
names = [l.strip() for l in open(f"{S}/list.txt") if l.strip()][:N]; kept = []
for n in names:
    if os.path.exists(f"{C}/src/{n}.mp4"): kept.append(n); continue
    src, fps = frames(f"{S}/src/{n}.mp4"); pm, _ = frames(f"{S}/person_mask/{n}.mp4"); vm, _ = frames(f"{S}/vace_mask/{n}.mp4"); H, W = src[0].shape[:2]
    boxes = []
    for m in pm:
        ys, xs = np.where(m[..., 0] > 127)
        if len(ys) > 50: boxes.append((xs.min(), ys.min(), xs.max(), ys.max()))
    if not boxes: print("skip noface", n); continue
    b = np.median(np.array(boxes), 0); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; fh = b[3] - b[1]; side = int(min(max(SC * fh, 64), min(H, W)))
    x0 = int(np.clip(cx - side / 2, 0, W - side)); y0 = int(np.clip(cy - side / 2, 0, H - side))
    cr = lambda f: cv2.resize(f[y0:y0 + side, x0:x0 + side], (512, 512), interpolation=cv2.INTER_AREA)
    write(f"{C}/src/{n}.mp4", [cr(f) for f in src], fps); write(f"{C}/vace_mask/{n}.mp4", [cr(f) for f in vm], fps)
    vin = []
    for f, m in zip(src, vm): g = f.copy(); g[m[..., 0] > 127] = 0; vin.append(cr(g))
    write(f"{C}/vace_input/{n}.mp4", vin, fps); kept.append(n); print("built", n, "side", side, "face_h %.0f" % fh, "face frac %.2f" % ((fh / side) ** 2), flush=True)
open(f"{C}/list.txt", "w").write("\n".join(kept) + "\n"); print("CROP_DONE", len(kept))
