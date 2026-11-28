# -*- coding: utf-8 -*-
"""Build the try-on and background-swap benchmarks of the paper from the original datasets.

    python data_prep/build_benchmarks.py tryon --vivid <dir with upper_body/ lower_body/ dresses/>
    python data_prep/build_benchmarks.py bg    --sun397 <dir with README.md and data/test-*.parquet>

tryon -> $REFGAP_DATA/benchmarks/vivid_unpaired90 (video backbones) and vivid_mid90 (image backbones)
bg    -> $REFGAP_DATA/benchmarks/bg_ds_static
The clips, garment pairs, edited frames and scenes are fixed by the files in lists/. The bg-swap person masks come with
HeadSwapBench ($REFGAP_HSB/bgswap150_person_mask, SAM3 'person' masks). Videos are re-encoded with libx264 CRF 12 (thread count pinned); with
the ffmpeg of the eval env (imageio-ffmpeg 0.6.0 = ffmpeg 7.0.2, put on PATH by scripts/env.sh) every file is
byte-identical to the one used in the paper.
"""
import os, io, re, json, argparse, subprocess, tempfile, shutil
import cv2, numpy as np

ROOT = os.environ["REFGAP_ROOT"]; L = f"{ROOT}/lists"; B = os.environ["REFGAP_DATA"] + "/benchmarks"


def read(p, n=10 ** 9, gray=False):
    c = cv2.VideoCapture(p); fs = []
    while len(fs) < n:
        ok, f = c.read()
        if not ok: break
        fs.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if gray else f)
    c.release(); return fs


def write(p, frames, fps):   # x264 output depends on its thread count: pinned to its automatic value on a large machine (height/32), as in every paper file
    tmp = tempfile.mkdtemp()
    for i, f in enumerate(frames): cv2.imwrite(f"{tmp}/{i:05d}.png", f)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png",
                    "-c:v", "libx264", "-threads", str(max(1, (frames[0].shape[0] + 15) // 16 // 2)), "-pix_fmt", "yuv420p", "-crf", "12", p], check=True)
    shutil.rmtree(tmp)


def check_ffmpeg():
    v = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
    if "7.0.2" not in v: print(f"[build] WARNING: {v!r}; the paper used ffmpeg 7.0.2 (source scripts/env.sh), files will differ slightly")


def tryon(vivid):
    """ViViD test clips: first 65 frames at 624x832; garment region = ViViD agnostic mask (not dilated); reference = garment image of
    another clip of the same category (lists/vivid_unpaired_pairs.json); image backbones edit one frame per clip."""
    names = [l.strip().replace(".mp4", "") for l in open(f"{L}/vivid_unpaired90.txt") if l.strip()]
    pairs = json.load(open(f"{L}/vivid_unpaired_pairs.json")); fidx = dict(l.split() for l in open(f"{L}/vivid_mid90_frame_idx.txt") if l.strip())
    O, M = f"{B}/vivid_unpaired90", f"{B}/vivid_mid90"
    for d in ("src", "cloth_mask", "vace_input", "vace_mask", "ref"): os.makedirs(f"{O}/{d}", exist_ok=True)
    for d in ("src", "mask", "ref"): os.makedirs(f"{M}/{d}", exist_ok=True)
    vids = {}
    for cat in ("upper_body", "lower_body", "dresses"):
        for line in open(f"{vivid}/{cat}/test_pairs.txt"):
            v = line.split()[0]; vids[(cat, v.replace("_detail.mp4", ""))] = v
    k = np.ones((1, 1), np.uint8)          # the paper set was built with --dilate 1: VACE mask = garment mask
    for n in names:
        cat, vid_id, _ = n.split("__"); v = vids[(cat, vid_id)]
        if not os.path.exists(f"{O}/vace_input/{n}.mp4"):
            src = read(f"{vivid}/{cat}/videos/{v}", 65); cm = read(f"{vivid}/{cat}/agnostic_mask/{v}", 65, gray=True)
            T = (min(len(src), len(cm)) - 1) // 4 * 4 + 1; vin, vm, cms = [], [], []
            for i in range(T):
                m = (cm[i] > 127).astype(np.uint8) * 255; m = cv2.resize(m, (src[i].shape[1], src[i].shape[0])); md = cv2.dilate(m, k)
                f = src[i].copy(); f[md > 0] = 0; vin.append(f); vm.append(cv2.cvtColor(md, cv2.COLOR_GRAY2BGR)); cms.append(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
            write(f"{O}/vace_input/{n}.mp4", vin, 25); write(f"{O}/vace_mask/{n}.mp4", vm, 25)
            write(f"{O}/src/{n}.mp4", src[:T], 25); write(f"{O}/cloth_mask/{n}.mp4", cms, 25)
        pc, pv, _ = pairs[n].split("__")
        ref = cv2.imread(f"{vivid}/{pc}/images/{pv}_in_xl.jpg"); cv2.imwrite(f"{O}/ref/{n}.jpg", ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
        i = int(fidx[n]); c = cv2.VideoCapture(f"{O}/src/{n}.mp4"); c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, s = c.read(); c.release()
        cv2.imwrite(f"{M}/src/{n}.jpg", s, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f"{M}/mask/{n}.png", (read(f"{O}/cloth_mask/{n}.mp4", gray=True)[i] > 127).astype(np.uint8) * 255)
        shutil.copy(f"{O}/ref/{n}.jpg", f"{M}/ref/{n}.jpg"); print("tryon", n, flush=True)
    open(f"{O}/list.txt", "w").write("".join(f"{n}.mp4\n" for n in names)); json.dump({n: pairs[n] for n in names}, open(f"{O}/pairs.json", "w"), indent=1)
    open(f"{M}/list.txt", "w").write("".join(f"{n}\n" for n in names)); shutil.copy(f"{L}/vivid_mid90_frame_idx.txt", f"{M}/frame_idx.txt")
    print("tryon: built", len(names), "clips ->", O, M)


def sun397_scenes(sun, want):
    """The scene images, extracted exactly as when the benchmark was made: SUN397 test shards in sorted order, landscape
    images (w >= 1.2 h, w >= 400) of the background-like classes, the first 12 per class named <class>__<k>.jpg (PIL q95),
    then re-saved by OpenCV at q95."""
    import pyarrow.parquet as pq
    from PIL import Image
    rd = open(f"{sun}/README.md").read(); cls = [l.split(":", 1)[1].strip().strip("'\"") for l in rd.splitlines() if re.match(r"\s+'\d+':", l)]
    keep = {"beach","coast","forest path","forest road","mountain","mountain snowy","park","campus","plaza","street","alley","bridge","field cultivated","field wild","lake natural","river","desert sand","garden","harbor","highway","lawn","pasture","playground","skyscraper","valley","boardwalk","courtyard","living room","office","kitchen","classroom","library indoor","corridor","lobby","museum indoor","restaurant","gymnasium indoor","stadium football","parking lot","subway station platform","train station platform","waterfall","wheat field","yard","sky","cliff","canyon","butte","creek","ocean","formal garden","golf course","hayfield","ice skating rink outdoor","market outdoor","marsh","pier","promenade","rainforest","rice paddy","ruin","snowfield","swamp","vineyard","volcano","windmill","amphitheater","aqueduct","castle","church outdoor","construction site","crosswalk","driveway","fountain","gas station","hotel outdoor","house","lighthouse","motel","patio","picnic area","railroad track","residential neighborhood","schoolhouse","shopfront","supermarket","tower","village","water tower"}
    per, out = {}, {}
    for f in sorted(os.listdir(f"{sun}/data")):
        t = pq.read_table(f"{sun}/data/{f}").to_pydict()
        for im, l in zip(t["image"], t["label"]):
            cn = cls[l]
            if cn not in keep or per.get(cn, 0) >= 12: continue
            pil = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
            if pil.width < pil.height * 1.2 or pil.width < 400: continue
            per[cn] = per.get(cn, 0) + 1; name = f"{cn.replace(' ', '_')}__{per[cn]}.jpg"
            if name in want:
                buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=95)
                out[name] = cv2.imencode(".jpg", cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    miss = sorted(set(want) - set(out))
    if miss: raise SystemExit(f"[build] scenes not found in {sun}: {miss}")
    return out


def bg(sun):
    """150 static single-person HeadSwapBench test clips (first 65 frames, 512x512), person = SAM3 mask, edit region =
    everything outside the person mask dilated by 15 px; reference = one of 30 SUN397 scenes (lists/bgswap150_scenes.json)."""
    H = os.environ["REFGAP_HSB"]; names = [l.strip() for l in open(f"{L}/bgswap150.txt") if l.strip()]
    scene = json.load(open(f"{L}/bgswap150_scenes.json")); O = f"{B}/bg_ds_static"
    for d in ("src", "person_mask", "vace_input", "vace_mask", "ref"): os.makedirs(f"{O}/{d}", exist_ok=True)
    img = sun397_scenes(sun, set(scene[n] for n in names)); k = np.ones((15, 15), np.uint8)
    for n in names:
        if not os.path.exists(f"{O}/src/{n}.mp4"):
            fr = read(f"{H}/gt_frames/{n}.mp4", 65); write(f"{O}/src/{n}.mp4", fr[:(len(fr) - 1) // 4 * 4 + 1], 24)
        fr = read(f"{O}/src/{n}.mp4", 65); mk = read(f"{H}/bgswap150_person_mask/{n}.mp4", 65)
        if len(mk) < len(fr): raise SystemExit(f"[build] person mask of {n} has {len(mk)} < {len(fr)} frames")
        vin, vm, pms = [], [], []
        for f, m in zip(fr, mk):
            m = (cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) > 127).astype(np.uint8) * 255; m = cv2.resize(m, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
            bgm = 255 - cv2.dilate(m, k); fi = f.copy(); fi[bgm > 0] = 0
            vin.append(fi); vm.append(cv2.cvtColor(bgm, cv2.COLOR_GRAY2BGR)); pms.append(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
        write(f"{O}/vace_input/{n}.mp4", vin, 24); write(f"{O}/vace_mask/{n}.mp4", vm, 24); write(f"{O}/person_mask/{n}.mp4", pms, 24)
        open(f"{O}/ref/{n}.jpg", "wb").write(img[scene[n]]); print("bg", n, flush=True)
    open(f"{O}/list.txt", "w").write("".join(f"{n}\n" for n in names)); json.dump({n: scene[n] for n in names}, open(f"{O}/pairs.json", "w"), indent=1)
    print("bg: built", len(names), "clips ->", O)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["tryon", "bg"]); ap.add_argument("--vivid"); ap.add_argument("--sun397"); a = ap.parse_args()
    check_ffmpeg()
    tryon(a.vivid) if a.what == "tryon" else bg(a.sun397)
