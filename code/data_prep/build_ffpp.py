# -*- coding: utf-8 -*-
"""FF++ 换脸集: 配对来自 FaceSwap 文件名 <tgt>_<src>.mp4; 目标 = originals/<tgt>.mp4 前 N 帧 (缩到 ≤832 长边, 16 倍数),
逐帧 insightface 脸区椭圆 mask 涂黑; ref = originals/<src>.mp4 帧 0 人脸裁剪; gallery/<src>.jpg 供 ID Retrieval.
输出 <out>/{vace_input,vace_mask,ref,src,person_mask,gallery}/... + list.txt. 用法: python build_ffpp.py --out DIR [--pairs 200] [--frames 33]"""
import os, sys, glob, argparse, cv2, numpy as np, subprocess, tempfile
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--pairs", type=int, default=200); ap.add_argument("--frames", type=int, default=33); ap.add_argument("--shard", default=None, help="k/n 并行分片 (分片进程不写 list.txt)"); ap.add_argument("--dilate", type=int, default=9); a = ap.parse_args()
F = os.environ["REFGAP_DATA"] + "/benchmarks/FFpp"
orig = glob.glob(f"{F}/original_sequences/youtube/c23/videos/*.mp4"); O = os.path.dirname(orig[0]) if orig else None
fsw = sorted(glob.glob(f"{F}/manipulated_sequences/FaceSwap/c23/videos/*.mp4"))
assert O and fsw, (len(orig), len(fsw))
import onnxruntime as ort
class _OneThread(ort.InferenceSession):   # one ORT thread per shard process; parallelism comes from the shards (NP in prepare_data.sh)
    def __init__(self, path, sess_options=None, **kw):
        so = sess_options or ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        super().__init__(path, sess_options=so, **kw)
ort.InferenceSession = _OneThread
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"]); app.prepare(ctx_id=0, det_size=(640, 640))
def face_mask(img, prev=None):
    fs = app.get(img); H, W = img.shape[:2]; m = np.zeros((H, W), np.uint8)
    if not fs: return (prev if prev is not None else m), None
    f = max(fs, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1])); x0,y0,x1,y1 = f.bbox; cx,cy = (x0+x1)/2,(y0+y1)/2; w,h = x1-x0,y1-y0
    cv2.ellipse(m,(int(cx),int(cy+0.05*h)),(int(0.55*w),int(0.62*h)),0,0,360,255,-1); return m, f
# x264 output depends on its thread count: the paper set was encoded on 10 cores (x264 auto = min(15, height/32)), three pairs elsewhere
THR = dict(l.split() for l in open(os.environ["REFGAP_ROOT"] + "/lists/ffpp_x264_threads.txt") if l.strip() and not l.startswith("#"))
def write(p, frames, fps=25):
    tmp = tempfile.mkdtemp()
    for i, fr in enumerate(frames): cv2.imwrite(f"{tmp}/{i:05d}.png", fr)
    subprocess.run(["ffmpeg","-y","-hide_banner","-loglevel","error","-framerate",str(fps),"-i",f"{tmp}/%05d.png","-c:v","libx264", "-threads", THR.get(os.path.basename(p)[:-4], str(min(15, max(1, (frames[0].shape[0] + 15) // 16 // 2)))),"-pix_fmt","yuv420p","-crf","12",p], check=True); subprocess.run(["rm","-rf",tmp])
for sub in ["vace_input","vace_mask","ref","src","person_mask","gallery"]: os.makedirs(f"{a.out}/{sub}", exist_ok=True)
def ref_face(vid):
    g = f"{a.out}/gallery/{vid}.jpg"
    if os.path.exists(g): return cv2.imread(g)
    c = cv2.VideoCapture(f"{O}/{vid}.mp4"); ok, f = c.read(); c.release()
    if not ok: return None
    m, det = face_mask(f)
    if det is None: return None
    x0,y0,x1,y1 = [int(v) for v in det.bbox]; w,h = x1-x0,y1-y0; crop = f[max(0,y0-h//2):y1+h//3, max(0,x0-w//3):x1+w//3]
    cv2.imwrite(g, crop, [cv2.IMWRITE_JPEG_QUALITY, 95]); return crop
names = []; k = np.ones((a.dilate,a.dilate),np.uint8)
if a.shard: _k, _n = map(int, a.shard.split("/")); fsw = fsw[_k::_n]
for p in fsw:
    if len(names) >= a.pairs: break
    tgt, src = os.path.basename(p)[:-4].split("_"); name = f"{tgt}_{src}"
    if os.path.exists(f"{a.out}/vace_input/{name}.mp4"): names.append(name); ref_face(src); continue
    ref = ref_face(src)
    if ref is None: print("skip noref", name, flush=True); continue
    c = cv2.VideoCapture(f"{O}/{tgt}.mp4"); frames = []
    while len(frames) < a.frames:
        ok, f = c.read()
        if not ok: break
        frames.append(f)
    c.release(); T = (len(frames)-1)//4*4+1; frames = frames[:T]
    if T < 17: print("skip short", name, flush=True); continue
    H, W = frames[0].shape[:2]; s = min(1.0, 832/max(H,W)); W2, H2 = int(W*s)//16*16, int(H*s)//16*16
    vin, vm, srcs, pms = [], [], [], []; prev = None
    for f in frames:
        f = cv2.resize(f, (W2,H2), interpolation=cv2.INTER_AREA); m, det = face_mask(f, prev); prev = m; md = cv2.dilate(m,k); fi = f.copy(); fi[md>0] = 0
        vin.append(fi); vm.append(cv2.cvtColor(md,cv2.COLOR_GRAY2BGR)); srcs.append(f); pms.append(cv2.cvtColor(m,cv2.COLOR_GRAY2BGR))
    cv2.imwrite(f"{a.out}/ref/{name}.jpg", ref, [cv2.IMWRITE_JPEG_QUALITY,95])
    write(f"{a.out}/vace_input/{name}.mp4", vin); write(f"{a.out}/vace_mask/{name}.mp4", vm); write(f"{a.out}/src/{name}.mp4", srcs); write(f"{a.out}/person_mask/{name}.mp4", pms)
    names.append(name); print("built", name, T, (W2,H2), flush=True)
if not a.shard: open(f"{a.out}/list.txt","w").write("\n".join(names)+"\n")
print("total", len(names))
