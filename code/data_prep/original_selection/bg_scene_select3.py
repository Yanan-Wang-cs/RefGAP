# 为 bg_davis_static 的新增 20 段挑 SUN397 无人脸场景 (类别不与保留 10 段的配对重复, 也互不重复); 保留 10 段的参考直接复制 bg_davis_scenes 的
import os, sys, json, random, cv2, shutil
B=os.environ["REFGAP_DATA"] + "/benchmarks"; P=f"{B}/sun397/pool"; OUT=f"{B}/bg_davis_static"; os.makedirs(f"{OUT}/ref", exist_ok=True); random.seed(11)
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc"); import eval_adaface as EA; app=EA.make_detector(0, 640)
old=json.load(open(f"{B}/bg_davis_scenes/pairs.json")); keep=[l.strip() for l in open(f"{OUT}/keep10.txt") if l.strip()]; new=[l.strip() for l in open(f"{OUT}/new20.txt") if l.strip()]
pairs={}; used=set()
for s in keep: pairs[s]=old[s]; used.add(old[s].split("__")[0]); shutil.copy(f"{B}/bg_davis_scenes/ref/{s}.jpg", f"{OUT}/ref/{s}.jpg")
EXCL={"railroad_track","stadium_football","lake_natural","parking_lot","construction_site"}
files=[f for f in sorted(os.listdir(P)) if f.split("__")[0] not in EXCL and f.split("__")[0] not in used]; random.shuffle(files); cands=[]
for f in files:
    im=cv2.imread(f"{P}/{f}")
    try: faces=app.get(im)
    except Exception: faces=[]
    if faces: continue
    cands.append((f.split("__")[0], f))
print("face-free candidates", len(cands), flush=True)
for s in new:
    pick=next((k for k,(cn,f) in enumerate(cands) if cn not in used), 0); cn,f=cands.pop(pick); used.add(cn); pairs[s]=f
    im=cv2.imread(f"{P}/{f}"); cv2.imwrite(f"{OUT}/ref/{s}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY,95])
json.dump(pairs, open(f"{OUT}/pairs.json","w"), indent=1); open(f"{OUT}/list.txt","w").write("\n".join(keep+new)+"\n"); print(json.dumps(pairs))
