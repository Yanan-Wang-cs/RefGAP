# -*- coding: utf-8 -*-
"""Collect the per-clip numbers that enter Table 1 from the raw scorer outputs of scripts/evaluate.sh
into $REFGAP_OUT/scores/<task>.json  ({backbone: {"base"|"refgap": {clip: {metric: value}}}}), the format
read by eval/make_table.py.   Usage: python eval/collect_scores.py <task> <backbone>"""
import os, sys, csv, json, glob

task, bk = sys.argv[1], sys.argv[2]
OUT = os.environ["REFGAP_OUT"]; E = f"{OUT}/eval/{task}/{bk}"; ROOT = os.environ["REFGAP_ROOT"]
ARMS = ("base", "refgap")
res = {a: {} for a in ARMS}
def put(arm, d, m):
    for k, v in d.items():
        if v is not None: res[arm].setdefault(k, {})[m] = float(v)
def per_clip_csv(p, key):
    return {r["clip"]: float(r[key]) for r in csv.DictReader(open(p)) if r.get(key) not in ("", None, "nan", "None")}
def arm_key(J, arm):   # scorer outputs key arms by dir path or basename
    ks = [k for k in J if k.rstrip("/").split("/")[-1] == arm]
    if not ks: raise KeyError(f"{arm} not in {list(J)[:5]}")
    return ks[0]

if task == "headswap":
    test = {l.strip().replace(".mp4", "") for l in open(f"{ROOT}/lists/headswap_test1040.txt") if l.strip()}
    for arm in ARMS:
        for m, key in (("id", "adaface_sim"), ("kpt", "kpt_err"), ("lpips", "lpips")):
            put(arm, {k: v for k, v in per_clip_csv(f"{E}/{arm}/per_clip.csv", key).items() if k in test}, m)
    if os.path.exists(f"{E}/repl.json"):   # Repl.: output face closer to the reference than to the input person
        J = json.load(open(f"{E}/repl.json"))
        for arm in ARMS:
            pc = J[arm_key(J, arm)]["per_clip"]
            put(arm, {c: float(x["changed"]) for c, x in pc.items() if x and c in test}, "repl")
elif task == "faceswap":
    R = json.load(open(f"{E}/id_ref.json")); P = json.load(open(f"{E}/id_pairs.json")); Q = json.load(open(f"{E}/quality.json"))[bk]
    for arm in ARMS:
        put(arm, {k: v["sim"] for k, v in R[arm_key(R, arm)]["per"].items() if v.get("sim") is not None}, "id")
        pp = P[arm_key(P, arm)]
        put(arm, {k: 1.0 - v["is_target"] for k, v in pp.items() if v.get("sim") is not None}, "repl")
        put(arm, {k: float(v["hit"]) if v.get("sim") is not None else 0.0 for k, v in pp.items()}, "retr")
        kp = {}
        for f in glob.glob(f"{E}/mp_{arm}/mediapipe/*.json"):
            j = json.load(open(f))
            if j.get("kpt_err_mean") not in (None, "None"): kp[j["video"]] = j["kpt_err_mean"]
        put(arm, kp, "kpt")
        put(arm, {k: v[0] for k, v in Q[arm]["per_clip"].items()}, "lpips")
elif task == "tryon":
    D = json.load(open(f"{E}/dino.json")); K = json.load(open(f"{E}/keep.json"))
    dino = {arm: dict(zip(D[arm_key(D, arm)]["names"], D[arm_key(D, arm)]["dino"])) for arm in ARMS}
    both = set(dino["base"]) & set(dino["refgap"])          # non-garment LPIPS on the same clips as garment-DINO
    for arm in ARMS:
        put(arm, dino[arm], "dino"); put(arm, {k: v for k, v in K[arm_key(K, arm)].items() if k in both}, "lpips")
elif task == "bgswap":
    keep = {l.strip() for l in open(f"{ROOT}/lists/bgswap150.txt") if l.strip()}
    J = json.load(open(f"{E}/bg_perclip.json"))
    for arm in ARMS:
        e = J[arm_key(J, arm)]
        put(arm, {n: v for n, v in zip(e["names"], e["dino"]) if n in keep}, "dino")
        put(arm, {n: v for n, v in zip(e["names"], e["keep_lpips"]) if n in keep}, "lpips")
else:
    sys.exit(f"unknown task {task}")

os.makedirs(f"{OUT}/scores", exist_ok=True); f = f"{OUT}/scores/{task}.json"
import fcntl
with open(f + ".lock", "w") as lk:            # several backbones of one task may be scored in parallel
    fcntl.flock(lk, fcntl.LOCK_EX)
    allj = json.load(open(f)) if os.path.exists(f) else {}
    allj[bk] = res; json.dump(allj, open(f + ".tmp", "w"), indent=0, sort_keys=True); os.replace(f + ".tmp", f)
print(f"[collect] {task}/{bk}: base {len(res['base'])} clips, refgap {len(res['refgap'])} clips -> {f}")
