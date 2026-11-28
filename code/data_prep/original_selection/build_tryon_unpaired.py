# -*- coding: utf-8 -*-
"""非配对换装集: 输入 = 原始完整视频/图 (不涂黑), 参考 = 同集内另一件衣服 (固定种子的错排), mask 沿用. 
vivid_unpaired: src/cloth_mask/vace_input/vace_mask 软链 vivid_vace_paired, ref/<n>.jpg = 另一条的 ref; vitonhd_unpaired: src/mask 软链 vitonhd_paired2, ref 错排. 写 pairs.json (n -> 参考来源)."""
import os, json, random
B=os.environ["REFGAP_DATA"] + "/benchmarks"
def derange(names, seed):
    r=random.Random(seed); idx=list(range(len(names)))
    while True:
        r.shuffle(idx)
        if all(i!=j for i,j in enumerate(idx)): return idx
for src, out, subs, ext in [(f"{B}/vivid_vace_paired", f"{B}/vivid_unpaired", ["src","cloth_mask","vace_input","vace_mask"], "mp4"), (f"{B}/vitonhd_paired2", f"{B}/vitonhd_unpaired", ["src","mask"], "jpg")]:
    names=[l.strip().rsplit(".",1)[0] for l in open(f"{src}/list.txt") if l.strip()]
    for s in subs:
        os.makedirs(f"{out}/{s}", exist_ok=True)
        for f in os.listdir(f"{src}/{s}"):
            d=f"{out}/{s}/{f}"; os.path.lexists(d) or os.symlink(f"{src}/{s}/{f}", d)
    os.makedirs(f"{out}/ref", exist_ok=True); pairs={}
    cats={}
    for n in names: cats.setdefault(n.split("__")[0] if "__" in n and not n[0].isdigit() else "all", []).append(n)   # ViViD 按 upper_body/lower_body/dresses 同类错排; VITON-HD 全是上装
    for cat, ns in cats.items():
        idx=derange(ns, 7)
        for i,n in enumerate(ns):
            m=ns[idx[i]]; d=f"{out}/ref/{n}.jpg"
            if os.path.lexists(d): os.remove(d)
            os.symlink(f"{src}/ref/{m}.jpg", d); pairs[n]=m
    open(f"{out}/list.txt","w").write("".join(l for l in open(f"{src}/list.txt"))); json.dump(pairs, open(f"{out}/pairs.json","w"), indent=1); print(out, len(names), "refs deranged")
