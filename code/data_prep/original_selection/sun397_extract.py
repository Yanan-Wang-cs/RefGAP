# 用 LoomVideo venv (有 pyarrow) 把 SUN397 分片里"可作背景"类别的横构图图片解出来 → sun397/pool/<class>__<n>.jpg
import pyarrow.parquet as pq, io, os, re, json
from PIL import Image
D=os.environ["REFGAP_DATA"] + "/benchmarks/sun397"; P=f"{D}/pool"; os.makedirs(P, exist_ok=True)
rd=open(f"{D}/README.md").read(); names=[l.split(":",1)[1].strip().strip("'\"") for l in rd.splitlines() if re.match(r"\s+'\d+':", l)]
print("classes", len(names))
want={"beach","coast","forest path","forest road","mountain","mountain snowy","park","campus","plaza","street","alley","bridge","field cultivated","field wild","lake natural","river","desert sand","garden","harbor","highway","lawn","pasture","playground","skyscraper","valley","boardwalk","courtyard","living room","office","kitchen","classroom","library indoor","corridor","lobby","museum indoor","restaurant","gymnasium indoor","stadium football","parking lot","subway station platform","train station platform","waterfall","wheat field","yard","sky","cliff","canyon","butte","creek","ocean","formal garden","golf course","hayfield","ice skating rink outdoor","market outdoor","marsh","pier","promenade","rainforest","rice paddy","ruin","snowfield","swamp","vineyard","volcano","windmill","amphitheater","aqueduct","castle","church outdoor","construction site","crosswalk","driveway","fountain","gas station","hotel outdoor","house","lighthouse","motel","patio","picnic area","railroad track","residential neighborhood","schoolhouse","shopfront","supermarket","tower","village","water tower"}
per={}; n=0
for f in sorted(os.listdir(f"{D}/data")):
    t=pq.read_table(f"{D}/data/{f}").to_pydict()
    for im,l in zip(t["image"], t["label"]):
        cn=names[l]
        if cn not in want or per.get(cn,0)>=12: continue
        pil=Image.open(io.BytesIO(im["bytes"])).convert("RGB")
        if pil.width < pil.height*1.2 or pil.width < 400: continue
        per[cn]=per.get(cn,0)+1; pil.save(f"{P}/{cn.replace(' ','_')}__{per[cn]}.jpg", quality=95); n+=1
print("saved", n, "images over", len(per), "classes")
