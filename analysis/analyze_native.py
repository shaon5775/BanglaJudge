# extra test: judges in their own format (rule: last block of prereg_roundtrip.md)
import pandas as pd,numpy as np,json
from scipy.stats import rankdata
sp=lambda a,b:np.corrcoef(rankdata(a),rankdata(b))[0,1]
O={}
for d in("recon","biggen"):
    it=pd.read_json(f"data/{d}/items.jsonl",lines=True).set_index("item")
    for m in("prometheus-7b-v2.0","hercule-bn"):
        x=pd.read_csv(f"data/native_{d}/native_{d}_{m}.csv");e=x.pivot(index="item",columns="lang",values="score")
        t=x.pivot(index="item",columns="lang",values="text")
        N=t.reindex(range(500)).notna().all(axis=1);full=[k for k in range(5) if N[[i for i in range(500) if i%5==k]].all()]
        bad=x[x.score.isna()];print(f"\n{d} {m}: rows {len(x)} complete groups {full}; no score: skipped {int((bad.text=='SKIPPED').sum())} oom {int((bad.text=='OOM').sum())} other {int((~bad.text.isin(['SKIPPED','OOM'])).sum())}",bad.lang.value_counts().to_dict())
        for tag,sel in(("complete groups",[i for i in e.index if i%5 in full]),("all finished",list(e.index))):
            ok=e.loc[sel].dropna().index;g=it.gold[ok].values;E={c:e.loc[ok,c].values for c in("en","bn","bt")}
            cl=[np.array(v) for v in pd.Series(np.arange(len(ok))).groupby(it.id[ok].values).apply(list)];rng=np.random.default_rng(12);S=[]
            for _ in range(2000):
                i=np.concatenate([cl[j] for j in rng.integers(0,len(cl),len(cl))]);q={c:sp(E[c][i],g[i]) for c in E};S.append((q["en"]-q["bn"],q["bt"]-q["bn"]))
            lo,hi=np.percentile(S,[2.5,97.5],axis=0);r={c:sp(E[c],g) for c in E};L=r["en"]-r["bn"];R=r["bt"]-r["bn"]
            hl=r["en"]>=.3 and L>=.05 and lo[0]>0;O[f"{d}|{m}|{tag}"]=dict(n=len(ok),**r,loss=[L,lo[0],hi[0]],rec=[R,lo[1],hi[1]],has_loss=bool(hl),rep=bool(hl and R>=.05 and lo[1]>0),gold=np.bincount(g.astype(int),minlength=6)[1:].tolist())
            print(f"  {tag}: n={len(ok)} en {r['en']:.3f} bn {r['bn']:.3f} bt {r['bt']:.3f} loss {L:.3f} [{lo[0]:.3f}, {hi[0]:.3f}] rec {R:.3f} [{lo[1]:.3f}, {hi[1]:.3f}] LOSS={hl} REPAIRED={O[f'{d}|{m}|{tag}']['rep']}")
            print("    mean by quality",{c:[round(float(E[c][g==k].mean()),2) for k in range(1,6)] for c in E},">=3 at worst",{c:round(float((E[c][g==1]>=3).mean()),2) for c in E},"per gold",O[f'{d}|{m}|{tag}']['gold'],"mean",{c:round(float(E[c].mean()),2) for c in E})
        s=x[(x.item==x.item[x.lang=="bn"].iloc[7])]
        for _,q in s.iterrows():print("   SAMPLE",q.lang,q.score,repr(q.text[:260]))
        for _,q in bad[~bad.text.isin(["SKIPPED","OOM"])].head(4).iterrows():print("   NOSCORE",q["item"],q.lang,repr(str(q.text)[:80]),"...",repr(str(q.text)[-90:]))
json.dump(O,open("results_native.json","w"),indent=1,default=float)
