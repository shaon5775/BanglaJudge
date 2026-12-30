import pandas as pd,numpy as np,os
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
J=["Qwen2.5-7B-Instruct","Qwen3-8B","granite-3.3-8b-instruct","Phi-4-mini-instruct","Falcon3-7B-Instruct","prometheus-7b-v2.0","hercule-bn"]
sp=lambda a,b:np.corrcoef(rankdata(a),rankdata(b))[0,1]
def load(d,m):
    P=[]
    for q in(f"data/{d}/judge_{m}.csv",f"data/rt_{d}/rt_{m}.csv",f"data/rt2/rt2_{d}_{m}.csv"):
        if os.path.exists(q):
            z=pd.read_csv(q);P.append(z[z.lang!="bt"] if "/rt_" in q else z)
    x=pd.concat(P);x=x[x.lang!="en50"];return x.pivot(index="item",columns="lang",values="exp").dropna(),x.pivot(index="item",columns="lang",values="arg")
def one(a):
    d,m=a;it=pd.read_json(f"data/{d}/items.jsonl",lines=True).set_index("item");e,g0=load(d,m);g=it.gold[e.index].values
    cl=[np.array(v) for v in pd.Series(np.arange(len(e))).groupby(it.id[e.index].values).apply(list)];rng=np.random.default_rng(12);B=4000;L=[];R=[]
    V={k:e[k].values for k in("en","bn","bt")}
    for _ in range(B):
        i=np.concatenate([cl[j] for j in rng.integers(0,len(cl),len(cl))]);q={k:sp(v[i],g[i]) for k,v in V.items()};L.append(q["en"]-q["bn"]);R.append(q["bt"]-q["bn"])
    p=lambda S:min(1,2*(np.sum(np.array(S)<=0)+1)/(B+1));q={k:sp(v,g) for k,v in V.items()}
    ar=g0.loc[e.index];ex={k:round(float((ar[k]==g).mean()),2) for k in V};mae={k:round(float(np.abs(V[k]-g).mean()),2) for k in V}
    return d,m,len(e),q["en"]-q["bn"],p(L),q["bt"]-q["bn"],p(R),ex,mae
if __name__=="__main__":
    with ProcessPoolExecutor(4) as X:O=list(X.map(one,[(d,m) for d in("recon","biggen") for m in J]))
    def holm(P):
        o=np.argsort(P);a=np.zeros(len(P));c=0
        for r,i in enumerate(o):c=max(c,min(1,(len(P)-r)*P[i]));a[i]=c
        return a
    h=holm([o[4] for o in O]);LS=[k for k,o in enumerate(O) if o[3]>=.05];hr=dict(zip(LS,holm([O[k][6] for k in LS])))
    for k,o in enumerate(O):print(f"{o[0]:7}{o[1][:12]:13}n{o[2]} loss {o[3]:.3f} p {o[4]:.4f} holm {h[k]:.4f} rec {o[5]:.3f} p {o[6]:.4f}",f"holm {hr[k]:.4f} share {o[5]/o[3]:.2f}" if k in hr else "","exact",o[7],"mae",o[8])
