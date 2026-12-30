# Usage: python analyze.py [fake]   Rule: prereg_roundtrip.md. Reads data/{recon,biggen} (first runs) + data/rt_{recon,biggen} (round trip runs).
import pandas as pd,numpy as np,os,sys,json
from scipy.stats import rankdata
FAKE=len(sys.argv)>1
J=[("Qwen2.5-7B-Instruct","Qwen2.5 7B"),("Qwen3-8B","Qwen3 8B"),("granite-3.3-8b-instruct","Granite 3.3 8B"),("Phi-4-mini-instruct","Phi 4 mini"),("Falcon3-7B-Instruct","Falcon3 7B"),("prometheus-7b-v2.0","Prometheus 2 7B"),("hercule-bn","Hercule (Bangla)")]
B=2000;out={}
def sp(a,b):  # spearman, average ranks
    return np.corrcoef(rankdata(a),rankdata(b))[0,1]
for d in("recon","biggen"):
    it=pd.read_json(f"data/{d}/items.jsonl",lines=True).set_index("item")
    for m,nm in J:
        P=[]
        for f in(f"data/{d}/judge_{m}.csv",f"data/rt_{d}/rt_{m}.csv"):
            if os.path.exists(f):
                z=pd.read_csv(f)
                if "/rt_" in f:z=z[z.lang!="bt"]  # first round trip had a splitter fault, see Correction in the rule file
                P.append(z)
        f=f"data/rt2/rt2_{d}_{m}.csv"
        if os.path.exists(f):P.append(pd.read_csv(f))
        if not P:print(d,nm,"no data");continue
        x=pd.concat(P)
        if "en50" in set(x.lang):
            c=x[x.lang.isin(["en","en50"])].pivot(index="item",columns="lang",values="exp").dropna()
            print(d,nm,"repeat check n",len(c),"max diff %.3f mean diff %.3f"%((c.en-c.en50).abs().max(),(c.en-c.en50).abs().mean()))
        x=x[x.lang!="en50"]
        e=x.pivot(index="item",columns="lang",values="exp");a=x.pivot(index="item",columns="lang",values="arg")
        if FAKE and "bt" not in e:e["bt"]=e.get("en")*.8+.2*np.random.default_rng(0).normal(3,1,len(e));a["bt"]=a.en
        if "en" not in e or "bn" not in e:print(d,nm,"no en/bn yet");continue
        L=[c for c in("en","bn","bt") if c in e]
        ok=e[L].dropna().index;g=it.gold[ok].values;E={c:e.loc[ok,c].values for c in L}
        r=dict(n=len(ok),n2=int(e[["en","bn"]].dropna().shape[0]));
        for c in L:
            r["rho_"+c]=sp(E[c],g);r["acc_"+c]=float((a.loc[ok,c].values==g).mean());r["mean_"+c]=E[c].mean()
            for s in(1,5):r[f"m{s}_"+c]=E[c][g==s].mean()
            r["gap_"+c]=r["m5_"+c]-r["m1_"+c]
        cl=[np.array(v) for v in pd.Series(np.arange(len(ok))).groupby(it.id[ok].values).apply(list)]
        rng=np.random.default_rng(12);S={k:[] for k in("loss","rec","rest","shift","dgap","d1","d5")}
        for _ in range(B):
            i=np.concatenate([cl[j] for j in rng.integers(0,len(cl),len(cl))]);G=g[i];q={c:sp(E[c][i],G) for c in L}
            S["loss"].append(q["en"]-q["bn"]);D=(E["bn"]-E["en"])[i];S["shift"].append(D.mean());d1,d5=D[G==1].mean(),D[G==5].mean()
            S["d1"].append(d1);S["d5"].append(d5);S["dgap"].append(d5-d1)
            if "bt" in L:S["rec"].append(q["bt"]-q["bn"]);S["rest"].append(q["en"]-q["bt"])
        pt=dict(loss=r["rho_en"]-r["rho_bn"],shift=r["mean_bn"]-r["mean_en"],d1=r["m1_bn"]-r["m1_en"],d5=r["m5_bn"]-r["m5_en"],dgap=r["gap_bn"]-r["gap_en"])
        if "bt" in L:pt.update(rec=r["rho_bt"]-r["rho_bn"],rest=r["rho_en"]-r["rho_bt"])
        for k,v in pt.items():r[k]=[v,*np.percentile(S[k],[2.5,97.5])]
        t=x.pivot(index="item",columns="lang",values="ntok");r["tok"]=float((t.bn/t.en).median())
        r["has_loss"]=bool(r["rho_en"]>=.3 and r["loss"][0]>=.05 and r["loss"][1]>0)
        if "bt" in L:r["reading"]=bool(r["has_loss"] and r["rec"][0]>=.05 and r["rec"][1]>0);r["harm"]=bool(r["rec"][0]<=-.05 and r["rec"][2]<0)
        out[d+"|"+nm]=r
        F=lambda v:"%.3f [%.3f, %.3f]"%tuple(v)
        print(f"{d:7}{nm:17} n={r['n']}",*(f"{c} {r['rho_'+c]:.3f}" for c in L),"loss",F(r["loss"]),*(["rec",F(r["rec"]),"rest",F(r["rest"]),"reading",r["reading"]] if "bt" in L else []),"| shift",F(r["shift"]),"d1",F(r["d1"]),"d5",F(r["d5"]),"tok %.2f"%r["tok"])
if not FAKE:
    json.dump(out,open("results.json","w"),indent=1,default=float)
    R=[r for r in out.values() if "reading" in r]
    if R:print("PAIRS with loss",sum(r["has_loss"] for r in R),"reading",sum(r["reading"] for r in R),"harm",sum(r["harm"] for r in R),"FIX CLAIM:",sum(r["reading"] for r in R)>=3 and not any(r["harm"] for r in R))
