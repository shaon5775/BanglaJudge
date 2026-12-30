import sys,os,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from stats_review import load,sp
d=sys.argv[1];it=pd.read_json(f"data/{d}/items.jsonl",lines=True).set_index("item")
a,_=load(d,"prometheus-7b-v2.0");b,_=load(d,"hercule-bn");ix=a.index.intersection(b.index);A=a.loc[ix];C=b.loc[ix];g=it.gold[ix].values
cl=[np.array(v) for v in pd.Series(np.arange(len(ix))).groupby(it.id[ix].values).apply(list)];rng=np.random.default_rng(12)
f=lambda i:(sp(A.en.values[i],g[i])-sp(A.bn.values[i],g[i]))-(sp(C.en.values[i],g[i])-sp(C.bn.values[i],g[i]))
S=[f(np.concatenate([cl[j] for j in rng.integers(0,len(cl),len(cl))])) for _ in range(2000)]
print(d,len(ix),round(f(np.arange(len(ix))),4),np.percentile(S,[2.5,97.5]).round(4))
