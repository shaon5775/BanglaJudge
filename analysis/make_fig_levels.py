# mean judge score per quality level: English, Bangla, round trip (needs data/rt2)
import pandas as pd,numpy as np,os,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":6.5,"pdf.fonttype":42})
J=[("prometheus-7b-v2.0","Prometheus 2"),("Falcon3-7B-Instruct","Falcon3"),("Phi-4-mini-instruct","Phi 4 mini"),("Qwen2.5-7B-Instruct","Qwen2.5"),("Qwen3-8B","Qwen3"),("granite-3.3-8b-instruct","Granite 3.3"),("hercule-bn","Hercule")]
fig,ax=plt.subplots(2,7,figsize=(4.8,2.35),sharex=True,sharey=True)
for r,d in enumerate(("recon","biggen")):
    g=pd.read_json(f"data/{d}/items.jsonl",lines=True).gold
    for c,(m,n) in enumerate(J):
        a=ax[r,c];P=[]
        for f in(f"data/{d}/judge_{m}.csv",f"data/rt_{d}/rt_{m}.csv",f"data/rt2/rt2_{d}_{m}.csv"):
            if os.path.exists(f):
                z=pd.read_csv(f);P.append(z[z.lang!="bt"] if "/rt_" in f else z)
        a.plot([1,5],[1,5],color="0.8",lw=.7,zorder=0)
        if P:
            x=pd.concat(P);q=x[x.lang!="en50"].pivot(index="item",columns="lang",values="exp").dropna();k=q.groupby(g[q.index].values).mean()
            for l,s,co,mk,la in(("en","-","#1f4e79","o","English"),("bn","-","#c8501e","s","Bangla"),("bt","--","#3a8f5c","^","Round trip")):
                if l in k:a.plot(k.index,k[l],s,color=co,marker=mk,ms=2.2,lw=.9,label=la)
        if r==0:a.set_title(n,fontsize=7)
        a.set_xticks(range(1,6));a.set_yticks(range(1,6));a.set_ylim(.9,5.1);a.spines[["top","right"]].set_visible(False)
    ax[r,0].set_ylabel(("Recon" if r==0 else "BiGGen")+"\nmean score")
fig.supxlabel("Known quality",fontsize=7,y=.085)
h,l=ax[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc="lower center",frameon=False,fontsize=7,bbox_to_anchor=(.5,-.015))
fig.tight_layout(rect=(0,.085,1,1),w_pad=.3,h_pad=.4);fig.savefig("paper/fig_levels.pdf");fig.savefig("paper/fig_levels.png",dpi=170)
