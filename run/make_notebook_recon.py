# Builds pilotB_judge_bangla.ipynb (Kaggle, GPU T4 x2, Internet ON). Run: py -I make_pilot_B_nb.py
# v2 (30 Nov): a GPU out-of-memory on one long Bangla item now skips that item instead of killing the judge run.
# Same safe pattern as pilot A v3: no upgrades, eager attention, batch 1, last-token logits, one subprocess per judge.
import json, os

cells = []
cells.append(r'''!pip -q install bitsandbytes
import torch, transformers
print(torch.__version__, transformers.__version__, torch.cuda.device_count())''')

cells.append(r'''import json, numpy as np, pandas as pd
from datasets import load_dataset
d = load_dataset("ai4bharat/recon", "bn", split="test").to_pandas()
print(d.columns.tolist(), len(d), d.orig_score.value_counts().sort_index().to_dict())
def rubric(r):
    return r.orig_criteria + "\n" + "\n".join(f"Score {k}: {r[f'orig_score{k}_description']}" for k in range(1, 6))
def prompt(r, L):
    inst = r.orig_instruction if L == "en" else r.translated_instruction
    resp = r.orig_response if L == "en" else r.translated_response
    sp = (f"### System prompt given to the assistant:\n{r.system_prompt}\n\n" if isinstance(r.system_prompt, str) and r.system_prompt.strip() else "")
    return ("You are a fair judge. Grade the response to the instruction strictly by the score rubric. "
            "A reference answer that would get a score of 5 is given in English.\n\n" + sp +
            f"### Instruction:\n{inst}\n\n### Response to evaluate:\n{resp}\n\n"
            f"### Reference answer (score 5):\n{r.orig_reference_answer}\n\n### Score rubric:\n{rubric(r)}\n\n"
            "Reply with a single integer from 1 to 5.")
items = pd.DataFrame({"item": range(len(d)), "id": d.id, "gold": d.orig_score.astype(int), "source": d.source,
                      "p_en": [prompt(r, "en") for _, r in d.iterrows()], "p_bn": [prompt(r, "bn") for _, r in d.iterrows()]})
items.to_json("/kaggle/working/items.jsonl", orient="records", lines=True, force_ascii=False)
print(items.p_bn.str.len().describe())''')

cells.append(r'''%%writefile /kaggle/working/judge.py
import sys, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
name, out = sys.argv[1], sys.argv[2]
MAXTOK = 7000
items = pd.read_json("/kaggle/working/items.jsonl", lines=True)
tok = AutoTokenizer.from_pretrained(name)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(name, device_map="auto", dtype=torch.float16, attn_implementation="eager").eval()
print("loaded", name, f"{time.time()-t0:.0f}s", flush=True)
dig = {}
for k in "12345":
    s = set()
    for v in (k, " " + k):
        t = tok(v, add_special_tokens=False).input_ids
        if t: s.add(t[-1])
    dig[k] = sorted(s)
def text(p):
    if tok.chat_template:
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) + "Score:"
    return p + "\nScore:"
rows = []
with torch.no_grad():
    for L in ("en", "bn"):
        nan = skip = oom = 0
        for k, p in enumerate(items["p_" + L]):
            enc = tok(text(p), return_tensors="pt", add_special_tokens=False).to(model.device)
            n = enc.input_ids.shape[1]
            if n > MAXTOK:
                skip += 1; rows.append(dict(item=k, lang=L, exp=np.nan, arg=np.nan, ntok=n)); continue
            try:
                try:
                    lg = model(**enc, logits_to_keep=1).logits[0, -1].float()
                except TypeError:
                    lg = model.lm_head(model.model(**enc).last_hidden_state[:, -1:, :])[0, -1].float()
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); oom += 1
                rows.append(dict(item=k, lang=L, exp=np.nan, arg=np.nan, ntok=n)); continue
            if torch.isnan(lg).any():
                nan += 1; rows.append(dict(item=k, lang=L, exp=np.nan, arg=np.nan, ntok=n)); continue
            sc = torch.stack([lg[dig[c]].max() for c in "12345"])
            pr = torch.softmax(sc, 0).cpu().numpy()
            rows.append(dict(item=k, lang=L, exp=float((pr * np.arange(1, 6)).sum()), arg=int(pr.argmax() + 1), ntok=n))
        print(f"RESULT {name} {L}: nan={nan} skipped={skip} oom={oom} ({time.time()-t0:.0f}s)", flush=True)
df = pd.DataFrame(rows); df["model"] = name; df.to_csv(out, index=False)''')

cells.append(r'''import subprocess, os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
JUDGES = ["Qwen/Qwen2.5-7B-Instruct", "prometheus-eval/prometheus-7b-v2.0", "ai4bharat/hercule-bn"]
for name in JUDGES:
    out = f"/kaggle/working/judge_{name.split('/')[1]}.csv"
    r = subprocess.run(["python", "/kaggle/working/judge.py", name, out], capture_output=True, text=True)
    keep = [l for l in (r.stdout + "\n" + r.stderr).splitlines() if l.startswith(("RESULT", "loaded")) or "Error" in l]
    print(f"== {name} exit={r.returncode}\n" + "\n".join(keep[-10:]), flush=True)''')

cells.append(r'''from scipy.stats import spearmanr
import glob
rng = np.random.default_rng(12); B = 2000; res = {}; n_go = 0
gold = items.gold.values
for name in JUDGES:
    f = f"/kaggle/working/judge_{name.split('/')[1]}.csv"
    if not os.path.exists(f): print(name, "missing"); continue
    df = pd.read_csv(f)
    e = df[df.lang == "en"].sort_values("item"); b = df[df.lang == "bn"].sort_values("item")
    ok = (~e.exp.isna().values) & (~b.exp.isna().values)
    E, Bn, G = e.exp.values[ok], b.exp.values[ok], gold[ok]; n = ok.sum()
    rho_e, rho_b = spearmanr(E, G)[0], spearmanr(Bn, G)[0]
    drops, shifts = [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        drops.append(spearmanr(E[i], G[i])[0] - spearmanr(Bn[i], G[i])[0]); shifts.append((Bn[i] - E[i]).mean())
    lo, hi = np.percentile(drops, [2.5, 97.5]); slo, shi = np.percentile(shifts, [2.5, 97.5])
    usable = bool(rho_e >= 0.30 and n >= 450)
    go = bool(usable and (rho_e - rho_b) >= 0.10 and lo > 0); n_go += go
    tb = b.ntok.values[ok]; err_b = np.abs(Bn - G);
    res[name] = dict(n=int(n), rho_en=float(rho_e), rho_bn=float(rho_b), drop=float(rho_e - rho_b), drop_ci=[float(lo), float(hi)],
                     shift_bn_minus_en=float((Bn - E).mean()), shift_ci=[float(slo), float(shi)],
                     acc_en=float((e.arg.values[ok] == G).mean()), acc_bn=float((b.arg.values[ok] == G).mean()),
                     rho_errbn_vs_len=float(spearmanr(err_b, tb)[0]), usable=usable, judge_pass=go)
    print("SUMMARY", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()}))
verdict = "GO" if n_go >= 2 else "NO-GO"
print(f"\nPASSING={n_go} -> VERDICT: {verdict}")
json.dump(dict(per_judge=res, passing=n_go, verdict=verdict), open("/kaggle/working/pilotB_summary.json", "w"), indent=1)''')

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(keepends=True)} for c in cells]}
here = os.path.dirname(os.path.abspath(__file__))
json.dump(nb, open(os.path.join(here, "pilotB_judge_bangla.ipynb"), "w", encoding="utf-8"), indent=1)
print("written")
