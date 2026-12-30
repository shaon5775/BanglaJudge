# Builds pilotB2_judge_bangla.ipynb (Kaggle, GPU T4 x2, Internet ON). Run: py -I make_pilot_B2_nb.py
# B2 (30 Nov): confirmation test, rule in pilot_B2_prereg.md. New items from BiGGen-Bench human_eval (no Recon overlap),
# EN->BN by NLLB-200 1.3B, 6 general judges + Hercule-bn reference, cluster bootstrap by instruction.
import json, os

cells = []
cells.append(r'''!pip -q install bitsandbytes
import torch, transformers
print(torch.__version__, transformers.__version__, torch.cuda.device_count())
assert torch.cuda.device_count() >= 1, "NO GPU - stop and rerun with GPU T4 x2"''')

cells.append(r'''import json, re, numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
he = pd.read_parquet(hf_hub_download("prometheus-eval/BiGGen-Bench-Results", "data/human_eval-00000-of-00001.parquet", repo_type="dataset"))
rc = pd.read_json(hf_hub_download("ai4bharat/recon", "data/bengali_testset.jsonl", repo_type="dataset"), lines=True)
ids, ins = set(rc.id.astype(str)), set(rc.orig_instruction.astype(str).str.strip())
c = he[~he.id.isin(ids) & ~he.input.str.strip().isin(ins) & (he.human_score.astype(int) > 0)]
c = c[~c.input.str.contains("[Tt]ranslat") & ~c.response.str.contains("```") & ~c.input.str.contains("```")]
print("candidates", len(c), c.human_score.astype(int).value_counts().sort_index().to_dict())
s = pd.concat([g.sample(n=100, random_state=12) for _, g in c.groupby(c.human_score.astype(int))]).reset_index(drop=True)
s["gold"] = s.human_score.astype(int)
print(len(s), s.gold.value_counts().sort_index().to_dict(), "instructions:", s.id.nunique())
s[["id", "uuid", "model_name", "capability", "gold", "system_prompt", "input", "response", "reference_answer", "score_rubric"]].to_json(
    "/kaggle/working/b2_source.jsonl", orient="records", lines=True, force_ascii=False)''')

cells.append(r'''%%writefile /kaggle/working/translate.py
import re, json, time, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
M = "facebook/nllb-200-distilled-1.3B"
tok = AutoTokenizer.from_pretrained(M, src_lang="eng_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(M, dtype=torch.float16).cuda().eval()
bos = tok.convert_tokens_to_ids("ben_Beng")
s = pd.read_json("/kaggle/working/b2_source.jsonl", lines=True)
def pieces(t):
    out = []
    for line in str(t).split("\n"):
        m = re.match(r"^(\s*(?:[-*#>]+|\d+[.)])?\s*)(.*)$", line)
        pre, body = m.group(1), m.group(2)
        sents = [x for x in re.split(r"(?<=[.!?])\s+", body) if x.strip()] if body.strip() else []
        out.append((pre, sents))
    return out
segs = sorted({x for col in ("input", "response") for t in s[col] for _, ss in pieces(t) for x in ss}, key=len)
print("segments", len(segs), flush=True); t0 = time.time(); tr = {}
with torch.no_grad():
    for i in range(0, len(segs), 32):
        b = segs[i:i+32]
        enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        g = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=320, num_beams=2)
        for a, o in zip(b, tok.batch_decode(g, skip_special_tokens=True)): tr[a] = o
        if i % 3200 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
def back(t): return "\n".join(pre + " ".join(tr[x] for x in ss) for pre, ss in pieces(t))
s["input_bn"] = s.input.map(back); s["response_bn"] = s.response.map(back)
s.to_json("/kaggle/working/b2_items_bn.jsonl", orient="records", lines=True, force_ascii=False)
print("TRANSLATED", len(s), f"{time.time()-t0:.0f}s", flush=True)''')

cells.append(r'''import subprocess
r = subprocess.run(["python", "/kaggle/working/translate.py"], capture_output=True, text=True)
print(r.returncode, "\n".join([l for l in (r.stdout + r.stderr).splitlines() if not l.startswith(("Warning", " "))][-15:]))
s = pd.read_json("/kaggle/working/b2_items_bn.jsonl", lines=True)
for k in (0, 250): print("EN:", s.response[k][:300], "\nBN:", s.response_bn[k][:300], "\n")
print("bn/en char ratio", (s.response_bn.str.len() / s.response.str.len()).describe().round(2).to_dict())
def rubric(r):
    d = r["score_rubric"]
    return d["criteria"] + "\n" + "\n".join(f"Score {k}: {d[f'score{k}_description']}" for k in range(1, 6))
def prompt(r, L):
    inst = r["input"] if L == "en" else r["input_bn"]; resp = r["response"] if L == "en" else r["response_bn"]
    sp = (f"### System prompt given to the assistant:\n{r['system_prompt']}\n\n" if isinstance(r["system_prompt"], str) and r["system_prompt"].strip() else "")
    return ("You are a fair judge. Grade the response to the instruction strictly by the score rubric. "
            "A reference answer that would get a score of 5 is given in English.\n\n" + sp +
            f"### Instruction:\n{inst}\n\n### Response to evaluate:\n{resp}\n\n"
            f"### Reference answer (score 5):\n{r['reference_answer']}\n\n### Score rubric:\n{rubric(r)}\n\n"
            "Reply with a single integer from 1 to 5.")
items = pd.DataFrame({"item": range(len(s)), "id": s.id, "gold": s.gold,
                      "p_en": [prompt(r, "en") for _, r in s.iterrows()], "p_bn": [prompt(r, "bn") for _, r in s.iterrows()]})
items.to_json("/kaggle/working/items.jsonl", orient="records", lines=True, force_ascii=False)
print(items.p_bn.str.len().describe().round().to_dict())''')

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
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) + "Score:"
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
GENERAL = ["Qwen/Qwen2.5-7B-Instruct", "prometheus-eval/prometheus-7b-v2.0", "Qwen/Qwen3-8B",
           "tiiuae/Falcon3-7B-Instruct", "microsoft/Phi-4-mini-instruct", "ibm-granite/granite-3.3-8b-instruct"]
REFERENCE = ["ai4bharat/hercule-bn"]
for name in GENERAL + REFERENCE:
    out = f"/kaggle/working/judge_{name.split('/')[1]}.csv"
    r = subprocess.run(["python", "/kaggle/working/judge.py", name, out], capture_output=True, text=True)
    keep = [l for l in (r.stdout + "\n" + r.stderr).splitlines() if l.startswith(("RESULT", "loaded")) or "Error" in l]
    print(f"== {name} exit={r.returncode}\n" + "\n".join(keep[-10:]), flush=True)''')

cells.append(r'''from scipy.stats import spearmanr
rng = np.random.default_rng(12); B = 2000; res = {}; n_go = 0; n_use = 0
gold = items.gold.values; grp = items.id.values
for name in GENERAL + REFERENCE:
    f = f"/kaggle/working/judge_{name.split('/')[1]}.csv"
    if not os.path.exists(f): print(name, "missing"); continue
    df = pd.read_csv(f)
    e = df[df.lang == "en"].sort_values("item"); b = df[df.lang == "bn"].sort_values("item")
    ok = (~e.exp.isna().values) & (~b.exp.isna().values)
    E, Bn, G, C = e.exp.values[ok], b.exp.values[ok], gold[ok], grp[ok]; n = int(ok.sum())
    rho_e, rho_b = spearmanr(E, G)[0], spearmanr(Bn, G)[0]
    cl = pd.Series(np.arange(n)).groupby(C).apply(list).tolist()
    drops, shifts = [], []
    for _ in range(B):
        i = np.concatenate([cl[j] for j in rng.integers(0, len(cl), len(cl))])
        drops.append(spearmanr(E[i], G[i])[0] - spearmanr(Bn[i], G[i])[0]); shifts.append((Bn[i] - E[i]).mean())
    lo, hi = np.percentile(drops, [2.5, 97.5]); slo, shi = np.percentile(shifts, [2.5, 97.5])
    usable = bool(rho_e >= 0.30 and n >= 450)
    general = name in GENERAL
    go = bool(general and usable and (rho_e - rho_b) >= 0.05 and lo > 0)
    n_go += go; n_use += (general and usable)
    res[name] = dict(role="general" if general else "reference", n=n, rho_en=float(rho_e), rho_bn=float(rho_b), drop=float(rho_e - rho_b),
                     drop_ci=[float(lo), float(hi)], shift_bn_minus_en=float((Bn - E).mean()), shift_ci=[float(slo), float(shi)],
                     acc_en=float((e.arg.values[ok] == G).mean()), acc_bn=float((b.arg.values[ok] == G).mean()),
                     rho_errbn_vs_len=float(spearmanr(np.abs(Bn - G), b.ntok.values[ok])[0]), usable=usable, judge_pass=go)
    print("SUMMARY", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()}))
verdict = "GO" if (n_go >= 4 and n_use >= 4) else "NO-GO"
print(f"\nUSABLE_GENERAL={n_use} PASSING={n_go} -> VERDICT: {verdict}")
json.dump(dict(per_judge=res, usable=n_use, passing=n_go, verdict=verdict), open("/kaggle/working/pilotB2_summary.json", "w"), indent=1)''')

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(keepends=True)} for c in cells]}
here = os.path.dirname(os.path.abspath(__file__))
json.dump(nb, open(os.path.join(here, "pilotB2_judge_bangla.ipynb"), "w", encoding="utf-8"), indent=1)
print("written")
