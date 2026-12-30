import os, sys, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
name, out, plan = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
MAXTOK = 7000
items = pd.read_json(os.environ["ITEMS"], lines=True)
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
    for L in plan:
        nan = skip = oom = 0
        idx = range(3) if L == "smoke" else range(0, len(items), 10) if L == "en50" else range(len(items))
        for k in idx:
            p = items["p_" + ("en" if L in ("smoke", "en50") else L)][k]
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
            rows.append(dict(item=k, lang=L, exp=float((pr * np.arange(1, 6)).sum()), arg=int(pr.argmax() + 1), ntok=n, **{f"p{j+1}": float(pr[j]) for j in range(5)}))
        print(f"RESULT {name} {L}: nan={nan} skipped={skip} oom={oom} ({time.time()-t0:.0f}s)", flush=True)
df = pd.DataFrame(rows); df["model"] = name; df.to_csv(out, index=False)
