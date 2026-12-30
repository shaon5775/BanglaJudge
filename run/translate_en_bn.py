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
print("TRANSLATED", len(s), f"{time.time()-t0:.0f}s", flush=True)
