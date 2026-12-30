import re, time, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
M = "facebook/nllb-200-distilled-1.3B"
tok = AutoTokenizer.from_pretrained(M, src_lang="ben_Beng")
model = AutoModelForSeq2SeqLM.from_pretrained(M, dtype=torch.float16).cuda().eval()
bos = tok.convert_tokens_to_ids("eng_Latn")
s = pd.read_json("/kaggle/working/bn.jsonl", lines=True)
def pieces(t):
    out = []
    for line in str(t).split("\n"):
        m = re.match(r"^(\s*(?:[-*#>]+|[0-9\u09e6-\u09ef]+[.)\u0964])?\s*)(.*)$", line)
        pre, body = m.group(1), m.group(2)
        ss = [x for x in re.split(r"(?<=[.!?\u0964])\s+", body) if x.strip()] if body.strip() else []
        jn = []; hold = ""
        for x in ss:
            x = hold + x; hold = ""
            if hasl(x) and len(x) <= 4: hold = x + " "
            else: jn.append(x)
        if hold: jn = jn[:-1] + [jn[-1] + " " + hold.strip()] if jn else [hold.strip()]
        out.append((pre, jn))
    return out
def hasl(x): return re.search(r"[A-Za-z\u0985-\u09b9\u09ce\u09dc-\u09e1]", x) is not None
DG = str.maketrans("\u09e6\u09e7\u09e8\u09e9\u09ea\u09eb\u09ec\u09ed\u09ee\u09ef", "0123456789")
def core(x):
    m = re.match(r"^\[([^\[\]]+)\]$", x.strip()); return ("[", m.group(1), "]") if m else ("", x, "")
segs = sorted({core(x)[1] for c in ("inst", "resp") for t in s[c] for _, ss in pieces(t) for x in ss if hasl(x)}, key=len)
print("segments", len(segs), flush=True); t0 = time.time(); tr = {}
with torch.no_grad():
    for i in range(0, len(segs), 32):
        b = segs[i:i+32]
        enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=320).to("cuda")
        g = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=320, num_beams=2)
        for a, o in zip(b, tok.batch_decode(g, skip_special_tokens=True)): tr[a] = o
def one(x):
    if not hasl(x): return x.translate(DG)
    l, c, r = core(x); return l + tr[c] + r
def back(t): return "\n".join(p + " ".join(one(x) for x in ss) for p, ss in pieces(t))
s["inst"] = s.inst.map(back); s["resp"] = s.resp.map(back)
s.to_json("/kaggle/working/bt.jsonl", orient="records", lines=True, force_ascii=False)
print("BACK", len(s), f"{time.time()-t0:.0f}s")
