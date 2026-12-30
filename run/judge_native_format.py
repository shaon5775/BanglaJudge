import sys, time, re, json, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
name, d, smoke = sys.argv[1], sys.argv[2], sys.argv[3] == "smoke"
SYS = "You are a fair judge assistant tasked with providing clear, objective feedback based on specific criteria, ensuring each assessment reflects the absolute standards set for performance."
P = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: \"Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)\"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
@I

###Response to evaluate:
@R

###Reference Answer (Score 5):
@A

###Score Rubrics:
@U

###Feedback: """
def fill(x, l):
    i = (x["s"] + "\n\n" if x["s"] else "") + x[l][0]
    v = {"@I": i, "@R": x[l][1], "@A": x["ref"], "@U": x["rub"]}
    return re.sub("@[IRAU](?=\n)", lambda m: v[m.group(0)], P)
items = json.load(open(f"/kaggle/working/native_{d}.json"))
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
if tok.pad_token is None: tok.pad_token = tok.eos_token
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(name, device_map="auto", dtype=torch.float16, attn_implementation="sdpa").eval()
print("RESULT loaded", name, f"{time.time()-t0:.0f}s", flush=True)
jobs = []
for x in (items[::50] if smoke else items):
    for l in ("en", "bn", "bt"):
        t = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": fill(x, l)}], tokenize=False, add_generation_prompt=True)
        jobs.append((x["item"], l, t, len(tok(t, add_special_tokens=False).input_ids)))
rows = [dict(item=i, lang=l, ntok=n, score=None, text="SKIPPED") for i, l, t, n in jobs if n > 7000]
jobs = sorted([j for j in jobs if j[3] <= 7000], key=lambda j: (j[0] % 5, j[3]))  # five complete groups of items
if smoke: print(jobs[0][2][:700], "\n.....\n", jobs[0][2][-300:])
bat, cur = [], []
for j in jobs:
    if cur and (cur[0][0] % 5 != j[0] % 5 or len(cur) == 32 or (len(cur) + 1) * (j[3] + 600) > 45000): bat.append(cur); cur = []
    cur.append(j)
bat.append(cur)
t0 = time.time(); out = f"/kaggle/working/native_{d}_{name.split('/')[1]}{'_smoke' if smoke else ''}.csv"
def gen(b):
    e = tok([j[2] for j in b], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
    with torch.no_grad(): o = model.generate(**e, max_new_tokens=600, do_sample=False, temperature=None, top_p=None, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(o[:, e.input_ids.shape[1]:], skip_special_tokens=True)
def safe(b):
    try: return gen(b)
    except torch.OutOfMemoryError: pass
    torch.cuda.empty_cache()
    if len(b) == 1: return ["OOM"]
    h = len(b) // 2; return safe(b[:h]) + safe(b[h:])
LIMIT = 8800
for k, b in enumerate(bat):
    if time.time() - t0 > LIMIT: print("RESULT TIME LIMIT", name, d, flush=True); break
    for (i, l, t, n), g in zip(b, safe(b)):
        m = re.search(r"\[RESULT\][^0-9]{0,15}([1-5])(?![0-9])", g)
        rows.append(dict(item=i, lang=l, ntok=n, score=int(m.group(1)) if m else None, text=g))
    if k % 5 == 0 or k == len(bat) - 1:
        pd.DataFrame(rows).to_csv(out, index=False)
        done = sum(map(len, bat[:k+1])); print(f"RESULT {name} {d} {done}/{len(jobs)} {time.time()-t0:.0f}s noscore={sum(r['score'] is None for r in rows)}", flush=True)
if smoke:
    for r in rows[:6]: print("RESULT sample", r["lang"], r["score"], repr(r["text"][:200]), "...", repr(r["text"][-60:]))
    assert sum(r["score"] is None for r in rows) <= 6, "format not followed"
