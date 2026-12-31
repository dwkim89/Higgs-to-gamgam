"""Agentic run-and-fix loop: instead of one-shot code, the model generates -> we EXECUTE its function on a
real file -> feed back the error or returned value -> it revises, up to MAX_ITERS rounds. Then grade the
final attempt on the hidden cases. The model only ever sees its OWN output/errors (never the expected answer),
so this is honest debugging, not cheating. Targets the shallow-bug failure mode (crashes, wrong API, off-by-one)
that one-shot generation leaves on the table. Env: MODEL, ADAPTER, TAG_TUNED, OUT, PROBE_FILE, MAX_ITERS,
MAX_NEW_TOKENS. Runs in the nemo container (uproot/awkward/vector/scipy available).
"""
import json, os, pathlib, sys, torch
sys.path.insert(0, "lora")
from common import grade, code_block, _py
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL = os.environ["MODEL"]; ADAPTER = os.environ.get("ADAPTER", "")
TAG = os.environ.get("TAG_TUNED", "agentic")
OUT = pathlib.Path(os.environ.get("OUT", "lora/probe/out_agentic")); OUT.mkdir(parents=True, exist_ok=True)
MAX_ITERS = int(os.environ.get("MAX_ITERS", "4"))
MAXTOK = int(os.environ.get("MAX_NEW_TOKENS", "1200"))
rows = [json.loads(l) for l in open(os.environ.get("PROBE_FILE", "lora/probe/data/probe.jsonl"))]

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev)
if ADAPTER: m = PeftModel.from_pretrained(m, ADAPTER)
m.eval()

@torch.no_grad()
def gen(msgs):
    x = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
            return_tensors="pt", add_special_tokens=False).to(dev)
    y = m.generate(**x, max_new_tokens=MAXTOK, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True)

def dev_run(src, fn, arg):
    """Execute the model's function on one real-file arg; return (feedback_text, errored?)."""
    if not src.strip():
        return "your reply contained no ```python code block", True
    body = src + f"\n_r = {fn}(*{arg})\nprint('RETVAL', repr(_r))\n"
    r = _py(body, timeout=90)
    if r is None: return "it timed out (over 90s) -- likely reading the whole file inefficiently", True
    if r.returncode != 0:
        tail = [l for l in r.stderr.strip().splitlines() if l.strip()][-4:]
        return "\n".join(tail), True
    rv = [l for l in r.stdout.splitlines() if l.startswith("RETVAL")]
    return (rv[-1][7:] if rv else "(no value printed)"), False

def run_task(r):
    g = r["grader"]; fn = g.get("name", "")
    dev_arg = g["cases"][0][0]           # run on the first real file (dev); grading uses all hidden cases
    task = r["prompt"][-1]["content"]
    msgs = [dict(x) for x in r["prompt"]]
    last = ""
    for it in range(MAX_ITERS):
        out = gen(msgs); last = out
        msgs.append({"role": "assistant", "content": out})
        fb, errored = dev_run(code_block(out), fn, dev_arg)
        if it == MAX_ITERS - 1:
            break
        if errored:
            msg = ("I ran your function on a real data file and it FAILED:\n\n" + fb +
                   "\n\nDebug the cause and reply with the corrected, complete function in one ```python block.")
        else:
            msg = ("I ran your function on a real data file; it returned: " + fb +
                   ".\nCheck carefully that this is exactly the quantity the task asked for — re-read the task: \""
                   + task + "\". If the value is the wrong quantity (e.g. you computed something else), reply with a "
                   "corrected complete function in one ```python block; if it is correct, reply with the same function.")
        msgs.append({"role": "user", "content": msg})
    return last, grade(last, g), it + 1

res = []
for r in rows:
    final, correct, iters = run_task(r)
    res.append({**{k: r[k] for k in ("id", "family", "capability", "difficulty", "seen")},
                "model": TAG, "output": final, "correct": correct, "iters": iters})
    print(r["family"], "->", "PASS" if correct else "fail", f"({iters} iters)", flush=True)

(OUT / "agentic_results.jsonl").write_text("\n".join(json.dumps(x) for x in res) + "\n")
print("overall", round(sum(x["correct"] for x in res) / len(res), 3), "n", len(res))
