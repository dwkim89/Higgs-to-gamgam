"""Run a model on the Tier-1 probe and write a capability boundary map.
Env: MODEL (base to load), ADAPTER (optional LoRA; evaluated as 'tuned' vs adapter-off 'base'),
     TAG_BASE / TAG_TUNED (labels, e.g. base/SFT/GRPO), OUT (dir, default lora/probe/out).
Mirrors evaluate.py (greedy batched generation + common.grade).
"""
import json, os, pathlib, collections, sys
sys.path.insert(0, "lora")
from common import grade, effective
# Two-phase for Tier-2 (ROOT lives in a different container than the GPU model):
#   GEN_ONLY=1  -> generate answers (GPU/nemo container), write OUT/outputs.jsonl, no grading.
#   GRADE_ONLY=1-> read OUT/outputs.jsonl, grade (ROOT container), write results + boundary map.
# Default (neither) runs both in one process (Tier-1/H4L/trust, where the grader needs no ROOT).
GEN_ONLY = os.environ.get("GEN_ONLY", "0") == "1"; GRADE_ONLY = os.environ.get("GRADE_ONLY", "0") == "1"
TAG_BASE = os.environ.get("TAG_BASE", "base"); TAG_TUNED = os.environ.get("TAG_TUNED", "tuned")
OUT = pathlib.Path(os.environ.get("OUT", "lora/probe/out")); OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(os.environ.get("PROBE_FILE", "lora/probe/data/probe.jsonl"))]
GRADERS = {r["id"]: r["grader"] for r in rows}

if not GRADE_ONLY:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    MODEL = os.environ["MODEL"]; ADAPTER = os.environ.get("ADAPTER", "")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev)
    tags = [(TAG_BASE, None)]
    if ADAPTER:
        m = PeftModel.from_pretrained(m, ADAPTER); tags = [(TAG_BASE, m.disable_adapter), (TAG_TUNED, None)]
    m.eval()

if GRADE_ONLY:                                            # phase 2: read generated answers, grade with ROOT present
    res = [json.loads(l) for l in open(OUT / "outputs.jsonl")]
    for x in res: x["correct"] = grade(x["output"], GRADERS[x["id"]])
else:
    import torch, contextlib, time
    @torch.no_grad()
    def run(label, ctx):
        out = []; t0 = time.time(); rs = sorted(rows, key=lambda r: len(r["prompt"][-1]["content"]))
        for i in range(0, len(rs), 16):
            b = rs[i:i+16]
            x = tok([tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in b],
                    return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with (ctx() if ctx else contextlib.nullcontext()):
                y = m.generate(**x, max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", "512")), do_sample=False, pad_token_id=tok.pad_token_id)
            for r, seq in zip(b, y):
                t = tok.decode(seq[x["input_ids"].shape[1]:], skip_special_tokens=True)
                out.append({**{k: r[k] for k in ("id", "family", "capability", "difficulty", "seen")},
                            "model": label, "output": t, "correct": None if GEN_ONLY else grade(t, r["grader"])})
            print(label, i + len(b), "/", len(rs), f"{time.time()-t0:.0f}s", flush=True)
        return out
    res = [x for label, ctx in tags for x in run(label, ctx)]
    (OUT / "outputs.jsonl").write_text("\n".join(json.dumps(r) for r in res) + "\n")   # handoff to the grade phase
    if GEN_ONLY:
        print("GEN_ONLY: wrote", OUT / "outputs.jsonl", f"({len(res)} answers)"); sys.exit(0)

(OUT / "probe_results.jsonl").write_text("\n".join(json.dumps(r) for r in res) + "\n")

# ---- boundary map ----
labels = list(dict.fromkeys(x["model"] for x in res))   # first-seen order (base then tuned); works in GRADE_ONLY too
def acc(sel): return (sum(x["correct"] for x in sel) / len(sel)) if sel else float("nan")
def tab(key, keys):
    md = ["| " + key + " | " + " | ".join(labels) + " | n |", "|" + "---|" * (len(labels) + 2)]
    for k in keys:
        n = len({x["id"] for x in res if str(x[key]) == str(k)}) if False else len([x for x in res if str(x[key]) == str(k) and x["model"] == labels[0]])
        md.append(f"| {k} | " + " | ".join(f"{acc([x for x in res if str(x[key])==str(k) and x['model']==L]):.0%}" for L in labels) + f" | {n} |")
    return "\n".join(md)

_MODEL = os.environ.get("MODEL", "?"); _ADAPTER = os.environ.get("ADAPTER", "")
M = ["# capability boundary map\n", f"Model: `{_MODEL}`" + (f" + adapter `{_ADAPTER}`" if _ADAPTER else "") + "\n",
     "**Overall** " + " · ".join(f"{L} {acc([x for x in res if x['model']==L]):.0%}" for L in labels) + "\n",
     "## By capability (framework)\n" + tab("capability", sorted({r["capability"] for r in rows})),
     "\n## By difficulty\n" + tab("difficulty", ["easy", "medium", "hard"]),
     "\n## By seen vs unseen (was the model trained on something similar?)\n" + tab("seen", ["True", "False"]),
     "\n## Per family\n" + tab("family", sorted({r["family"] for r in rows}))]
# weakest-family example failures (on the most-tuned model)
L = labels[-1]; weak = sorted({r["family"] for r in rows}, key=lambda f: acc([x for x in res if x["family"]==f and x["model"]==L]))[:3]
M.append("\n## Example failures (" + L + ", weakest families)\n")
for f in weak:
    ex = next((x for x in res if x["family"] == f and x["model"] == L and not x["correct"]), None)
    if ex: M.append(f"**{f}** — {ex['capability']}/{ex['difficulty']}\n\n```\n{ex['output'][:600]}\n```\n")
(OUT / "boundary_map.md").write_text("\n".join(M))
json.dump({L: {"overall": acc([x for x in res if x["model"]==L]),
               "by_capability": {c: acc([x for x in res if x["capability"]==c and x["model"]==L]) for c in {r["capability"] for r in rows}},
               "by_seen": {s: acc([x for x in res if str(x["seen"])==s and x["model"]==L]) for s in ("True","False")}} for L in labels},
          open(OUT / "boundary.json", "w"), indent=1)
for L in labels: print(L, "overall", round(acc([x for x in res if x["model"]==L]), 3))
print("wrote", OUT / "boundary_map.md")
