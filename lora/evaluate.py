"""Greedy-generate answers for test_id + test_ood with base and LoRA-tuned model, grade them. -> $RUN/results.jsonl"""
import json, re, sys, time, torch
sys.path.insert(0, "lora")
from common import grade, effective, RUN
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

name = json.load(open(RUN / "config.json"))["model"]
rows = [json.loads(l) for n in ("test_id", "test_ood", "test_retain") if (RUN / f"data/{n}.jsonl").exists() for l in open(RUN / f"data/{n}.jsonl")]
tok = AutoTokenizer.from_pretrained(name, padding_side="left"); dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(dev)
m = PeftModel.from_pretrained(m, str(RUN / "adapter")); m.eval()

def rep(t, n=4):  # fraction of repeated word 4-grams = degeneration indicator
    w = t.split(); g = [tuple(w[i:i+n]) for i in range(len(w) - n + 1)]
    return 0.0 if not g else 1 - len(set(g)) / len(g)

@torch.no_grad()
def run(tag, ctx):
    out = []; t0 = time.time()
    rows_s = sorted(rows, key=lambda r: len(r["prompt"][-1]["content"]))
    for i in range(0, len(rows_s), 16):
        b = rows_s[i:i+16]
        x = tok([tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in b], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with ctx():
            y = m.generate(**x, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, seq in zip(b, y):
            t = tok.decode(seq[x["input_ids"].shape[1]:], skip_special_tokens=True)
            ref = r["completion"][0]["content"]
            out.append(dict(id=r["id"], family=r["family"], category=r["category"], difficulty=r["difficulty"], split=r["split"], model=tag,
                            prompt=r["prompt"][-1]["content"], output=t, graded=effective(t, r["grader"]), reference=ref, correct=grade(t, r["grader"]),
                            format_ok=bool(re.search(r"final answer\s*:", t, re.I)) if r["grader"]["kind"] in ("nums", "log10", "choice") else (("```" in t) if r["grader"]["kind"] == "code" else True),
                            rep=rep(t), n_words=len(t.split()), ref_words=len(ref.split())))
        print(tag, i + len(b), "/", len(rows_s), f"{time.time()-t0:.0f}s", flush=True)
    return out
res = run("base", m.disable_adapter) + run("lora", lambda: __import__("contextlib").nullcontext())
open(RUN / "results.jsonl", "w").write("\n".join(json.dumps(r) for r in res) + "\n")
for tag in ("base", "lora"):
    r = [x for x in res if x["model"] == tag]; print(tag, "acc", sum(x["correct"] for x in r) / len(r))
