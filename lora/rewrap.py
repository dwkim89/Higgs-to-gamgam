"""Eval-only run: reuse SRC's adapter and training data, rebuild test prompts with the current lora/kb.md. Usage: rewrap.py SRC DST "note" [min_score]"""
import json, os, pathlib, shutil, sys
sys.path.insert(0, "lora"); from rag import with_context, retrieve, CHUNKS
src, dst, note = map(str, sys.argv[1:4]); ms = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
S, D = pathlib.Path("lora/runs") / src, pathlib.Path("lora/runs") / dst
assert not (D / "results.jsonl").exists(), f"{D} already has results"
(D / "data").mkdir(parents=True, exist_ok=True)
for f in ("train_log.json", "data/train.jsonl", "data/leak.json"): shutil.copy(S / f, D / f)
if not (D / "adapter").exists(): os.symlink((S / "adapter").resolve(), D / "adapter")
c = json.load(open(S / "config.json")); c.pop("findings", None); c.update(run=dst, note=note, eval_only_from=src, rag_min_score=ms)
json.dump(c, open(D / "config.json", "w"), indent=1)
fq = []
for n in ("test_id", "test_ood", "test_retain"):
    rows = [json.loads(l) for l in open(S / f"data/{n}.jsonl")]
    for r in rows:
        q = r["prompt"][-1]["content"].split("\n\nQuestion: ", 1)[-1]; r["prompt"][-1]["content"] = with_context(q, min_score=ms)
        if "gold" in r: fq.append(r["gold"] in [CHUNKS[i][0] for i in retrieve(q)])
    (D / f"data/{n}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
leak = json.load(open(D / "data/leak.json")); leak["rag_recall_at_2"] = sum(fq) / len(fq); json.dump(leak, open(D / "data/leak.json", "w"))
print("rewrapped", dst, "fact recall@2", round(leak["rag_recall_at_2"], 3))
