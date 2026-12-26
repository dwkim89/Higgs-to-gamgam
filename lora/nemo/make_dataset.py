"""Convert $RUN/data/train.jsonl (chat prompt/completion) to the flat JSONL that NeMo AutoModel's
ColumnMappedTextInstructionDataset reads: columns `question` (system+user text) and `answer`
(assistant text). Also keeps `messages` (full chat) for the optional ChatDataset path.
-> $RUN/data/nemo_train.jsonl
"""
import json, os, pathlib, sys

RUN = pathlib.Path(os.environ.get("RUN", "lora/runs/latest"))
src = RUN / "data/train.jsonl"
dst = RUN / "data/nemo_train.jsonl"

def question(prompt):
    # join system + user turns (everything the model reads before answering) into one text
    return "\n\n".join(m["content"] for m in prompt if m["role"] != "assistant")

rows = [json.loads(l) for l in open(src)]
with open(dst, "w") as f:
    for r in rows:
        ans = r["completion"][0]["content"]
        f.write(json.dumps({"question": question(r["prompt"]), "answer": ans,
                            "messages": r["prompt"] + r["completion"]}) + "\n")

# self-check: count preserved, answers non-empty, messages end on the assistant answer
out = [json.loads(l) for l in open(dst)]
assert len(out) == len(rows), (len(out), len(rows))
assert all(o["answer"].strip() for o in out), "empty answer"
assert all(o["messages"][-1]["role"] == "assistant" for o in out), "messages not assistant-terminated"
print(f"wrote {len(out)} rows -> {dst}")
