"""Deterministic retrieval over lora/kb.md (TF-IDF cosine, stdlib only). Same retriever for train, test and inference."""
import math, pathlib, re
from collections import Counter

KB = pathlib.Path(__file__).with_name("kb.md")
CHUNKS = [(h.strip(), b.strip()) for h, b in re.findall(r"^## ([^\n]+)\n(.+?)(?=^## |\Z)", KB.read_text(), re.S | re.M)]
STOP = set("a an the of to in is are and or for with from by as at be it this that what which how why does do we our used use was".split())
tok = lambda s: [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()) if w not in STOP]
_tf = [Counter(tok(h + " " + b)) for h, b in CHUNKS]
_idf = {w: math.log(1 + len(_tf) / sum(w in t for t in _tf)) for t in _tf for w in t}
_vec = lambda c: {w: n * _idf.get(w, 0) for w, n in c.items()}
_norm = lambda v: math.sqrt(sum(x * x for x in v.values())) or 1.0
_dv = [_vec(t) for t in _tf]

def scores(q):
    qv = _vec(Counter(tok(q))); qn = _norm(qv)
    return [sum(qv.get(w, 0) * x for w, x in d.items()) / (qn * _norm(d)) for d in _dv]

def retrieve(q, k=2):
    """Indices of the k best chunks (ties broken by order, so fully deterministic)."""
    s = scores(q); return sorted(range(len(CHUNKS)), key=lambda i: (-s[i], i))[:k]

def with_context(q, k=2, min_score=0.0):
    """min_score: no notes when the best chunk scores below it (keeps calculation questions free of distractors)."""
    if max(scores(q)) < min_score: return q
    ctx = "\n".join(f"[{CHUNKS[i][0]}] {CHUNKS[i][1]}" for i in retrieve(q, k))
    return f"Reference notes (may be irrelevant):\n{ctx}\n\nQuestion: {q}"

if __name__ == "__main__":
    assert len(CHUNKS) >= 14, len(CHUNKS)
    assert CHUNKS[retrieve("What is the integrated luminosity?")[0]][0] == "Integrated luminosity"
    assert CHUNKS[retrieve("ggH cross-section in pb?")[0]][0] == "Signal samples and cross-sections"
    print("ok", [h for h, _ in CHUNKS])
