"""GRPO reward = the existing verifiable grader. For each sampled completion, common.grade() returns
correct/incorrect (numeric tolerance, label match, or executing generated code against hidden tests).
This IS the reward signal gen_data.py:494 already uses to vet reference answers. 1.0 correct / 0.0 wrong.
"""
import os, sys, pathlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # lora/ on path
from common import grade, code_block, _py

def _text(c):
    """trl passes conversational completions as [{'role','content'}]; plain ones as str."""
    return c[-1]["content"] if isinstance(c, list) else c

# --- figure-of-merit (RLVR, continuous) -------------------------------------
# The model writes `def select(d): -> bool mask` over diphoton candidates. Reward = Z = S/sqrt(B) in the
# H->yy signal window, computed on cached S/B candidate arrays. Continuous (natural GRPO advantage variance).
# Standard-recipe reference Z=6.15 (S=1371, B=49650). Degenerate/erroring/too-few-MC selections -> 0.
FOM_CACHE = os.environ.get("FOM_CACHE") or os.path.join(os.environ.get("SCRATCH", "."), "hyy_reftest/files/fom_cache.npz")
_FOM_TMPL = '''
import numpy as np
_c = np.load({cache!r}, mmap_mode="r")
KS = ["pt1","pt2","eta1","eta2","mass","tightID1","tightID2","iso1","iso2"]
_IDK = {{"tightID1","tightID2","iso1","iso2"}}   # bool so both `d['x']>0.5` and `... & d['x']` styles work
_get = lambda pre, k: (np.asarray(_c[pre+k]) > 0.5) if k in _IDK else np.asarray(_c[pre+k])
S = {{k: _get("S_", k) for k in KS}}; S_w = np.asarray(_c["S_weight"])
B = {{k: _get("B_", k) for k in KS}}; B_w = np.asarray(_c["B_weight"])
{src}
def _z():
    ms = np.asarray(select(S), dtype=bool); mb = np.asarray(select(B), dtype=bool)
    if ms.shape != S["mass"].shape or mb.shape != B["mass"].shape: return 0.0
    ws = ms & (S["mass"] > {lo}) & (S["mass"] < {hi})
    wb = mb & (B["mass"] > {lo}) & (B["mass"] < {hi})
    if int(wb.sum()) < {min_bkg}: return 0.0          # too few MC bkg -> sqrt(B) not trustworthy
    s = float(S_w[ws].sum()); b = float(B_w[wb].sum())
    if s <= 0 or b <= 0: return 0.0
    return s / b ** 0.5
with np.errstate(all="ignore"):
    print("FOMZ", _z())
'''

def fom_reward(text, g):
    """Continuous Z reward for one completion. Robust to missing/broken select()."""
    src = code_block(text)
    if "def select" not in src:
        return 0.0
    body = _FOM_TMPL.format(cache=g.get("cache", FOM_CACHE), src=src,
                            lo=g.get("lo", 120), hi=g.get("hi", 130), min_bkg=g.get("min_bkg", 10))
    r = _py(body, timeout=30)
    if r is None or r.returncode != 0:
        return 0.0
    for line in reversed(r.stdout.strip().splitlines()):
        if line.startswith("FOMZ"):
            try:
                return max(0.0, float(line.split()[1]))
            except (ValueError, IndexError):
                return 0.0
    return 0.0

def grade_reward(completions, grader, **kwargs):
    """trl reward_func: completions + the dataset's `grader` column. kind='fom' -> continuous Z; else 0.0/1.0."""
    texts = [_text(c) for c in completions]
    def one(tg):
        t, g = tg
        if g.get("kind") == "fom":
            return fom_reward(t, g)
        return 1.0 if grade(t, g) else 0.0
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, zip(texts, grader)))

if __name__ == "__main__":  # self-check
    g_num = {"kind": "nums", "vals": [4.0], "rtol": 0.02}
    g_choice = {"kind": "choice", "options": ["signal", "background"], "correct": "signal"}
    r = grade_reward(
        ["Final answer: 4.0", "Final answer: 7", [{"role": "assistant", "content": "Final answer: signal"}]],
        [g_num, g_num, g_choice])
    assert r == [1.0, 0.0, 1.0], r
    print("reward self-check ok:", r)

    if pathlib.Path(FOM_CACHE).exists():  # FOM path: standard recipe ~6.15, degenerate -> 0, select-all lower
        std = ("```python\nimport numpy as np\ndef select(d):\n"
               "    ae1=np.abs(d['eta1']); ae2=np.abs(d['eta2'])\n"
               "    crack=~((ae1>1.37)&(ae1<1.52)) & ~((ae2>1.37)&(ae2<1.52))\n"
               "    return ((d['tightID1']>0.5)&(d['tightID2']>0.5)&(d['iso1']>0.5)&(d['iso2']>0.5)\n"
               "            &(d['pt1']>35)&(d['pt2']>25)&crack\n"
               "            &(d['pt1']/d['mass']>0.35)&(d['pt2']/d['mass']>0.25))\n```")
        none_ = "```python\nimport numpy as np\ndef select(d):\n    return np.zeros(len(d['mass']),bool)\n```"
        allc  = "```python\nimport numpy as np\ndef select(d):\n    return np.ones(len(d['mass']),bool)\n```"
        fr = grade_reward([std, none_, allc, "no code here"], [{"kind": "fom"}] * 4)
        print("fom self-check:", [round(x, 3) for x in fr])
        # std recipe ~6.15; degenerate(none) and no-code -> 0; select-all is finite & positive (and, since the
        # gg-continuum MC has no jet-fakes, actually edges out std -> genuine GRPO headroom).
        assert abs(fr[0] - 6.15) < 0.3 and fr[1] == 0.0 and fr[2] > 0 and fr[3] == 0.0, fr
        print("fom self-check ok")
