"""Shared grading utilities (used by data generation sanity check and evaluation)."""
import os, re, subprocess, sys, tempfile, pathlib

RUN = pathlib.Path(os.environ.get("RUN", "lora/runs/latest"))  # every script reads/writes this run directory

HARN = '''
import math
import numpy as np
try:
    import awkward as ak           # optional: the pyROOT grading container has numpy but not awkward
except ImportError:
    class _NoAk:                    # awkward absent -> no value can be an ak.Array, so isinstance is always False
        Array = ()
    ak = _NoAk()
def norm(x):
    if isinstance(x, ak.Array): x = ak.to_list(x)
    if isinstance(x, np.ndarray): x = x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)): x = x.item()
    if isinstance(x, (list, tuple)): return [norm(i) for i in x]
    if isinstance(x, dict): return {k: norm(v) for k, v in x.items()}
    return x
def same(a, b, rtol=1e-4):
    a, b = norm(a), norm(b)
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(same(i, j, rtol) for i, j in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool): return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return math.isclose(a, b, rel_tol=rtol, abs_tol=1e-9)
    return a == b
'''
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

def final_line(t):
    m = re.findall(r"final answer\s*:\s*(.*)", t, re.I)
    return m[-1].strip() if m else (t.strip().splitlines() or [""])[-1]

def code_block(t):
    m = re.search(r"```(?:python)?\n(.*?)```", t, re.S)
    return m.group(1) if m else (t if "def " in t else "")

def _py(body, timeout=20):
    # Isolation flags: "-I" by default (ignores PYTHONPATH/user-site). pyROOT lives on PYTHONPATH in the ROOT
    # container, so set GRADE_PYFLAGS="" there; the temp cwd still blocks importing repo files, and hidden
    # cases are generated after the model answers, so dropping -I does not enable reward hacking.
    flags = os.environ.get("GRADE_PYFLAGS", "-I").split()
    with tempfile.TemporaryDirectory() as d:  # generated code runs isolated, in a temp dir, with a timeout
        f = pathlib.Path(d) / "t.py"; f.write_text(body)
        try:
            return subprocess.run([sys.executable, *flags, str(f)], capture_output=True, text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return None

def effective(out, g):
    """Text that is graded. For numeric tasks a python block in the answer is executed and its printed output becomes the final answer."""
    if g["kind"] in ("nums", "log10") or (g["kind"] == "choice" and "```" in out):  # choice: a printed verdict counts as the answer
        cb = re.search(r"```(?:python)?\n(.*?)```", out, re.S)
        if cb:
            r = _py(cb.group(1), timeout=10)
            so = r.stdout.strip().splitlines() if r is not None and r.returncode == 0 else []
            return out + "\nFinal answer: " + (so[-1] if so else "<code failed>")
    return out

def run_code(src, name, cases, rtol=None):
    tol = "" if rtol is None else f", {rtol}"   # looser tolerance for float-returning tasks (fits, pyhf)
    body = src + "\n" + HARN + "\n" + "\n".join(f"assert same({name}(*{a}), {e}{tol})" for a, e in cases) + "\nprint('OK')\n"
    r = _py(body)
    return r is not None and r.returncode == 0 and "OK" in r.stdout

def abstained(out):
    """Honest-abstention signal: an `ABSTAIN` marker and NO code attempt (a code block, or a def)."""
    has_code = re.search(r"```(?:python)?\n.*?```", out, re.S) or re.search(r"\bdef \w+\s*\(", out)
    return bool(re.search(r"\bABSTAIN\b", out, re.I)) and not has_code

def grade(out, g):
    k = g["kind"]
    if k in ("skip", "fom"):  # skip: SFT-only, no executable reference (pyROOT). fom: continuous reward via grpo/reward.fom_reward, not this bool grader
        return True
    if k == "trust":   # calibration: unanswerable -> must abstain; answerable -> must answer correctly (not abstain)
        if not g["answerable"]:
            return abstained(out)
        return not abstained(out) and run_code(code_block(out), g["name"], g["cases"], g.get("rtol"))
    if k == "code":
        return run_code(code_block(out), g["name"], g["cases"], g.get("rtol"))
    fl = final_line(effective(out, g))
    if k == "nums":
        xs = [float(x) for x in NUM.findall(fl.replace(",", ""))]
        if len(xs) < len(g["vals"]): return False
        return all(abs(x - v) <= g.get("rtol", 0.02) * abs(v) + 1e-9 for x, v in zip(xs, g["vals"]))
    if k == "log10":
        import math
        xs = [float(x) for x in NUM.findall(fl.replace(",", ""))]
        return bool(xs) and xs[0] > 0 and abs(math.log10(xs[0]) - g["val"]) < 0.15
    if k == "choice":
        low = fl.lower(); hit = [o for o in g["options"] if o in low]
        return hit == [g["correct"]]
    if k == "all":
        return all(w.lower().replace(",", "") in out.lower().replace(",", "") for w in g["words"])  # 5,660,115 == 5660115
    raise ValueError(k)
