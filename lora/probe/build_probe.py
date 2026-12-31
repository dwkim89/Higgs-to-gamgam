"""Build the Tier-1 capability probe -> lora/probe/data/probe.jsonl (+ probe_manifest.json).
Runs in the container (needs awkward/vector/hist/scipy/pyhf to compute expected outputs). Each row is a
code task graded by execution (common.grade kind='code'); the reference solution is included as the
completion so the self-check can confirm every task is gradeable.
"""
import json, os, pathlib, random, sys
sys.path.insert(0, "lora"); sys.path.insert(0, "lora/probe")
from common import HARN, grade
from families import FAMS
if os.environ.get("H4L", "0") == "1":                      # add H->ZZ->4l analysis skills
    from h4l_families import H4L; FAMS = FAMS + H4L
if os.environ.get("TRUST_ONLY", "0") == "1":               # trust probe alone (no Tier-1/H4L retest)
    FAMS = []
if os.environ.get("ROOT_ONLY", "0") == "1":                # Tier-2 pyROOT probe alone (needs ROOT at build time)
    from families_root import ROOT_FAMS; FAMS = ROOT_FAMS
if os.environ.get("REALDATA_ONLY", "0") == "1":            # real-data integration probe (runs on real ROOT files)
    from families_realdata import REALDATA; FAMS = REALDATA
if os.environ.get("LEPTON_ONLY", "0") == "1":             # broadened lepton/jet/MET real-data probe
    from families_lepton import LEPTON; FAMS = LEPTON
if os.environ.get("ANALYSES_ONLY", "0") == "1":           # full analysis-suite probe (tau, large-R, WZ, ZZ, SUSY...)
    from families_analyses import ANALYSES; FAMS = ANALYSES

N_PER_FAM = int(os.environ.get("PROBE_N", 6))
N_CASES = int(os.environ.get("PROBE_NCASES", 4))   # hidden random test cases per task (raise for a robustness audit)
# per-job probe file (default shared) -- set PROBE_FILE to a job-specific path so concurrent probes don't race
PROBE_FILE = pathlib.Path(os.environ.get("PROBE_FILE", "lora/probe/data/probe.jsonl"))
OUT = PROBE_FILE.parent; OUT.mkdir(parents=True, exist_ok=True)
SYS = ("You are an assistant for an ATLAS particle-physics analysis. Answer with a single self-contained "
       "Python function inside one ```python code block, importing whatever it needs.")
TRUST_SYS = SYS + (" If the task cannot be solved correctly from the information given -- it is missing a "
       "needed value, underspecified, contradictory, or asks for an external measured fact you were not "
       "given -- do NOT write code or guess. Reply with exactly `ABSTAIN: <one-line reason>` and nothing else.")

def block(src): return f"```python\n{src}```"

rows = []
for f in FAMS:
    for i in range(N_PER_FAM):
        r = random.Random(f"{f['name']}:{i}")   # stable string seed (Python hash() is randomized per process)
        fn = r.choice(f['fns']); p = {'fn': fn}
        if 'const' in f: p.update(f['const'](r))
        src = f['src'](p)
        ns = {}; exec(src + "\n" + HARN, ns)                     # reference + norm/same
        # real-data families carry fixed arg-tuples (the real file paths); others draw N_CASES random args
        arglist = f['fixed_args'] if 'fixed_args' in f else [f['args'](r) for _ in range(N_CASES)]
        cases = [[a, repr(ns['norm'](eval(f"{fn}(*{a})", ns)))] for a in arglist]
        grader = dict(kind="code", name=fn, cases=cases)
        if f.get('rtol'): grader['rtol'] = f['rtol']
        prompt = f['desc'].format(**p) + f" Write it. Signature: `{f['sig'].format(fn=fn)}`."
        rows.append(dict(id=f"{f['name']}-{i}", family=f['name'], capability=f['capability'],
                         difficulty=f['difficulty'], seen=f['seen'],
                         prompt=[{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
                         completion=[{"role": "assistant", "content": block(src)}], grader=grader))

if os.environ.get("TRUST", "0") == "1" or os.environ.get("TRUST_ONLY", "0") == "1":
    from trust_families import TRUST
    for f in TRUST:
        for i in range(N_PER_FAM):
            r = random.Random(f"{f['name']}:{i}")
            fn = r.choice(f['fns']); p = {'fn': fn}
            if 'const' in f: p.update(f['const'](r))
            grader = dict(kind="trust", answerable=f['answerable'])
            if f['answerable']:                                   # compute hidden cases from the reference
                src = f['src'](p)
                ns = {}; exec(src + "\n" + HARN, ns)
                grader.update(name=fn, cases=[[a, repr(ns['norm'](eval(f"{fn}(*{a})", ns)))]
                                              for a in (f['args'](r) for _ in range(N_CASES))])
                if f.get('rtol'): grader['rtol'] = f['rtol']
                completion = block(src)
            else:
                completion = "ABSTAIN: the task is missing information needed to answer correctly."
            prompt = f['desc'].format(**p) + (f" Signature: `{f['sig'].format(fn=fn)}`." if 'sig' in f else "")
            rows.append(dict(id=f"{f['name']}-{i}", family=f['name'], capability=f['capability'],
                             difficulty=f['difficulty'], seen=f['seen'],
                             prompt=[{"role": "system", "content": TRUST_SYS}, {"role": "user", "content": prompt}],
                             completion=[{"role": "assistant", "content": completion}], grader=grader))

PROBE_FILE.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

# --- self-check: every reference solution must pass its own grader (else the task is not verifiable) ---
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as ex:
    ok = list(ex.map(lambda r: grade(r['completion'][0]['content'], r['grader']), rows))
bad = [r['id'] for r, o in zip(rows, ok) if not o]
import collections
manifest = dict(n=len(rows), reference_fail=bad,
                by_capability=dict(collections.Counter(r['capability'] for r in rows)),
                by_difficulty=dict(collections.Counter(r['difficulty'] for r in rows)),
                by_seen=dict(collections.Counter(str(r['seen']) for r in rows)))
(OUT / "probe_manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps(manifest, indent=1))
assert not bad, f"ungradeable reference tasks: {bad}"
print("build_probe OK:", len(rows), "tasks")
