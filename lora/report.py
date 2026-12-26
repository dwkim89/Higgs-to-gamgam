"""Build $RUN/REPORT.md + $RUN/plots/*.png + $RUN/metrics.json, then refresh lora/runs/INDEX.md (progress across runs)."""
import json, math, pathlib, collections
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys; sys.path.insert(0, "lora")
from common import RUN
L = RUN; P = L / "plots"; P.mkdir(exist_ok=True); CFG = json.load(open(L / "config.json"))
log = json.load(open(L / "train_log.json")); leak = json.load(open(L / "data/leak.json"))
res = [json.loads(l) for l in open(L / "results.jsonl")]
tr = [json.loads(l) for l in open(L / "data/train.jsonl")]
from common import NUM, grade
G = {json.loads(l)["id"]: json.loads(l)["grader"] for n in ("test_id", "test_ood", "test_retain") if (L / f"data/{n}.jsonl").exists() for l in open(L / f"data/{n}.jsonl")}
def lenient(r):  # format-agnostic: correct number(s)/label anywhere in the output (code is graded identically)
    g, t = G[r["id"]], r.get("graded", r["output"])
    if g["kind"] == "nums":
        xs = [float(x) for x in NUM.findall(t.replace(",", ""))]
        return all(any(abs(x - v) <= g.get("rtol", 0.02) * abs(v) + 1e-9 for x in xs) for v in g["vals"])
    if g["kind"] == "log10":
        import math as m_; return any(x > 0 and abs(m_.log10(x) - g["val"]) < 0.15 for x in (float(y) for y in NUM.findall(t.replace(",", ""))))
    if g["kind"] == "choice":
        low = t.lower(); return [o for o in g["options"] if o in low] == [g["correct"]]
    return r["correct"]
def fmt_ok(r):  # same rule for every run: numeric = 'Final answer:' or a python block; label = 'Final answer:'; code = a code block
    k, t = G[r["id"]]["kind"], r["output"]; fa = "final answer" in t.lower()
    return (fa or "```" in t) if k in ("nums", "log10") else fa if k == "choice" else ("```" in t) if k == "code" else True
for r in res: r["lenient"] = lenient(r); r["format_ok"] = fmt_ok(r)
C = {"base": "#8a8a8a", "lora": "#1f77b4"}; plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def wilson(k, n, z=1.96):
    if n == 0: return 0, 0, 0
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)
def acc(rows): return wilson(sum(r["correct"] for r in rows), len(rows))
sel = lambda **k: [r for r in res if all(r[a] == b for a, b in k.items())]
cats = [c for c in ("stats", "physics", "analysis_facts", "code", "general") if any(r["category"] == c for r in res)]; md = []; A = md.append
SPL = [s for s in ("id", "ood", "retain") if any(r["split"] == s for r in res)]
TITLE = {"id": "ID test (unseen params + phrasing)", "ood": "OOD test (unseen problem families)", "retain": "Retention (general tasks, never trained)"}

# ---- 1 training dynamics  (cat_loss = per-epoch held-out loss; only the trl backend produces it)
h = [x for x in log["history"] if "loss" in x]
cl = log.get("cat_loss") or []
fig, axf = plt.subplots(1, 2 if cl else 1, figsize=(11 if cl else 5.5, 3.6), squeeze=False); ax = axf[0]
ax[0].plot([x["step"] for x in h], [x["loss"] for x in h], color=C["lora"]); ax[0].set(xlabel="step", ylabel="train loss (completion tokens)", title="Training loss")
if cl:
    g = collections.defaultdict(list)
    for e in cl:
        for k, v in e.items():
            if k != "epoch": g[k].append((e["epoch"], v))
    for k, v in g.items(): ax[1].plot(*zip(*v), marker="o", ms=3, ls="-" if k.startswith("id") else "--", label=k)
    ax[1].set(xlabel="epoch", ylabel="held-out answer loss", yscale="log", title="Held-out loss per split/category (id = solid, ood = dashed)"); ax[1].legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(P / "training.png", dpi=110); plt.close(fig)

# ---- 2 accuracy by category / split
fig, ax = plt.subplots(1, len(SPL), figsize=(5.5 * len(SPL), 3.8), sharey=True)
for a, sp in zip(ax, SPL):
    cs = [c for c in cats if sel(split=sp, category=c, model="base")]
    for j, tag in enumerate(("base", "lora")):
        v = [acc(sel(split=sp, category=c, model=tag)) for c in cs]
        a.bar(np.arange(len(cs)) + (j - .5) * .38, [x[0] for x in v], .38, yerr=[[max(0, x[0] - x[1]) for x in v], [max(0, x[2] - x[0]) for x in v]], color=C[tag], label=tag, capsize=2)
    a.set_xticks(range(len(cs)), cs); a.set_title(TITLE[sp]); a.set_ylim(0, 1.05)
ax[0].set_ylabel("accuracy (95% Wilson CI)"); ax[0].legend(); fig.tight_layout(); fig.savefig(P / "acc_category.png", dpi=110); plt.close(fig)

# ---- 3 per family
fams = sorted({r["family"] for r in res}, key=lambda f: (sel(family=f)[0]["split"], sel(family=f)[0]["category"], f))
fig, ax = plt.subplots(figsize=(7, 0.28 * len(fams) + 1))
y = np.arange(len(fams))
for j, tag in enumerate(("base", "lora")):
    ax.barh(y + (j - .5) * .4, [acc(sel(family=f, model=tag))[0] for f in fams], .4, color=C[tag], label=tag)
ax.set_yticks(y, [f"{f} ({sel(family=f)[0]['split']}, {sel(family=f)[0]['difficulty']})" for f in fams], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1.02); ax.legend(); ax.set_xlabel("accuracy")
fig.tight_layout(); fig.savefig(P / "acc_family.png", dpi=110); plt.close(fig)

# ---- 4 behaviour
def mean(rows, k): return float(np.mean([r[k] for r in rows])) if rows else float("nan")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, (k, t) in zip(ax, (("format_ok", "format compliance"), ("rep", "repetition (repeated 4-grams)"), ("len", "output length / reference length"))):
    for j, tag in enumerate(("base", "lora")):
        v = [mean([dict(len=r["n_words"] / max(1, r["ref_words"]), **r) for r in sel(category=c, model=tag)], k) if k != "len" else
             float(np.mean([r["n_words"] / max(1, r["ref_words"]) for r in sel(category=c, model=tag)])) for c in cats]
        a.bar(np.arange(len(cats)) + (j - .5) * .38, v, .38, color=C[tag], label=tag)
    a.set_xticks(range(len(cats)), cats, rotation=20, fontsize=8); a.set_title(t, fontsize=9)
ax[0].legend(); fig.tight_layout(); fig.savefig(P / "behaviour.png", dpi=110); plt.close(fig)

# ---- 5 leakage
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for a, (k, t) in zip(ax, (("raw", "raw 4-gram Jaccard (max vs any train prompt)"), ("masked", "numbers masked (template similarity)"))):
    a.hist(leak[f"sim_{k}_id"], bins=20, range=(0, 1), alpha=.7, label="ID test", color="#2ca02c"); a.hist(leak[f"sim_{k}_ood"], bins=20, range=(0, 1), alpha=.7, label="OOD test", color="#d62728")
    a.set_title(t, fontsize=9); a.set_xlabel("max similarity")
ax[0].legend(); fig.tight_layout(); fig.savefig(P / "leakage.png", dpi=110); plt.close(fig)

# ================= markdown =================
cnt = collections.Counter((r["split"], r["category"]) for r in res if r["model"] == "base"); ctr = collections.Counter(r["category"] for r in tr)
A(f"# H→γγ LoRA SFT — run `{CFG['run']}`\n")
A(f"> {CFG['note']}\n")
if CFG.get("findings"): A(f"**Findings:** {CFG['findings']}\n")
A("Settings: " + ", ".join(f"`{k}={v}`" for k, v in CFG.items() if k not in ("run", "note", "findings")) + "\n")
A(f"Model `{log['model']}` · LoRA r={CFG.get('lora_r', 16)} on all linear layers · {log['trainable']/1e6:.1f}M trainable of {log['total']/1e6:.0f}M params · {log['epochs']} epochs · {log['n_train']} train examples · {log['seconds']:.0f}s on {CFG.get('backend', 'trl')}.\n")
tot = {t: acc(sel(model=t)) for t in ("base", "lora")}
A(f"**Headline:** overall accuracy base **{tot['base'][0]:.1%}** → LoRA **{tot['lora'][0]:.1%}** (n={len(sel(model='lora'))}). "
  f"ID {acc(sel(model='base', split='id'))[0]:.1%} → {acc(sel(model='lora', split='id'))[0]:.1%}; OOD {acc(sel(model='base', split='ood'))[0]:.1%} → {acc(sel(model='lora', split='ood'))[0]:.1%}.\n")
if "retain" in SPL:
    rb, rl = acc(sel(model="base", split="retain")), acc(sel(model="lora", split="retain"))
    A(f"**Forgetting check:** on general tasks never trained on (plain Python, general knowledge), base **{rb[0]:.0%}** → LoRA **{rl[0]:.0%}** (n={len(sel(model='lora', split='retain'))}). "
      "A drop here means the adapter has degraded abilities outside the fine-tuning domain (catastrophic forgetting). The `retain/general` curve in the training plot tracks it per epoch.\n")
A("## 1. Data and leakage control\n")
A("| split | " + " | ".join(cats) + " |\n|---|" + "---|" * len(cats))
A("| train | " + " | ".join(str(ctr[c]) for c in cats) + " |")
for s in SPL: A(f"| test_{s} | " + " | ".join(str(cnt[(s, c)]) for c in cats) + " |")
A("\nEvery answer is auto-graded: numeric tolerance (2%), label choice, required keywords, or **executing generated code against hidden test cases**.\n")
A("Leakage rules: (1) **OOD families** (Asimov significance, signal strength μ, ndf, χ²-verdict, awkward mask, polyfit) never appear in training; "
  "(2) **ID families** use a phrasing template not used in train and parameter draws disjoint from train; (3) test inputs for code are hidden random cases.\n")
f = lambda k: (np.mean(leak[k]), np.max(leak[k]))
A("| check | result |\n|---|---|")
A(f"| exact prompt overlap test↔train | {leak['exact_prompt_overlap']} |\n| exact answer overlap test↔train | {leak['exact_answer_overlap']} |\n| OOD families present in train | {leak['family_overlap_ood'] or 'none'} |\n| reference answers failing own grader | {len(leak['reference_fail'])} |" + (f"\n| RAG: gold chunk in top-2 (fact test rows) | {leak['rag_recall_at_2']:.0%} |" if leak.get('rag_recall_at_2') is not None else ''))
A(f"| max prompt similarity, raw (mean / max) ID | {f('sim_raw_id')[0]:.2f} / {f('sim_raw_id')[1]:.2f} |\n| … OOD | {f('sim_raw_ood')[0]:.2f} / {f('sim_raw_ood')[1]:.2f} |")
A(f"| max prompt similarity, numbers masked ID | {f('sim_masked_id')[0]:.2f} / {f('sim_masked_id')[1]:.2f} |\n| … OOD | {f('sim_masked_ood')[0]:.2f} / {f('sim_masked_ood')[1]:.2f} |\n")
A("Reading: ID tests share *problem structure* with train (high masked similarity is expected — that is what ID means) but not parameters, phrasing or answers. "
  "`analysis_facts` ID tests are only re-phrasings of facts seen in training, so that category measures recall, not generalisation. OOD is the fair test of transfer.\n")
A("![leak](plots/leakage.png)\n")
A("## 2. Training dynamics\n![train](plots/training.png)\n")
if cl:
    first, last = cl[0], cl[-1]
    A("| held-out group | loss epoch 0 | loss final |\n|---|---|---|")
    for k in first:
        if k != "epoch": A(f"| {k} | {first[k]:.2f} | {last[k]:.2f} |")
    A("\nLoss is computed on answer tokens only. A group whose loss stops improving (or rises) while train loss falls signals overfitting.\n")
A("## 3. Accuracy\n![cat](plots/acc_category.png)\n")
A("| category | split | n | base | LoRA | Δ |\n|---|---|---|---|---|---|")
for sp in SPL:
    for c in cats:
        b, l = acc(sel(split=sp, category=c, model="base")), acc(sel(split=sp, category=c, model="lora"))
        if len(sel(split=sp, category=c, model="base")): A(f"| {c} | {sp} | {len(sel(split=sp, category=c, model='base'))} | {b[0]:.0%} [{b[1]:.0%},{b[2]:.0%}] | {l[0]:.0%} [{l[1]:.0%},{l[2]:.0%}] | {l[0]-b[0]:+.0%} |")
A("\n**Format-agnostic accuracy** (correct number/label anywhere in the output, not only after `Final answer:`) — separates 'knows the answer' from 'follows the format':\n\n| category | split | base | LoRA |\n|---|---|---|---|")
for sp in SPL:
    for c in cats:
        rb = sel(split=sp, category=c, model="base")
        if rb: A(f"| {c} | {sp} | {np.mean([r['lenient'] for r in rb]):.0%} | {np.mean([r['lenient'] for r in sel(split=sp, category=c, model='lora')]):.0%} |")
A("\n**By difficulty**\n\n| difficulty | split | n | base | LoRA |\n|---|---|---|---|---|")
for d in ("easy", "medium", "hard"):
    for sp in SPL:
        rb = sel(difficulty=d, split=sp, model="base")
        if rb: A(f"| {d} | {sp} | {len(rb)} | {acc(rb)[0]:.0%} | {acc(sel(difficulty=d, split=sp, model='lora'))[0]:.0%} |")
A("\n**By problem family**\n\n![fam](plots/acc_family.png)\n")
A("## 4. Behaviour beyond accuracy\n![beh](plots/behaviour.png)\n")
A("| model | format compliance | repetition | length / reference | mean words |\n|---|---|---|---|---|")
for t in ("base", "lora"):
    r = sel(model=t); A(f"| {t} | {mean(r,'format_ok'):.0%} | {mean(r,'rep'):.3f} | {np.mean([x['n_words']/max(1,x['ref_words']) for x in r]):.2f} | {mean(r,'n_words'):.0f} |")
A("\nFormat compliance = ends with `Final answer:` (numeric/label tasks) or contains a code block (code tasks). Repetition = share of repeated word 4-grams (degeneration).\n")
A("## 5. Examples (intermediate reasoning and final answers)\n")
cut = lambda s, n=420: (s if len(s) <= n else s[:n] + " …").replace("\n", "<br>").replace("|", "\\|")
for sp in SPL:
    for c in cats:
        lo = sel(split=sp, category=c, model="lora")
        if not lo: continue
        ex = [("LoRA wrong", next((r for r in lo if not r["correct"]), None)), ("LoRA right", next((r for r in lo if r["correct"]), None))]
        for tag, r in ex:
            if r is None: continue
            b = next(x for x in sel(model="base") if x["id"] == r["id"])
            A(f"**{c} / {sp} / {r['family']} — {tag}**\n\n| | |\n|---|---|\n| prompt | {cut(r['prompt'])} |\n| reference | {cut(r['reference'])} |\n| base ({'✓' if b['correct'] else '✗'}) | {cut(b['output'])} |\n| LoRA ({'✓' if r['correct'] else '✗'}) | {cut(r['output'])} |\n")
A("## 6. Caveats\n- Single run, one seed, 0.5B model; differences of a few points on n≈8 per family are noise (see CIs).\n- Synthetic data are template-generated: ID accuracy partly measures template familiarity.\n- Word-count repetition and keyword grading are crude proxies; code is judged only by hidden test cases, not style.\n- Loss is computed on answer tokens only; the SFT objective also masks the prompt.\n")
(L / "REPORT.md").write_text("\n".join(md)); print("wrote", L / "REPORT.md")

# ---- metrics.json for this run, then the cross-run progress index
M = dict(run=CFG["run"], note=CFG["note"], findings=CFG.get("findings", ""), settings={k: v for k, v in CFG.items() if k not in ("run", "note", "findings")},
         overall=acc(sel(model="lora"))[0], base=acc(sel(model="base"))[0], id=acc(sel(model="lora", split="id"))[0], ood=acc(sel(model="lora", split="ood"))[0],
         lenient=float(np.mean([r["lenient"] for r in sel(model="lora")])),
         retain_base=acc(sel(model="base", split="retain"))[0] if "retain" in SPL else None, retain_lora=acc(sel(model="lora", split="retain"))[0] if "retain" in SPL else None, format=mean(sel(model="lora"), "format_ok"), minutes=log["seconds"] / 60,
         cat={f"{sp}/{c}": acc(sel(model="lora", split=sp, category=c))[0] for sp in SPL for c in cats if sel(split=sp, category=c, model="lora")})
json.dump(M, open(L / "metrics.json", "w"), indent=1)
R = L.parent; runs = sorted((json.load(open(f)) for f in R.glob("*/metrics.json")), key=lambda m: m["run"])
keys = sorted({k for m in runs for k in m["cat"]})
I = ["# LoRA SFT progress\n", "One row per run (LoRA-tuned model; `base` = untuned model on the same test set). Each run's full report is linked.\n",
     "| run | overall | base | ID | OOD | retention base→LoRA | format-agnostic | format ok | train min | " + " | ".join(keys) + " |", "|---" * (9 + len(keys)) + "|"]
for m in runs:
    I.append(f"| [{m['run']}]({m['run']}/REPORT.md) | {m['overall']:.1%} | {m['base']:.1%} | {m['id']:.1%} | {m['ood']:.1%} | {(f"{m['retain_base']:.0%}→{m['retain_lora']:.0%}" if m.get('retain_lora') is not None else '–')} | {m['lenient']:.1%} | {m['format']:.0%} | {m['minutes']:.0f} | "
             + " | ".join(f"{m['cat'].get(k, float('nan')):.0%}" for k in keys) + " |")
I.append("\n## What changed in each run\n")
for m in runs: I.append(f"- **{m['run']}** — {m['note']}  \n  settings: " + ", ".join(f"`{k}={v}`" for k, v in m["settings"].items()))
fig, ax = plt.subplots(figsize=(1.6 * len(runs) + 3, 3.2))
for k, c in (("overall", "#1f77b4"), ("id", "#2ca02c"), ("ood", "#d62728"), ("base", "#8a8a8a")):
    ax.plot([m["run"] for m in runs], [m[k] for m in runs], marker="o", color=c, label=k)
ax.set(ylabel="accuracy", ylim=(0, 1), title="Accuracy across runs"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(R / "progress.png", dpi=110); plt.close(fig)
I.insert(2, "![progress](progress.png)\n")
(R / "INDEX.md").write_text("\n".join(I) + "\n"); print("wrote", R / "INDEX.md")
