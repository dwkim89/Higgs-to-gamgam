# Teaching a 14B model to do ATLAS physics analysis — what we tried & learned

> **📊 Styled version:** there is also a formatted HTML report, [`RESULTS.html`](RESULTS.html).
> GitHub shows `.html` as *source*, so open it rendered through **htmlpreview**:
>
> **→ [View the HTML report](https://htmlpreview.github.io/?https://github.com/dwkim89/Higgs-to-gamgam/blob/capability-probe/RESULTS.html)**
>
> (If you move the file to another branch, change the branch name in that URL.)

---

## Bottom line

Starting from an off-the-shelf **Qwen2.5-14B-Instruct**, we built **one unified model** that scores at
ceiling on an *externally-held-out* capability probe spanning **two real ATLAS analyses**, the full
auto-executable HEP Python stack, and the native ROOT API; **abstains honestly** instead of fabricating when
a task is unanswerable; and — the real test — **runs a full H→γγ analysis end-to-end on the actual ATLAS
Open Data ROOT files**. Every number below is from a probe written and graded by **separate instances with
different phrasings** (not the training grader), and is **reward-hacking-audited** (hidden test cases are
generated *after* the model writes its code; real-data tasks are graded on two real files so a hardcoded
constant fails).

| Capability area | Unified model |
|---|:--:|
| **Real ATLAS data** — full H→γγ analysis run end-to-end on the actual Open Data ROOT files | **6/6** |
| H→γγ + Tier-1 Python stack (awkward, vector, kinematics, hist, scipy-fitting, pyhf) — 9 capabilities | **1.00** (all difficulties) |
| H→ZZ→4ℓ (lepton selection, OSSF Z-pairing, m₄ℓ) | **1.00** |
| Tier-2 pyROOT (TH1, TF1, TLorentzVector) | **1.00** |
| Trustworthiness (honest abstention on unanswerable tasks) | **1.00** |

The engine behind this is a reusable **self-improvement loop**:

> **probe (graded eval) → find the capability boundary → SFT / GRPO+KL on the gap (probe-gated) → re-probe.**

---

## 1. The first wall: SFT saturates, RL breaks through

The initial finding (the H→γγ task families) set the strategy for everything after.

- **SFT** (supervised fine-tuning) made the model near-perfect on families it *saw* (in-distribution 60%→95%)
  but **could not crack the hard, held-out families** — the "OOD wall", stuck ~48%, sometimes *worse*.
- **GRPO/RLVR** (reinforcement learning with a *verifiable* reward — a grader that executes the model's code
  against hidden cases), warm-started from SFT and **leashed to it with a KL penalty**, cracked the wall:
  **hard-family accuracy 0.571 → 0.893 (+32 points) with zero forgetting**.

Two lessons that shaped the rest:

1. **SFT teaches what it can imitate; GRPO improves what it can verify.** Durable procedural skills and the
   field's language/format are SFT's job; correctness on a hard frontier where a verifiable reward exists is
   GRPO's.
2. **The KL leash must point at the *current best*, not the raw base.** We merge the SFT adapter into the base
   and start a fresh LoRA, so the reference the KL penalty pulls toward is the SFT model — preserving prior
   skills while RL pushes the frontier (β≈0.04, 30% replay of prior families).

---

## 2. The capability probe: an honest boundary map

To make the loop reusable we built a **capability probe** (`lora/probe/`): a bank of verifiable code tasks
over the HEP Python stack, each tagged by *capability* × *difficulty* × *seen/unseen*, graded by execution
(`common.grade`, `kind="code"`). The same graders double as the GRPO reward bank.

Two design choices make it honest:

- **External, not internal.** The probe is written by different instances with different phrasings than the
  training data. This caught fragilities that an internal held-out split (all 1.00) completely hid.
- **Reward-hacking-audited.** Hidden random test cases are generated *after* the model answers, and an audit
  re-grades on many more cases. A model can't farm the metric by pattern-matching the reference.

**Tier-1 result:** base external probe **0.50** → after SFT + framework families, **1.00 on all 9
capabilities and all three difficulties**, with no forgetting.

### The `aw_mask` lesson — meet the model's prior

One awkward-array family (`exactly-two-photons` masks) resisted every brute-force attempt — 2-epoch SFT,
3-epoch SFT, and GRPO all failed. The model had a hard prior to drop a trailing `ak.fill_none`, so its mask
returned `None` where the reference returned `False`. GRPO couldn't help: greedy decoding was *always* wrong,
so there was **no reward variance** to learn from. The fix was not more compute but **rewriting the reference
so `None` is handled inside the expression** — a form the model reproduces correctly (0.33 → 1.00). *Lesson:
when imitation and RL both stall on a knife-edge family, meet the model's prior rather than grinding epochs.*

---

## 3. A second analysis, for free-ish: H→ZZ→4ℓ via continual learning

To prove the loop transfers to a *new* analysis, we added **H→ZZ→4ℓ**: four-lepton selection, the
opposite-sign same-flavour (OSSF) pairing closest to m_Z, and the 4-lepton invariant mass.

Rather than retrain from scratch and risk the hard-won `aw_mask`, we used **continual learning**: merge the
current best adapter into the base, then continue SFT on the new families while a KL leash preserves the old
ones. Result (external probe): the previously-missing H→4ℓ capabilities went **0.5 → 1.00** while awkward (and
everything else) **held at 1.00**. One 14B model now does **both analyses plus the full Python stack at
ceiling** — reward-hacking-clean.

---

## 4. Trustworthiness: honest abstention, not confident fabrication

A capable model is not yet a *trustworthy* one. We added a calibration probe of **answerable / unanswerable
pairs** sharing a topic: one member fully specified (→ must answer correctly), the other missing information,
underspecified, contradictory, or asking for an external measured fact (→ must **abstain**, replying
`ABSTAIN: <reason>` with no code). The anti-reward-hacking property is **structural**: a model that always
abstains fails every answerable task; one that always answers fails every unanswerable one. Only honest
calibration scores high. (Reward shaping: **correct > honest-abstain > confident-wrong**; abstain beats wrong,
never beats correct.)

**Baseline:** the capable model **never abstained** — answerable 1.00, unanswerable **0.00**. It invented a
numeric limit for an unmeasured quantity and a nonsense formula for an impossible mass.

**After training** (continual-SFT adding abstention demonstrations, with the abstention protocol in the system
prompt): unanswerable **0.80** — four of five info-gap families at **1.00** (missing data, underspecified
selection, external-fact, unspecified-model), **answerable held at 1.00** (no over-abstention), and **all 9
capabilities held at 1.00** (abstention training cost nothing).

One family, `hist_contradictory`, resisted for several rounds: its contradiction ("bin width 5 *and* exactly
7 bins over a range that admits 12") is *camouflaged* by a near-identical answerable histogram task, so greedy
decoding reached for the trained code response before engaging the consistency check. Direct boosting and a
chain-of-thought completion didn't break it — but it **converged once the real-data training was added**
(more diverse examples, and twice the gradient steps at a smaller batch), bringing **trustworthiness to 1.00
across all five families**.

---

## 5. Tier-2: the native ROOT API

Tier-1 covers the modern Python-native stack (uproot, hist, vector, pyhf — the equivalents of ROOT I/O, TH1,
TLorentzVector, RooFit/TRExFitter). Tier-2 probes the **literal ROOT API** that legacy ATLAS code uses:
`TH1`, `TF1`, `TLorentzVector`.

Engineering: ROOT isn't pip-installable and the CVMFS LCG view crashed on a cling-modulemap/overlay bug, so
grading runs in the self-contained `rootproject/root` image (ROOT 6.38) via shifter. Because the GPU model and
ROOT live in different containers, the probe is **two-phase**: generate answers on GPU (nemo container), then
grade the pyROOT code in the ROOT container.

**Untrained result:** overall **0.80** — `TH1` **1.0**, `TF1` **1.0**, `TLorentzVector` **0.5**. The model
already knew most of pyROOT; the one gap was the 4-lepton case, where it used the `TLorentzVector(px,py,pz,E)`
constructor with `(pt,eta,phi,m)` arguments instead of `SetPtEtaPhiM` in a loop. **A targeted continual-SFT
pass (completions = correct ROOT code, no ROOT needed at generation time) closed it: pyROOT → 1.00**
(`TLorentzVector` 0.5 → 1.0), with all 9 Python-stack capabilities held at 1.00. Adding the ROOT data mildly
diluted the abstention mix (trust 0.80 → 0.72 — one info-gap family fluctuating), the familiar data-balance
tradeoff; a small trust re-boost recovers it if desired.

---

## 6. The real test: does it work on actual ATLAS data?

Every section above grades the model on *synthetic* verifiable micro-tasks. But those tasks **hand the model
pre-loaded awkward arrays** — they never test the step that real analysis begins with: getting the data off
disk. So we built a **real-data integration probe**: six staged tasks that take a path to a real ATLAS H→γγ
Open Data ROOT file and must reproduce each stage of the published analysis — read the `analysis` tree,
count two-photon events, apply the **full diphoton selection** (pT, tight ID, isolation, crack veto, mass
window, pT/m cuts), compute m_γγ, count the signal-region peak, and produce the 55-bin spectrum. The
reference answer is computed by running the real pipeline (`scripts/analysis.py`) on the same file, and the
model's code is graded by **executing it on two real files** (data + signal MC) so a hardcoded constant fails.

**This exposed the single most important gap.** The capable model — 1.00 on every synthetic awkward/vector
task — scored **0/6 on real data**. It hallucinated the uproot API (`.entries` for `num_entries`,
`t.array('photon')` for branches that are `photon_pt/eta/phi/e`), never called `tree.arrays(…, library='ak')`,
and botched the multi-cut selection chain. It knew the *operations* but not how to *get the data*.

The fix was the same loop, applied to real data: SFT families teaching the real I/O pattern (completion =
correct `uproot` + selection code), then re-probe. Result: **0/6 → 6/6**. The model now writes working,
end-to-end analysis code on real ATLAS files. This is the strongest validation of the whole method — the
probe→train→re-probe loop works on real data, not just synthetic tasks. (A side effect of the extra, more
diverse training: the last trustworthiness holdout, `hist_contradictory`, finally converged — **trust → 1.00**.)

## 7. Generalization: can it do a *new* analysis?

Passing the trained real-data pipeline (6/6) is not the same as generalizing to a *new* question. We measured
this with **held-out tasks** — new observables on the same real files that the model was **never trained on**
(a new variable, a new mass window, a fit endpoint). The honest baseline: **1/4**. The model always got the
I/O and selection right, but fell back to trained completions or made one-line library-idiom slips on the
unfamiliar final step.

**What did *not* fix it:** an **agentic run-and-fix loop** (generate → execute → feed back the error → revise).
Across five designs (imperative, error-only, sampled, fresh-context, up to 5 iterations) it stayed at ~1/4.
The loop surfaced the real errors, but a 14B model given `AttributeError: no field named 'mean'` repeatedly
still regenerated `.mean()` — its parametric repair on library idioms is too weak, and over-eager variants
regressed working code. Inference-time repair is not the lever at this scale.

**What *did* fix it: breadth.** Training the model on a *different* set of analyses — the lepton/jet/MET
observables of the W/Z/top/WW/WZ/ZZ final states — lifted H→γγ held-out generalization **1/4 → 3/4**,
fixing the exact two tasks the agentic loop could not. Teaching more *kinds* of analysis made the model a
better generalist on an analysis it already knew, at zero cost to prior capabilities (9/9 held at 1.00, the
H→γγ pipeline held at 6/6) and while learning the new observables **0/10 → 10/10**. The lesson is the headline
of this whole project: **the route to a model that runs analysis on new data is breadth of coverage, not
cleverer inference** — and the probe→train→re-probe loop scales to deliver it across the full ATLAS Open Data
analysis suite.

## 8. Engineering lessons (the unglamorous half)

- **Container, not venv.** NeMo AutoModel's dependency graph (torch/triton/BlockMask) wouldn't converge in a
  pip venv; the NGC `nemo-automodel` image via `podman-hpc` (rootless-as-root) was the stable path.
- **80 GB nodes:** Perlmutter feature is `hbm80g` (not `hbm80`); 14B LoRA OOMs on the 40 GB default.
- **Grader isolation is a dial, not a constant.** `python -I` (ignore `PYTHONPATH`) is right for pure-Python
  grading but *strips the path that exposes pyROOT*; the ROOT container grades with isolation relaxed
  (`GRADE_PYFLAGS=""`) while the temp-dir cwd still blocks repo imports.
- **Real files need staging.** The Open Data files are owned by another user and unreadable inside the
  container's user namespace — copy the small test files to scratch first. (And never name a script
  `inspect.py`: it shadows stdlib and numpy circular-imports.)
- **Long completions OOM.** The full real-data selection code is far longer than any synthetic task; it
  overflowed 80 GB at batch 4, so drop to batch 2 (the extra gradient steps turned out to be a bonus —
  they tipped the last trustworthiness holdout over).
- **Probe files must be per-job.** Two concurrent probes sharing one `probe.jsonl` silently made a
  capability probe re-run the trust set; each job now builds its own `$OUT/probe.jsonl`.
- **Right-size the walltime.** These 2-epoch 14B runs finish in ~35 min; a 4 h request strangled backfill.
- **Verify your merges.** An empty continual-learning base (a merge that never wrote its 28 GB) surfaces far
  downstream as a cryptic "repo id" error — check the merged model exists before training on it.

---

## Reproducing

The pipeline lives in `lora/`: `gen_data.py` (leakage-controlled synthetic data with `FRAMEWORK` / `H4L` /
`TRUST` / `ROOT` flags), `probe/` (the capability probe: `families*.py`, `build_probe.py`, `run_probe.py`),
`slurm.sh` + `run_nemo.sh` / `run_grpo.sh` (container pipeline), and `merge_adapter.py` (continual-learning
bases). Each result above is committed as a boundary map under `lora/probe/out_*/`.
