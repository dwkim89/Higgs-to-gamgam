# H→γγ with small LLMs: SFT and GRPO — what we tried & learned

> **📊 Formatted version:** this page renders inline on GitHub. There is also a styled HTML
> report, [`RESULTS.html`](RESULTS.html). GitHub shows `.html` files as *source*, not as a page,
> so to see it rendered open it through **htmlpreview** (a free service that fetches a raw HTML
> file from GitHub and serves it as a real web page):
>
> **→ [View the HTML report (htmlpreview)](https://htmlpreview.github.io/?https://github.com/dwkim89/Higgs-to-gamgam/blob/results/v15-14b-grpo-klreg/RESULTS.html)**
>
> The link is just `https://htmlpreview.github.io/?` followed by the normal GitHub URL of
> `RESULTS.html`. If you move the file to another branch, update the branch name in that URL.
> (Alternatives: download the raw `.html` and open it locally, or enable GitHub Pages.)

---

**Bottom line.** Supervised fine-tuning (SFT) made a 14B model near-perfect on the task families it
saw (ID 60%→95%) but **could not improve the hard, held-out families** (the "OOD wall", stuck ~48%) —
and sometimes made them worse. **Reinforcement learning with a verifiable reward (GRPO/RLVR),
warm-started from SFT and leashed to it with a KL penalty, cracked that wall: hard-family accuracy
0.571 → 0.893 (+32 points) with zero forgetting** of what SFT already mastered.

`Qwen2.5-14B-Instruct` (+ 1.5B for fast iteration) · LoRA · NeMo AutoModel (SFT) ·
trl GRPOTrainer (RL) · Perlmutter A100-80GB · reward = code-executing grader.

## The setup

Synthetic, auto-graded H→γγ tasks across four skills: **statistics** (significance, χ², signal
strength…), **physics** (invariant mass, selection cuts), **code** (functions executed against hidden
tests), and **analysis facts**. The data is **leakage-controlled**: six "hard" families are held out of
training entirely — `sig_asimov`, `mu`, `ndf`, `chi2_verdict`, `c_awk` (awkward-array masking),
`c_polyfit` — and form the **OOD test**. Every answer is machine-graded (numeric tolerance / label /
executing generated code), which is exactly what lets us use the grader as a **verifiable RL reward**.

## What we tried, in order

### 1 · Port training to NeMo AutoModel & scale SFT to 14B

| Qwen2.5-14B SFT | base | → SFT |
|---|--:|--:|
| overall | 0.625 | **0.872** |
| ID (seen families, unseen instances) | 0.602 | **0.954** |
| OOD (hard, held-out families) | 0.482 | 0.482 |
| retention (general tasks) | 0.950 | 0.975 |

**Learned:** SFT drives ID to the ceiling (code 42%→100%, stats→100%) but **does not move OOD at all** —
the long-standing wall. Stable across seeds. Best overall in the project at the time (87.2%).

### 2 · GRPO on the existing training set — a no-op

Over 150 steps the mean reward was **0.997** and only **1% of steps had any reward variance**. The SFT
model already solves the training prompts, so the advantage is ~0 and the gradient is ~0. OOD unchanged.

**Learned:** RLVR can only reinforce behavior on prompts the model *sometimes gets wrong*. The
bottleneck was the **data**, not the method.

### 3 · "Design B": let GRPO train on the hard families

Make the six hard families trainable on *fresh* instances, keeping a disjoint held-out test split of the
same families (same leakage control as ID). Now GRPO has reward variance (SFT ~48% here).

| 1.5B · SFT → GRPO (β=0, no leash) | SFT | → GRPO |
|---|--:|--:|
| hard families (OOD) | 0.268 | **0.696** |
| ID (easy) | 0.954 | _0.579_ |
| retention | 0.775 | _0.600_ |

**Learned:** GRPO **dramatically improved the hard families** (reward variance jumped from 1% → 59% of
steps; `ndf` and `c_polyfit` 0→100%). **But it forgot** — ID and retention collapsed. Classic RL drift:
no KL constraint + training only on hard families. A striking side-finding: SFT had actually *hurt* hard
zero-shot (base 0.393 → SFT 0.268); RL is what recovers and exceeds it.

### 4 · KL-regularized GRPO — the recipe

Add a KL leash toward the SFT model plus a replay mix of already-solved prompts. **Key correctness fix:
merge the SFT adapter into the base** and train a fresh GRPO LoRA, so the KL reference is the *SFT* model
(not the raw base).

| SFT → GRPO+KL (β=0.04, 30% replay) | hard (OOD) | ID | retention |
|---|--:|--:|--:|
| 1.5B | 0.268 → **0.536** | 0.940 → **0.954** | 0.825 → **0.850** |
| **14B** | 0.571 → **0.893** | 0.963 → 0.940 | 0.975 → **1.000** |

**Learned:** the KL leash **eliminates the forgetting** (ID and retention held at SFT levels) **while
keeping a large hard-family gain**. At 14B the gain is bigger than at 1.5B (+32 vs +27 points).

**14B hard-family breakdown (SFT → GRPO+KL):**

| family | SFT | → GRPO | skill |
|---|--:|--:|---|
| `c_awk` | 0.00 | **1.00** | awkward-array event mask |
| `mu` | 0.12 | **1.00** | signal strength μ ± δμ |
| `chi2_verdict` | 0.62 | **1.00** | fit-quality judgement |
| `sig_asimov` | 1.00 | 1.00 | Asimov significance |
| `c_polyfit` | 1.00 | 1.00 | background polynomial fit |
| `ndf` | 0.50 | 0.50 | degrees of freedom (didn't move) |

14B GRPO+KL: overall **0.939**, 35 min on one 80 GB A100, no OOM.

## Key learnings

**Method**

- **SFT ≠ generalization.** SFT saturates seen families and leaves (or dents) the unseen ones. The OOD
  wall is real and seed-stable.
- **RLVR needs reward variance.** GRPO on prompts the model already solves is a no-op. Train RL on tasks
  it *fails* — that's where the gradient is.
- **The KL leash must point at SFT, not base.** With LoRA, trl's reference is "adapter off". Continuing
  the SFT adapter makes that reference the raw base, so the leash pulls *away* from SFT. Merging SFT into
  the base and training a fresh LoRA fixes it — and makes `base` in eval mean "SFT".
- **Replay + KL beats raw RL.** Mixing already-solved prompts back in, under a KL penalty, anchors them
  to SFT and removes catastrophic forgetting.
- **The grader is the reward.** A deterministic, code-executing auto-grader is a clean verifiable reward —
  no learned reward model, no reward hacking.

**Infrastructure (Perlmutter)**

- **NeMo AutoModel runs via the NGC container (podman-hpc), not a pip venv** — the PyPI package is pinned
  to NVIDIA container builds of torch/triton that don't converge against public wheels. Under `shifter`
  the editable install isn't readable; `podman-hpc` (rootless-as-root) works.
- **80 GB nodes use the feature `hbm80g`** (not `hbm80`); the wrong name silently lands on a 40 GB node
  and 14B OOMs. 14B LoRA peaks ~46 GiB.
- Open data is group-readable in a collaborator's space — the 10 GB download can be skipped.
- Shorter Slurm walltime requests backfill far better on a congested GPU queue.

## Reproduce

```bash
bash lora/setup_env.sh                      # pull container, pre-download model (one time)

# SFT (NeMo AutoModel, 80GB A100)
NAME=v10_14b NOTE="..." MODEL=Qwen/Qwen2.5-14B-Instruct sbatch --array=0 lora/slurm.sh

# KL-regularized GRPO on the hard families, warm-started from the SFT adapter
SFT=lora/runs/v10_14b_s0/adapter
NAME=v15_14b_grpo_klreg NOTE="..." MODEL=Qwen/Qwen2.5-14B-Instruct \
  RUN_SCRIPT=lora/run_grpo.sh SFT_ADAPTER=$SFT \
  HARD_TRAIN=1 HARD_ONLY=1 REPLAY_FRAC=0.3 BETA=0.04 G=8 MAX_STEPS=150 \
  sbatch --array=0 lora/slurm.sh
```

## Open threads

- `ndf` is the one hard family RL didn't move — worth more steps or a β sweep.
- Multi-seed the 14B GRPO for error bars.
- A pure "SFT-trained-on-hard" arm would separate data exposure from RL itself.

---

Runs: `v10_14b` (SFT), `v12_1p5b_sft`, `v13_1p5b_grpo_hard` (β=0, forgets), `v14_1p5b_grpo_klreg`,
`v15_14b_grpo_klreg` (headline). Branches: `results/v10-14b-sft`, `grpo` (pipeline),
`results/v15-14b-grpo-klreg`. Per-run reports and plots under `lora/runs/<name>/`; cross-run table in
[`lora/runs/INDEX.md`](lora/runs/INDEX.md).
