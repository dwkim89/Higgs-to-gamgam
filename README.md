# H→γγ with ATLAS Open Data (13 TeV) + LoRA SFT / RAG

Two parts:
1. **Analysis** (`scripts/`): diphoton selection, m_γγ spectrum, 3rd-order polynomial + Gaussian (m_H fixed to 125 GeV) fit → `plots/myy.png`.
2. **LoRA SFT + RAG** (`lora/`): fine-tune a small Qwen model on leak-controlled H→γγ tasks (statistics, physics, code, analysis facts), with facts served by retrieval from `lora/kb.md`. Every run writes a report to `lora/runs/<name>/REPORT.md`; `lora/runs/INDEX.md` tracks progress.

The LoRA part does **not** need the ROOT files; its data are generated from code.

---

## 1. Setup (any Linux/macOS machine or cluster login node)
```bash
git clone https://github.com/dwkim89/Higgs-to-gamgam.git
cd Higgs-to-gamgam
python3.12 -m venv .venv                     # the scripts expect .venv in the repo root
# GPU cluster only: install the CUDA build of torch first, matching the cluster's CUDA (see `nvidia-smi`), e.g.
#   .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -r requirements.txt
```
Keep large caches off your home quota (adjust the path to your scratch space):
```bash
export HF_HOME=$SCRATCH/hf_cache             # Hugging Face model downloads (LoRA)
```

## 2. Download the ROOT files (analysis only)
Release `2025e-13tev-beta`, skim `GamGam`, tree `analysis`, Run 2 only. About **10 GB** in total:

| kind | files | size |
|---|---|---|
| data | 16 periods: data15 D–J (3.2 fb⁻¹), data16 A–L (33.0 fb⁻¹) | 9.2 GB |
| signal | ggH 343981, VBF 346214 | 44 MB |
| background | Sherpa diphoton 364352 (m_γγ 90–175 GeV) | 0.6 GB |

Files go to `data/{data,signal,background}/` in the repo (git-ignored). If home space is small, point `data/` at scratch first:
```bash
mkdir -p $SCRATCH/hyy_data && ln -s $SCRATCH/hyy_data data
```
Download (needs outbound internet to opendata.cern.ch, so run it on the login node or a node that has internet access):
```bash
.venv/bin/python scripts/download.py               # everything
.venv/bin/python scripts/download.py signal background   # or only some kinds: data | signal | background
```
- Re-runnable: finished files are skipped. A file is written as `.part` and renamed only when complete, so an interrupted file is downloaded again from the start; each file retries 5 times.
- Long download: run it inside `tmux`/`screen` (or `nohup ... &`) so a dropped SSH session does not kill it.
- Check a file per kind and list its branches: `.venv/bin/python scripts/check_data.py`

## 3. Run the analysis
```bash
.venv/bin/python scripts/analysis.py               # -> plots/myy.png
.venv/bin/python scripts/analysis.py --trigger     # also require trigP -> plots/myy_trig.png (passes only ~1.2%; not the diphoton trigger)
```
Selection: exactly 2 photons, E_T > 35 / 25 GeV, E_T/m_γγ > 0.35 / 0.25, tight ID, `isLooseIso`, crack veto 1.37 < |η| < 1.52, 105 < m_γγ < 160 GeV.
MC weight = mcWeight · SF_PHOTON · SF_PILEUP · xsec · kfac · filteff · L / sum_of_weights; the diphoton MC is scaled to the data sidebands (outside 120–130 GeV).
Reference result (36.2 fb⁻¹): 309,817 data events, fitted signal ≈ 1092 (σ 1.2 GeV, χ²/ndf 1.03) vs 1421 expected from ggH+VBF MC.

---

## 4. LoRA SFT experiments
One command = one run (data generation → training → evaluation → report):
```bash
NAME=my_run NOTE="what changed" MODEL=Qwen/Qwen2.5-1.5B-Instruct \
  SYSTEM_PROMPT=1 EXTRA_FAMILIES=1 RETAIN_SET=1 RAG=1 MORE_PHRASES=1 V8_FORMAT=1 V9_FORMAT=1 SEED=0 \
  bash lora/run.sh
```
Options (env vars; see the header of `lora/run.sh`): `EPOCHS` (2), `LR` (2e-4), `R` (LoRA rank 16), `SEED`, `BATCH` (8), `GRAD_ACCUM` (1), `GRAD_CKPT` (0), and the data flags above.
Output: `lora/runs/$NAME/` with `config.json`, `data/`, `results.jsonl`, `REPORT.md`, `plots/`; adapter weights, trainer dirs and logs stay local (git-ignored).

### On a Slurm GPU cluster (A100)
Edit the `#SBATCH` lines in `lora/slurm.sh` (partition/account) once. Defaults there are the v9 settings; the seed is the array index.
```bash
# baseline: v9 on the GPU, 3 seeds -> lora/runs/v9_a100_s{0,1,2}
NAME=v9_a100 NOTE="v9 on A100 (baseline)" sbatch --array=0-2 lora/slurm.sh
# larger model
NAME=v11_3B NOTE="v9 settings, Qwen2.5-3B" MODEL=Qwen/Qwen2.5-3B-Instruct sbatch --array=0-2 lora/slurm.sh
# interactive GPU session instead of sbatch
NAME=v9_a100 NOTE="v9 on A100 (baseline)" SLURM_ARRAY_TASK_ID=0 bash lora/slurm.sh
```
The GPU node needs internet (or a pre-filled `HF_HOME`) to fetch the model the first time. Tasks finishing at the same time may race on `INDEX.md`; regenerate with `RUN=lora/runs/<name> .venv/bin/python lora/report.py`.

### Pieces
- `lora/gen_data.py`: synthetic tasks with family-level OOD split, held-out test phrasing/specs, leakage audit (`data/leak.json`).
- `lora/kb.md` + `lora/rag.py`: knowledge base (one chunk per `## ` section) and deterministic TF-IDF retriever (top-2 chunks prepended to each prompt when `RAG=1`). Edit `kb.md` to change a fact; `python lora/rag.py` self-checks.
- `lora/train.py`, `lora/evaluate.py` (greedy, code answers executed in an isolated subprocess), `lora/report.py`.
- `lora/rewrap.py SRC DST "note"`: evaluation-only run of an existing adapter with the current `kb.md`.
- Retention set (general tasks, never trained) measures catastrophic forgetting.

Current best (Apple M-series, MPS): `v9_1.5B_fix` 81.4% overall (ID 93.5%, OOD 30.4%, retention 87.5%). See `lora/runs/INDEX.md`.
