# H→γγ with ATLAS Open Data (13 TeV) + LoRA SFT

Setup (done): `uv venv --python 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt`, then `source .venv/bin/activate`.

## Data (run these yourself: the Claude sandbox cannot reach opendata.cern.ch)
    python scripts/download.py            # or: data | signal | background
    python scripts/check_data.py          # prints branch names (check MC weight branches)

Release `2025e-13tev-beta`, skim `GamGam`, tree `analysis`.
- data: 16 periods (data15/16)
- signal: ggH 343981, VBF 346214, WmH 345317, WpH 345318, ZH 345319, ttH 346525
- background: Sherpa diphoton 364350–364354 (m_yy slices)
Cross-sections / sumOfWeights come from `atlasopenmagic` metadata.

## LoRA SFT
    python lora/gen_data.py            # leak-controlled data + audit  -> lora/data/
    python lora/train.py [model] [epochs]
    python lora/evaluate.py            # base vs tuned, graded (code is executed)
    python lora/report.py              # -> lora/REPORT.md (+ lora/report_plots/)
Qwen2.5-0.5B-Instruct, r=16, 4 epochs, 1074 train examples, ~13 min on MPS (24 GB Mac). See lora/REPORT.md.

### RAG for analysis facts (v5+)
Facts (lumi, cross-sections, sum of weights, selection, fit result) live in `lora/kb.md`, one chunk per `## ` section.
`lora/rag.py` retrieves the top-2 chunks with stdlib TF-IDF (deterministic) and prepends them to every prompt when `RAG=1`.
Edit `kb.md` to change a fact; no retraining is needed for the model to see it. `python lora/rag.py` self-checks the retriever.
Every 3rd fact is never trained on (`facts_new`, OOD split), so its score measures reading the context, not memory.

## Running on a GPU cluster (A100)
LoRA runs need no ROOT files: training/test data are regenerated deterministically by `lora/gen_data.py` from code + `lora/kb.md`.
```bash
git clone https://github.com/dwkim89/Higgs-to-gamgam.git && cd Higgs-to-gamgam
python3.12 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu124   # match the cluster's CUDA
.venv/bin/pip install -r requirements.txt
export HF_HOME=/path/to/scratch/hf   # model downloads off the home quota
# batch job (edit #SBATCH partition/account first); seeds = array indices
NAME=v11_3B NOTE="v9 settings, Qwen2.5-3B, A100" MODEL=Qwen/Qwen2.5-3B-Instruct sbatch --array=0-2 lora/slurm.sh
# or interactively on a GPU node
NAME=v9_a100 NOTE="v9 on A100 (baseline)" SEED=0 bash lora/slurm.sh
```
`run.sh` uses `.venv/bin/python` relative to the repo root. Adapter weights, trainer dirs and logs are git-ignored; reports, configs, data and results are committed.
Current best (Mac, MPS): v9_1.5B_fix 81.4% overall (ID 93.5%, OOD 30.4%, retention 87.5%); see `lora/runs/INDEX.md`.
