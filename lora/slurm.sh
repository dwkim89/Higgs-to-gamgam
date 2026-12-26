#!/bin/bash
# One LoRA run per array task on a Perlmutter A100 GPU node, trained with NeMo AutoModel inside the NGC
# container (podman-hpc). One-time prep first:  bash lora/setup_env.sh  (pulls the image, pre-downloads the model).
# Then, 3 seeds of Qwen2.5-14B:
#   NAME=v10_14b NOTE="Qwen2.5-14B NeMo AutoModel LoRA" sbatch --array=0-2 lora/slurm.sh
# Each task writes lora/runs/${NAME}_s${SLURM_ARRAY_TASK_ID}/; checkpoints -> $SCRATCH/hyy_runs.
#SBATCH --job-name=hyy-lora
#SBATCH -A atlas_g                  # NERSC GPU allocation
#SBATCH -C gpu                      # all A100 nodes; for the 80GB subset use "-C gpu&hbm80" (uncomment below)
#SBATCH --gpus-per-node=1
#SBATCH -c 32
#SBATCH --time=04:00:00
#SBATCH -q regular
#SBATCH --output=slurm-%x-%A_%a.out
##SBATCH -C gpu&hbm80               # uncomment to force 80GB A100 nodes
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
: "${NAME:?set NAME}" "${NOTE:?set NOTE}" "${SCRATCH:?SCRATCH must be set}"
S=${SLURM_ARRAY_TASK_ID:-0}
IMAGE=${IMAGE:-nvcr.io/nvidia/nemo-automodel:26.10.00}

# v9-equivalent data settings are the defaults; model/epochs overridable on the sbatch line
podman-hpc run --rm --gpu \
  -v /global/cfs:/global/cfs -v "$SCRATCH:$SCRATCH" -w "$PWD" \
  -e SCRATCH="$SCRATCH" -e HOME="$SCRATCH" -e HF_HOME="$SCRATCH/hf_cache" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TRITON_CACHE_DIR="$SCRATCH/.triton" -e XDG_CACHE_HOME="$SCRATCH/.cache" \
  -e NAME="${NAME}_s$S" -e NOTE="$NOTE (seed $S)" -e SEED="$S" \
  -e MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct}" -e EPOCHS="${EPOCHS:-2}" -e LR="${LR:-2e-4}" -e R="${R:-16}" \
  -e BATCH="${BATCH:-8}" -e GRAD_ACCUM="${GRAD_ACCUM:-1}" \
  -e SYSTEM_PROMPT="${SYSTEM_PROMPT:-1}" -e EXTRA_FAMILIES="${EXTRA_FAMILIES:-1}" -e RETAIN_SET="${RETAIN_SET:-1}" \
  -e RAG="${RAG:-1}" -e MORE_PHRASES="${MORE_PHRASES:-1}" -e V8_FORMAT="${V8_FORMAT:-1}" -e V9_FORMAT="${V9_FORMAT:-1}" \
  -e GENERAL_MIX="${GENERAL_MIX:-0}" -e NUMERIC_AS_CODE=1 -e CODE_SIGNATURE=1 -e AUGMENT=1 \
  "$IMAGE" bash lora/run_nemo.sh
