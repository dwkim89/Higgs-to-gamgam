#!/bin/bash
# One LoRA run per array task on a Perlmutter A100 GPU node, trained with NeMo AutoModel inside the NGC
# container (podman-hpc). One-time prep first:  bash lora/setup_env.sh  (pulls the image, pre-downloads the model).
# Then, 3 seeds of Qwen2.5-14B:
#   NAME=v10_14b NOTE="Qwen2.5-14B NeMo AutoModel LoRA" sbatch --array=0-2 lora/slurm.sh
# Each task writes lora/runs/${NAME}_s${SLURM_ARRAY_TASK_ID}/; checkpoints -> $SCRATCH/hyy_runs.
#SBATCH --job-name=hyy-lora
#SBATCH -A atlas_g                  # NERSC GPU allocation
#SBATCH -C gpu&hbm80g               # 80GB A100 (256 nodes). 14B LoRA OOMs on the 40GB default; use "-C gpu" only for <=7B.
#SBATCH --gpus-per-node=1
#SBATCH -c 32
#SBATCH --time=04:00:00
#SBATCH -q regular
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
: "${NAME:?set NAME}" "${NOTE:?set NOTE}" "${SCRATCH:?SCRATCH must be set}"
S=${SLURM_ARRAY_TASK_ID:-0}
IMAGE=${IMAGE:-nvcr.io/nvidia/nemo-automodel:26.10.00}
RUN_SCRIPT=${RUN_SCRIPT:-lora/run_nemo.sh}   # set RUN_SCRIPT=lora/run_grpo.sh for a GRPO run

# v9-equivalent data settings are the defaults; model/epochs overridable on the sbatch line
podman-hpc run --rm --gpu \
  -v /global/cfs:/global/cfs -v "$SCRATCH:$SCRATCH" -w "$PWD" \
  -e SCRATCH="$SCRATCH" -e HOME="$SCRATCH" -e HF_HOME="$SCRATCH/hf_cache" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e TRITON_CACHE_DIR="$SCRATCH/.triton" -e XDG_CACHE_HOME="$SCRATCH/.cache" \
  -e NAME="${NAME}_s$S" -e NOTE="$NOTE (seed $S)" -e SEED="$S" \
  -e MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct}" -e EPOCHS="${EPOCHS:-2}" -e LR="${LR:-2e-4}" -e R="${R:-16}" \
  -e BATCH="${BATCH:-8}" -e GRAD_ACCUM="${GRAD_ACCUM:-1}" \
  -e SYSTEM_PROMPT="${SYSTEM_PROMPT:-1}" -e EXTRA_FAMILIES="${EXTRA_FAMILIES:-1}" -e RETAIN_SET="${RETAIN_SET:-1}" \
  -e RAG="${RAG:-1}" -e MORE_PHRASES="${MORE_PHRASES:-1}" -e V8_FORMAT="${V8_FORMAT:-1}" -e V9_FORMAT="${V9_FORMAT:-1}" \
  -e GENERAL_MIX="${GENERAL_MIX:-0}" -e NUMERIC_AS_CODE=1 -e CODE_SIGNATURE=1 -e AUGMENT=1 \
  -e SFT_ADAPTER="${SFT_ADAPTER:-}" -e G="${G:-8}" -e PER_DEVICE="${PER_DEVICE:-8}" -e MAX_STEPS="${MAX_STEPS:-300}" \
  -e TEMP="${TEMP:-0.9}" -e BETA="${BETA:-0.0}" -e MAX_PROMPTS="${MAX_PROMPTS:-0}" -e SKIP_EVAL="${SKIP_EVAL:-0}" \
  -e HARD_TRAIN="${HARD_TRAIN:-1}" -e HARD_ONLY="${HARD_ONLY:-1}" -e REPLAY_FRAC="${REPLAY_FRAC:-0.0}" -e FRAMEWORK="${FRAMEWORK:-0}" -e H4L="${H4L:-0}" -e TRUST="${TRUST:-0}" -e ROOT="${ROOT:-0}" -e REALDATA="${REALDATA:-0}" -e LEPTON="${LEPTON:-0}" -e ANALYSES="${ANALYSES:-0}" \
  -e FOM="${FOM:-0}" -e FOM_ONLY="${FOM_ONLY:-0}" -e FOM_CACHE="${FOM_CACHE:-$SCRATCH/hyy_reftest/files/fom_cache.npz}" -e GRADE_PYFLAGS="${GRADE_PYFLAGS:--I}" \
  "$IMAGE" bash "$RUN_SCRIPT"
