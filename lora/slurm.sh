#!/bin/bash
# One LoRA run per array task on a GPU node. Edit the #SBATCH lines for your cluster (partition/account/QOS).
# Example, 3 seeds of the v9 settings on 3B:
#   NAME=v11_3B NOTE="v9 settings, Qwen2.5-3B, A100" MODEL=Qwen/Qwen2.5-3B-Instruct sbatch --array=0-2 lora/slurm.sh
# Each task writes lora/runs/${NAME}_s${SLURM_ARRAY_TASK_ID}/ (seed = array index).
#SBATCH --job-name=hyy-lora
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%A_%a.out
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
: "${NAME:?set NAME}" "${NOTE:?set NOTE}"
S=${SLURM_ARRAY_TASK_ID:-0}
# v9 settings are the defaults here; override any of them on the sbatch command line
export SYSTEM_PROMPT=${SYSTEM_PROMPT:-1} EXTRA_FAMILIES=${EXTRA_FAMILIES:-1} RETAIN_SET=${RETAIN_SET:-1} RAG=${RAG:-1} \
       MORE_PHRASES=${MORE_PHRASES:-1} V8_FORMAT=${V8_FORMAT:-1} V9_FORMAT=${V9_FORMAT:-1} EPOCHS=${EPOCHS:-2} \
       MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct} SEED=$S
NAME=${NAME}_s$S NOTE="$NOTE (seed $S)" bash lora/run.sh
