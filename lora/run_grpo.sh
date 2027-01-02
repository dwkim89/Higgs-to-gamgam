#!/bin/bash
# One GRPO (RLVR) experiment end to end, inside the NeMo AutoModel container (trl GRPOTrainer).
# Reward = the verifiable grader (lora/grpo/reward.py). Policy warm-started from $SFT_ADAPTER if set.
# Usage (via slurm.sh RUN_SCRIPT=lora/run_grpo.sh, or interactively in the container):
#   NAME=v11_14b_grpo NOTE="..." MODEL=Qwen/Qwen2.5-14B-Instruct SFT_ADAPTER=/abs/path/to/sft/adapter \
#   [G=8 PER_DEVICE=8 GRAD_ACCUM=2 LR=1e-6 MAX_STEPS=300 TEMP=0.9 BETA=0.0 MAX_PROMPTS=0] bash lora/run_grpo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NAME:?set NAME}" "${NOTE:?set NOTE}"
# podman-hpc --gpu exposes all 4 node GPUs; trl GRPOTrainer refuses multi-GPU DataParallel in one process.
# Pin a single GPU (SFT dodged this via torchrun --nproc-per-node=1). Also keeps evaluate.py on one device.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PYBIN=${PYBIN:-python}
CKPT_ROOT=${CKPT_ROOT:-$SCRATCH/hyy_runs}
export RUN=lora/runs/$NAME MODEL=${MODEL:-Qwen/Qwen2.5-14B-Instruct} EPOCHS=1 LR=${LR:-1e-6} R=${R:-16}
# data flags (same as the SFT path; GRPO reuses gen_data's prompts + per-row grader)
export NUMERIC_AS_CODE=${NUMERIC_AS_CODE:-1} CODE_SIGNATURE=${CODE_SIGNATURE:-1} AUGMENT=${AUGMENT:-1}
export SYSTEM_PROMPT=${SYSTEM_PROMPT:-1} EXTRA_FAMILIES=${EXTRA_FAMILIES:-1} RETAIN_SET=${RETAIN_SET:-1} RAG=${RAG:-1} MORE_PHRASES=${MORE_PHRASES:-1} SEED=${SEED:-0} GENERAL_MIX=${GENERAL_MIX:-0} V8_FORMAT=${V8_FORMAT:-1} V9_FORMAT=${V9_FORMAT:-1}
export HARD_TRAIN=${HARD_TRAIN:-1} FRAMEWORK=${FRAMEWORK:-0} H4L=${H4L:-0}   # design B + framework + H4L
[ -e "$RUN/results.jsonl" ] && { echo "$RUN already has results; pick a new NAME"; exit 1; }
mkdir -p "$RUN"

# deps into the container system site: trl (trainer, main proc) + awkward (grader's `python -I` subprocess)
$PYBIN -c "import trl" 2>/dev/null || pip install -q trl
$PYBIN -I -c "import awkward" 2>/dev/null || pip install -q awkward
[ "${FRAMEWORK:-0}" = "1" ] && { $PYBIN -I -c "import vector,pyhf,scipy,hist,iminuit,uproot" 2>/dev/null || pip install -q awkward uproot vector hist lmfit iminuit pyhf cabinetry; }

$PYBIN - <<PY
import json, os
json.dump(dict(run="$NAME", note=os.environ["NOTE"], model="$MODEL", backend="grpo-trl", epochs=1, lr=float("$LR"), lora_r=int("$R"),
               sft_adapter=os.environ.get("SFT_ADAPTER",""), g=int("${G:-8}"), beta=float("${BETA:-0.0}"), max_steps=int("${MAX_STEPS:-300}"),
               numeric_as_code="$NUMERIC_AS_CODE"=="1", code_signature="$CODE_SIGNATURE"=="1", augment="$AUGMENT"=="1",
               system_prompt="$SYSTEM_PROMPT"=="1", extra_families="$EXTRA_FAMILIES"=="1", retain_set="$RETAIN_SET"=="1", rag="$RAG"=="1", more_phrases="$MORE_PHRASES"=="1",
               seed=int("$SEED"), general_mix="$GENERAL_MIX"=="1", v8_format="$V8_FORMAT"=="1", v9_format="$V9_FORMAT"=="1"),
          open("$RUN/config.json","w"), indent=1)
PY

$PYBIN lora/gen_data.py        2>&1 | tee "$RUN/gen.log" | grep -E "n_train|Error" || true
$PYBIN lora/grpo/grpo_train.py > "$RUN/train.log" 2>&1
[ -e "$RUN/adapter/adapter_model.safetensors" ] || { echo "no GRPO adapter produced"; tail -25 "$RUN/train.log"; exit 1; }
echo "GRPO adapter saved -> $RUN/adapter"
if [ "${FOM_ONLY:-0}" = "1" ]; then   # standard evaluate.py can't grade kind=fom; measure achieved Z here (GPU available)
  echo "=== FOM eval: achieved Z vs standard 6.15 ==="
  $PYBIN "$SCRATCH/fom_eval.py" 2>&1 | tee "$RUN/fom_eval.log" | grep -E "Z=|BEST|reference" || true
fi
[ "${SKIP_EVAL:-0}" = "1" ] && { echo "SKIP_EVAL=1: stopping before eval"; grep -oE "reward [0-9.]+" "$RUN/train.log" | tail -1; exit 0; }

$PYBIN lora/evaluate.py        > "$RUN/eval.log" 2>&1
$PYBIN lora/report.py          2>&1 | tail -2
