#!/bin/bash
# One LoRA experiment end to end, trained with NeMo AutoModel (HF-native LoRA). Runs INSIDE the NeMo AutoModel
# container (podman-hpc); slurm.sh launches the container. `python` and `automodel` are the container's.
# Data generation, eval and report share that same interpreter (adapter is a standard peft adapter).
# Usage (inside container): NAME=v10_14b NOTE="what changed" [MODEL=Qwen/Qwen2.5-14B-Instruct]
#   [EPOCHS=2 LR=2e-4 R=16 BATCH=8 GRAD_ACCUM=1 SEED=0] [data flags like run.sh] bash lora/run_nemo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NAME:?set NAME}" "${NOTE:?set NOTE}"
PYBIN=${PYBIN:-python}; AUTOMODEL=${AUTOMODEL:-automodel}
CKPT_ROOT=${CKPT_ROOT:-$SCRATCH/hyy_runs}
export RUN=lora/runs/$NAME MODEL=${MODEL:-Qwen/Qwen2.5-14B-Instruct} EPOCHS=${EPOCHS:-2} LR=${LR:-2e-4} R=${R:-16}
export NUMERIC_AS_CODE=${NUMERIC_AS_CODE:-1} CODE_SIGNATURE=${CODE_SIGNATURE:-1} AUGMENT=${AUGMENT:-1}
export SYSTEM_PROMPT=${SYSTEM_PROMPT:-1} EXTRA_FAMILIES=${EXTRA_FAMILIES:-1} RETAIN_SET=${RETAIN_SET:-1} RAG=${RAG:-1} MORE_PHRASES=${MORE_PHRASES:-1} SEED=${SEED:-0} GENERAL_MIX=${GENERAL_MIX:-0} V8_FORMAT=${V8_FORMAT:-1} V9_FORMAT=${V9_FORMAT:-1} BATCH=${BATCH:-8} GRAD_ACCUM=${GRAD_ACCUM:-1}
export HARD_TRAIN=${HARD_TRAIN:-0} FRAMEWORK=${FRAMEWORK:-0}
CKPT=$CKPT_ROOT/$NAME/ckpt
[ -e "$RUN/results.jsonl" ] && { echo "$RUN already has results; pick a new NAME"; exit 1; }
mkdir -p "$RUN" "$CKPT"

# the container lacks `awkward` (needed by the code grader). The grader runs code in an isolated
# `python -I` subprocess, which ignores user-site / PYTHONPATH — so test with -I and install into the
# SYSTEM site. Writes land in the container's ephemeral overlay (gone after the job); cheap to redo.
$PYBIN -I -c "import awkward" 2>/dev/null || pip install -q awkward
[ "${FRAMEWORK:-0}" = "1" ] && { $PYBIN -I -c "import vector,pyhf,scipy,hist,iminuit,uproot" 2>/dev/null || pip install -q awkward uproot vector hist lmfit iminuit pyhf cabinetry; }

$PYBIN - <<PY
import json, os
json.dump(dict(run="$NAME", note=os.environ["NOTE"], model="$MODEL", backend="nemo-automodel", epochs=int("$EPOCHS"), lr=float("$LR"), lora_r=int("$R"),
               numeric_as_code="$NUMERIC_AS_CODE"=="1", code_signature="$CODE_SIGNATURE"=="1", augment="$AUGMENT"=="1",
               system_prompt="$SYSTEM_PROMPT"=="1", extra_families="$EXTRA_FAMILIES"=="1", retain_set="$RETAIN_SET"=="1", rag="$RAG"=="1", more_phrases="$MORE_PHRASES"=="1",
               seed=int("$SEED"), general_mix="$GENERAL_MIX"=="1", v8_format="$V8_FORMAT"=="1", v9_format="$V9_FORMAT"=="1", batch=int("$BATCH"), grad_accum=int("$GRAD_ACCUM")),
          open("$RUN/config.json","w"), indent=1)
PY

$PYBIN lora/gen_data.py       2>&1 | tee "$RUN/gen.log" | grep -E "n_train|Error" || true
$PYBIN lora/nemo/make_dataset.py

# render a reproducible per-run config from the template (avoids CLI list-parsing; saved as an artifact)
$PYBIN - <<PY
import yaml, pathlib
c = yaml.safe_load(open("lora/nemo/finetune.yaml"))
c["model"]["pretrained_model_name_or_path"] = "$MODEL"
c["peft"]["dim"] = int("$R"); c["peft"]["alpha"] = 2*int("$R")
c["step_scheduler"]["num_epochs"] = int("$EPOCHS")
c["step_scheduler"]["local_batch_size"] = int("$BATCH")
c["step_scheduler"]["global_batch_size"] = int("$BATCH")*int("$GRAD_ACCUM")
c["optimizer"]["lr"] = float("$LR")
c["dist_env"]["seed"] = int("$SEED")
c["dataset"]["path_or_dataset_id"] = [str(pathlib.Path("$RUN/data/nemo_train.jsonl").resolve())]
c["checkpoint"]["checkpoint_dir"] = "$CKPT"
yaml.safe_dump(c, open("$RUN/nemo_finetune.yaml","w"), sort_keys=False)
print("rendered $RUN/nemo_finetune.yaml")
PY

t0=$SECONDS
$AUTOMODEL --nproc-per-node=1 "$RUN/nemo_finetune.yaml" > "$RUN/train.log" 2>&1
TRAIN_SECS=$((SECONDS - t0))

# AutoModel PEFT writes a stock peft adapter (adapter_config.json + adapter_model.safetensors) under the ckpt tree
ADAP=$(dirname "$(find "$CKPT" -name adapter_model.safetensors | sort | tail -1)")
[ -n "$ADAP" ] && [ -d "$ADAP" ] || { echo "no adapter produced under $CKPT"; tail -20 "$RUN/train.log"; exit 1; }
ln -sfn "$ADAP" "$RUN/adapter"
echo "adapter -> $ADAP"
[ "${SKIP_EVAL:-0}" = "1" ] && { echo "SKIP_EVAL=1: trained + saved adapter, stopping before eval/report"; grep -oE "mem [0-9.]+ GiB" "$RUN/train.log" | sort -t' ' -k2 -n | tail -1; exit 0; }

# train_log.json for report.py (the trl path wrote this; here we parse nemo's log). cat_loss is trl-only -> empty.
$PYBIN - <<PY
import json, re
cfg = json.load(open("$RUN/config.json")); txt = open("$RUN/train.log").read()
hist = [{"step": int(s), "loss": float(l)} for s, l in re.findall(r"step (\d+) \| epoch \d+ \| loss ([\d.eE+-]+)", txt)]
m = re.search(r"Trainable parameters:\s*([\d,]+)", txt); trainable = int(m.group(1).replace(",", "")) if m else 0
pm = re.search(r"percentage:\s*([\d.]+)\s*%", txt); total = int(trainable / (float(pm.group(1)) / 100)) if pm and float(pm.group(1)) > 0 else trainable
n_train = sum(1 for _ in open("$RUN/data/train.jsonl"))
json.dump(dict(model=cfg["model"], epochs=cfg["epochs"], n_train=n_train, seconds=$TRAIN_SECS,
               trainable=trainable, total=total, history=hist, cat_loss=[]), open("$RUN/train_log.json", "w"))
print(f"train_log.json: {len(hist)} steps, {trainable/1e6:.1f}M trainable")
PY

$PYBIN lora/evaluate.py       > "$RUN/eval.log" 2>&1
$PYBIN lora/report.py         2>&1 | tail -2
