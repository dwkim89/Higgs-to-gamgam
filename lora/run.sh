#!/bin/bash
# One LoRA experiment end to end. Every run gets its own directory, report, and a row in lora/runs/INDEX.md.
# Usage: NAME=v2 NOTE="what changed" [MODEL=..] [EPOCHS=2] [LR=2e-4] [R=16] [NUMERIC_AS_CODE=1 CODE_SIGNATURE=1 AUGMENT=1 SYSTEM_PROMPT=0 EXTRA_FAMILIES=0 RETAIN_SET=0 RAG=0 MORE_PHRASES=0 SEED=0 GENERAL_MIX=0 V8_FORMAT=0 V9_FORMAT=0 BATCH=8 GRAD_ACCUM=1 GRAD_CKPT=0] bash lora/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NAME:?set NAME}" "${NOTE:?set NOTE}"
export RUN=lora/runs/$NAME MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct} EPOCHS=${EPOCHS:-2} LR=${LR:-2e-4} R=${R:-16}
export NUMERIC_AS_CODE=${NUMERIC_AS_CODE:-1} CODE_SIGNATURE=${CODE_SIGNATURE:-1} AUGMENT=${AUGMENT:-1}
export SYSTEM_PROMPT=${SYSTEM_PROMPT:-0} EXTRA_FAMILIES=${EXTRA_FAMILIES:-0} RETAIN_SET=${RETAIN_SET:-0} RAG=${RAG:-0} MORE_PHRASES=${MORE_PHRASES:-0} SEED=${SEED:-0} GENERAL_MIX=${GENERAL_MIX:-0} V8_FORMAT=${V8_FORMAT:-0} V9_FORMAT=${V9_FORMAT:-0} BATCH=${BATCH:-8} GRAD_ACCUM=${GRAD_ACCUM:-1} GRAD_CKPT=${GRAD_CKPT:-0}
[ -e "$RUN/results.jsonl" ] && { echo "$RUN already has results; pick a new NAME"; exit 1; }
mkdir -p "$RUN"
.venv/bin/python - <<PY
import json, os
json.dump(dict(run="$NAME", note=os.environ["NOTE"], model="$MODEL", epochs=int("$EPOCHS"), lr=float("$LR"), lora_r=int("$R"),
               numeric_as_code="$NUMERIC_AS_CODE" == "1", code_signature="$CODE_SIGNATURE" == "1", augment="$AUGMENT" == "1",
               system_prompt="$SYSTEM_PROMPT" == "1", extra_families="$EXTRA_FAMILIES" == "1", retain_set="$RETAIN_SET" == "1", rag="$RAG" == "1", more_phrases="$MORE_PHRASES" == "1", seed=int("$SEED"), general_mix="$GENERAL_MIX" == "1", v8_format="$V8_FORMAT" == "1", v9_format="$V9_FORMAT" == "1", batch=int("$BATCH"), grad_accum=int("$GRAD_ACCUM"), grad_ckpt="$GRAD_CKPT" == "1"),
          open("$RUN/config.json", "w"), indent=1)
PY
P=.venv/bin/python
$P lora/gen_data.py   2>&1 | tee "$RUN/gen.log"   | grep -E "n_train|Error"
$P lora/train.py      > "$RUN/train.log" 2>&1
$P lora/evaluate.py   > "$RUN/eval.log"  2>&1
$P lora/report.py     2>&1 | tail -2
