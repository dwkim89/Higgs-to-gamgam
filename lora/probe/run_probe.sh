#!/bin/bash
# Run the Tier-1 capability probe on a model, inside the NeMo AutoModel container (GPU).
# Env: MODEL, ADAPTER (optional), TAG_BASE, TAG_TUNED, OUT, PROBE_N. Pins one GPU (trl/HF single-device).
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
# Tier-1 HEP stack into the SYSTEM site so both the eval process AND the `python -I` grader subprocess see it
pip install -q awkward uproot vector hist lmfit iminuit pyhf cabinetry 2>/dev/null
python -I -c "import awkward, vector, pyhf, scipy" 2>/dev/null || pip install -q awkward vector hist lmfit iminuit pyhf cabinetry
# per-job probe file under OUT so concurrent probe jobs never share/clobber one probe.jsonl (avoids a race)
export PROBE_FILE="${OUT:-lora/probe/out}/probe.jsonl"
if [ ! -f "$PROBE_FILE" ] || [ "${TRUST_ONLY:-0}" = "1" ] || [ "${FORCE_BUILD:-0}" = "1" ]; then
  PROBE_N=${PROBE_N:-6} PROBE_NCASES=${PROBE_NCASES:-4} python lora/probe/build_probe.py | tail -2
fi
if [ "${AGENTIC:-0}" = "1" ]; then python lora/probe/run_agentic.py; else python lora/probe/run_probe.py; fi
