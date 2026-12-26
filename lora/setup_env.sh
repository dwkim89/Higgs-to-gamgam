#!/bin/bash
# One-time prep for the NeMo AutoModel LoRA pipeline on Perlmutter. Run on a LOGIN node (needs internet).
# Pulls the NGC container, pre-downloads the model, and pre-installs the one missing dep (awkward) onto pscratch.
# Everything heavy lives on pscratch to spare home's inode quota.
#   MODEL=Qwen/Qwen2.5-14B-Instruct bash lora/setup_env.sh
set -euo pipefail
: "${SCRATCH:?SCRATCH must be set}"
IMAGE=${IMAGE:-nvcr.io/nvidia/nemo-automodel:26.10.00}
MODEL=${MODEL:-Qwen/Qwen2.5-14B-Instruct}
export HF_HOME=$SCRATCH/hf_cache PYTHONUSERBASE=$SCRATCH/py_user TRITON_CACHE_DIR=$SCRATCH/.triton XDG_CACHE_HOME=$SCRATCH/.cache
mkdir -p "$HF_HOME" "$PYTHONUSERBASE" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"

# 1. container image (~30GB, one time). nemo_automodel imports only under podman-hpc (rootless-as-root), not shifter.
podman-hpc images 2>/dev/null | grep -q "${IMAGE##*/}" || podman-hpc pull "$IMAGE"

# 2 + 3. inside the container: pre-download the model (compute nodes are offline) and install awkward onto pscratch.
podman-hpc run --rm -v /global/cfs:/global/cfs -v "$SCRATCH:$SCRATCH" \
  -e HOME="$SCRATCH" -e HF_HOME="$SCRATCH/hf_cache" -e PYTHONUSERBASE="$SCRATCH/py_user" \
  "$IMAGE" bash -c '
    set -e
    python -I -c "import awkward" 2>/dev/null || pip install -q awkward   # system site (ephemeral); run_nemo.sh redoes it per job
    python - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download("'"$MODEL"'")
print("model cached:", p)
import awkward, nemo_automodel, peft, transformers, torch
print("container ok: torch", torch.__version__, "nemo_automodel", nemo_automodel.__version__)
PY'
echo "done. image=$IMAGE  model=$MODEL cached under $HF_HOME ; awkward under $PYTHONUSERBASE"
