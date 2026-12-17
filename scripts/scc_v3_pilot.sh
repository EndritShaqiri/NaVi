#!/bin/bash -l
#$ -N navi_v3_pilot
#$ -l h_rt=04:00:00
#$ -l gpus=1,gpu_memory=48G,gpu_c=8.0
#$ -l mem_per_core=12G
#$ -pe omp 4
#$ -cwd
#$ -j y
set -euo pipefail
module load python3/3.12.4
cd "${SGE_O_WORKDIR:?}"
source "${REPAIR_ROOT:?}/.venv_scc/bin/activate"
export HF_HOME="$REPAIR_ROOT/.hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$PWD"
python -m navisec.package_scc --verify-root .
python -m pytest -q tests/test_v3_data.py tests/test_v3_sources.py tests/test_v3_experiment.py tests/test_tokenize.py
python -m navisec.v3_experiment pilot --bundle frozen_sft --manifest-sha256 "${TRAIN_SHA256:?}" \
  --baseline "${BASELINE_ROOT:?}" --baseline-sha256 "${BASELINE_SHA256:?}" \
  --learning-rate "${LEARNING_RATE:?}" --output "${PILOT_OUTPUT:?}"
