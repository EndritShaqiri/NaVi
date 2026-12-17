#!/bin/bash -l
#$ -N navi_v3_data
#$ -l h_rt=01:00:00
#$ -l mem_per_core=8G
#$ -pe omp 2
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
python -m navisec.v3_data freeze --bundle bundle --baseline "${BASELINE_ROOT:?}" \
  --baseline-sha256 "${BASELINE_SHA256:?}" --output frozen_sft
