#!/bin/bash -l
#$ -N navi_v3_prepare
#$ -l h_rt=00:30:00
#$ -l mem_per_core=8G
#$ -pe omp 2
#$ -cwd
#$ -j y

set -euo pipefail
module load python3/3.12.4
cd "${SGE_O_WORKDIR:?Submit from the isolated v3 baseline directory}"
source "${REPAIR_ROOT:?Set the existing repair environment}/.venv_scc/bin/activate"
export HF_HOME="$PWD/.hf_data_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD"

python -m navisec.package_scc --verify-root .
python -m pytest -q tests/test_v3_baseline.py tests/test_choice_panel.py tests/test_tokenize.py
python -m navisec.v3_baseline prepare --bundle bundle --output frozen \
  --seed-sha256 "${SEED_SHA256:?Set the frozen local seed hash}" \
  --repair "$REPAIR_ROOT" --knowledge "${KNOWLEDGE_ROOT:?Set the preserved v2 experiment}"
