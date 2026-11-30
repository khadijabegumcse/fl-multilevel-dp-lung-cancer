#!/usr/bin/env bash
# Run the main comparison on one dataset.
# Usage: bash scripts/run_experiments.sh data/lc25000_lung [rounds]
set -euo pipefail
DATA=${1:?give the dataset folder}
ROUNDS=${2:-30}
COMMON=(--data-dir "$DATA" --num-clients 5 --rounds "$ROUNDS" --partition dirichlet --alpha 0.5)

python -m mldp_fl.train "${COMMON[@]}" --local-target-epsilon 8 --run-name two_level
python -m mldp_fl.train "${COMMON[@]}" --local-target-epsilon 8 --no-server-dp --run-name local_only
python -m mldp_fl.train "${COMMON[@]}" --local-target-epsilon 3 --run-name two_level_eps3
python -m mldp_fl.train "${COMMON[@]}" --no-local-dp --no-server-dp --run-name fedavg
python -m mldp_fl.train --data-dir "$DATA" --rounds "$ROUNDS" --mode centralized --run-name central

python -m mldp_fl.plot results/two_level results/two_level_eps3 results/local_only results/fedavg results/central \
    --out results/accuracy_by_round.png
