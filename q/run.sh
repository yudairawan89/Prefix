#!/usr/bin/env bash
set -eu
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
sha256sum -c q/protocol.sha256
bash real/all.sh
bash q/fetch.sh
python3 q/refit.py
python3 q/procedure.py
python3 q/comparator.py
python3 q/rankers.py
python3 q/stress.py
python3 q/sim.py
python3 q/validate.py
python3 q/plots.py
