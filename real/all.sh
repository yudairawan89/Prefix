#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
sha256sum -c real/plan.sha256
bash download.sh
python3 prepare.py
python3 fit.py >fit.log
OMP_NUM_THREADS=1 python3 diagnostics.py >diagnostics.log
python3 benchmark.py >bench.log
python3 expanded.py
python3 verify.py >verify.log
python3 direct.py >direct.log
python3 training/refit.py >training/refit.log
python3 training/evaluate.py >training/evaluation.log
python3 training/policy_checkpoints.py >training/policy_checkpoints.log
python3 training/verify_training.py
python3 real/predict.py
python3 real/engine.py
python3 real/criteo.py
python3 real/learn.py LGB XGB CAT RF CF
python3 real/bench.py
bash real/get_hill.sh
python3 real/hill.py
python3 real/envelope.py
python3 real/robust_design.py
python3 real/crosscheck.py
bash real/offline.sh
