set -eu
sha256sum -c real/plan.sha256
python3 training/verify_training.py
python3 real/verify_results.py
python3 real/figs.py
python3 training/plots.py
python3 real/fig6.py
