set -eu
curl -fLsS --retry 3 'https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz' -o real/hill.csv.gz
echo 'bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f  real/hill.csv.gz' | sha256sum -c -
