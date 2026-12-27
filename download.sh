set -e
curl -fsSL --retry 2 'https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz' -o criteo.csv.gz
echo '2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc  criteo.csv.gz' | sha256sum -c -
