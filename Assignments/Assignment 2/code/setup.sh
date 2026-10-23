#!/bin/bash
# Colab setup: deps, starter kits, datasets, Track 3 path layout.
set -e
cd /content
pip -q install timm gdown pycocotools > /dev/null
[ -d upar12 ] || git clone -q --depth 1 https://github.com/speckean/UPAR-Challenge-2027 upar12
[ -d upar3 ] || git clone -q --depth 1 https://github.com/MickaelCormier/UPAR-Challenge-2027-Track3 upar3
if [ ! -d /content/data/PETA/images ]; then
  cd /content/upar12 && python download_datasets.py --data-dir /content/data
fi
mkdir -p /content/t3data/pa100k /content/t3data/peta
ln -sfn /content/data/Market1501 /content/t3data/market
PA=$(dirname $(find /content/data/PA100k -name '000001.jpg' | head -1))
ln -sfn "$PA" /content/t3data/pa100k/images
ln -sfn /content/data/PETA/images /content/t3data/peta/images
ls /content/data; echo "PA100k dir: $PA"; ls /content/t3data/peta/images | head -2
echo SETUP_OK
