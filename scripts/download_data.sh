#!/usr/bin/env bash
# Downloads the mt-metrics-eval data bundle (WMT human + metric scores) into data/.
# URL taken from mt_metrics_eval/data.py (TGZ) at the pinned commit.
set -euo pipefail

URL="https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz"
cd "$(dirname "$0")/../data"

if [ -d mt-metrics-eval-v2 ]; then
  echo "data/mt-metrics-eval-v2 already exists, nothing to do."
  exit 0
fi

echo "Downloading $URL ..."
curl -L --fail --progress-bar -o mt-metrics-eval-v2.tgz "$URL"
# The bundle is updated in place under a fixed URL, so record what we got.
SHA=$(shasum -a 256 mt-metrics-eval-v2.tgz 2>/dev/null || sha256sum mt-metrics-eval-v2.tgz)
printf "url: %s\ndownloaded: %s\nsha256: %s\n" "$URL" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SHA%% *}" > DOWNLOAD_INFO.txt
cat DOWNLOAD_INFO.txt
echo "Extracting ..."
tar xzf mt-metrics-eval-v2.tgz
rm mt-metrics-eval-v2.tgz
echo "Done:"
du -sh mt-metrics-eval-v2
ls mt-metrics-eval-v2
