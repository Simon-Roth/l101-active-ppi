#!/usr/bin/env bash
# Downloads WMT24++ English-Greek (Deutsch et al., 2025) from the mt-metrics-eval bundle into data/wmt24pp, for the
# blind check of notebook 05. Only these files are extracted (17 MB); the stream reads about 0.5 GB of the archive.
# The bundle is updated in place under a fixed URL, so the files used are pinned by their sha256 below.
set -euo pipefail

URL="https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz"
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"   # this file, which lists the pinned files below
cd "$(dirname "$0")/../data"

if [ -d wmt24pp ]; then
  echo "data/wmt24pp already exists, nothing to do."
else
  # exact member names (the files of SUMS below), which GNU tar and the bsdtar of macOS both accept
  members=$(sed -n '/^SUMS_START$/,/^SUMS_END$/p' "$SELF" | awk 'NF == 2 {print "mt-metrics-eval-v2/wmt24pp/" $2}')
  mkdir -p wmt24pp_tmp
  curl -sL --fail "$URL" | tar -xz -C wmt24pp_tmp $members
  mv wmt24pp_tmp/mt-metrics-eval-v2/wmt24pp wmt24pp && rm -rf wmt24pp_tmp
fi

cd wmt24pp
# shasum is on every Mac and most Linux systems; the sha256sum of macOS takes no long options, so none are used
if command -v shasum >/dev/null; then CHECK="shasum -a 256 -c"; else CHECK="sha256sum -c"; fi
if ! out=$(sed -n '/^SUMS_START$/,/^SUMS_END$/p' "$SELF" | awk 'NF == 2' | $CHECK 2>&1); then
  echo "$out" | grep -v ': OK$'; echo "Stop: data/wmt24pp does not match the pinned sha256 sums."; exit 1
fi
echo "data/wmt24pp: all files match their sha256."
exit 0

SUMS_START
e710720e5f9d1762a4c4b38b610420feddf02a7001ed8e88e7ebc3e51c370c1c  documents/en-el_GR.docs
8a171568e28dfd8e0d82891009416cecbe0dc8654709d89fd3f965914412e7d1  metadata/en-el_GR/src.jsonl
d42df9313b4fb9004c9228ad21573d6639866c81af52a4b4595f174d2ee0925f  references/en-el_GR.posteditA.jsonl
79e3ab77609b1ce8170a5fd846da4ee4f2bd12c72010313ec9c0292b65fda6bc  references/en-el_GR.refA.jsonl
526e04c8f0f7f197cc3b3e2431ab50c8ac7be466cee4f7ddadac89c32d9ae68d  sources/en-el_GR.jsonl
6f6c7ce2a1f544b17e5d7336a800ae533130cf69492a56f38a66f86e2c9eb1a4  system-outputs/en-el_GR/Aya23.jsonl
e2031aeff8ed216ac1c67a67e71243e78e511dd1ed19198674d7f8ba1dbcb8f7  system-outputs/en-el_GR/CommandR-plus.jsonl
b8a7ef5077ad5a55c5a3b78e7c108c800ae41786b6b7601f7624be99421b98ec  system-outputs/en-el_GR/DeepL.jsonl
b04e4bcbbec7d711c491370476c856c3d4d0ecead6102cd1fa94f54f77b4e4ef  system-outputs/en-el_GR/Gemini-1.5-Flash.jsonl
c44d0ede8c32bfe194952611eb712dc381bfd9043cf33cfd3374ce87ad44c1c4  system-outputs/en-el_GR/Gemini-1.5-Pro.jsonl
bdab12d8da9ae604b79b6052c8cdffe518b0c3b645d7066c21f4fca2018b5491  system-outputs/en-el_GR/Google.jsonl
d45f857351116e2c3aaac2b4cf166f5aa57a825c71269616e5b23de099159eca  system-outputs/en-el_GR/Microsoft.jsonl
a41c151a339a123fb09b68b48f34151a92d7801cf6b504dc4a842767d769061d  system-outputs/en-el_GR/Yandex.jsonl
e9d49952f8bcb3bd045d71d7c64f3132d3f9b883142ff812e92e16f5b1a6a58a  system-outputs/en-el_GR/posteditA.jsonl
a1a09c23d5378c73c0d623e2b3f3ba1618a641dd62360ba75a9bbf750c9c1884  system-outputs/en-el_GR/refA.jsonl
SUMS_END
