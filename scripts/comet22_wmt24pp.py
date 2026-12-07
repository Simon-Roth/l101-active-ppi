"""COMET-22 (Unbabel/wmt22-comet-da; Rei et al., 2022) of the eight MT systems on the kept lines of WMT24++
English-Greek, against the posteditA reference. The bundle stores no COMET-22 for WMT24++, so it is computed once
here and stored in results/comet22_wmt24pp_en-el.csv, which data.load_wmt24pp reads. Needs unbabel-comet (not in
requirements.txt; only this script uses it) and runs on CPU in about a quarter of an hour.

    python scripts/comet22_wmt24pp.py
"""
import pandas as pd
from comet import download_model, load_from_checkpoint

from ppi_mt import RESULTS, data

raw = data.wmt24pp_raw()
keep = data.wmt24pp_keep(raw)
rows = [{"line": int(i), "system": s, "src": raw["source"][i], "mt": raw["outputs"][s][i], "ref": raw["reference"][i]}
        for i in keep for s in data.WMT24PP_SYSTEMS]
model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
out = model.predict([{k: r[k] for k in ("src", "mt", "ref")} for r in rows], batch_size=32, gpus=0, progress_bar=False)
table = pd.DataFrame({"line": [r["line"] for r in rows], "system": [r["system"] for r in rows],
                      "COMET-22": out.scores})
table.to_csv(RESULTS / "comet22_wmt24pp_en-el.csv", index=False)
print(f"{len(table)} scores, mean {table['COMET-22'].mean():.3f}")
