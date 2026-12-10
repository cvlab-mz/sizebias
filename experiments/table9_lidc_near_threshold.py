"""How close to the 6 and 8 mm thresholds are the LIDC-IDRI nodules whose size band differs between the model-corrected
and the consensus-corrected reading.

Point fit only, by the code path of table8_lidc.clinical (each patient half corrected with curves fitted on the other).
Reading: among changed nodules, the share whose model-corrected diameter lies within 0.5 mm of the nearer of 6 and
8 mm. Samples: primary (2-4 readers) and nodules marked by three or four readers (ge3).
Check: the band-change share must equal clinical.model_vs_cp_C50 of the point estimate of experiments/table8_lidc.py run
(<results>/lidc_<sample>.json); the changed set is recounted by a direct loop.
Usage: python experiments/table9_lidc_near_threshold.py [--crops DIR] [--quick]
  --quick: primary sample only, against lidc_primary_quick.json (python experiments/table8_lidc.py run --quick).
Output: <results>/lidc_near_threshold.{json,txt}
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table8_lidc as L  # noqa: E402
from lidc_read import load, CROPS  # noqa: E402
import paths  # noqa: E402


def run_file(sample, tag=""):
    f = paths.RESULTS / f"lidc_{sample}{tag}.json"
    if not f.exists():
        sys.exit(f"{f} not found. Run first: python experiments/table8_lidc.py run --sample {sample} "
                 + ("--quick" if tag else "--boot 2000 --slim"))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default=str(CROPS))
    ap.add_argument("--quick", action="store_true", help="primary sample only, against the quick lidc_run result")
    a = ap.parse_args()
    tag = "_quick" if a.quick else ""
    samples = (("primary", None),) if a.quick else (("primary", None), ("ge3", (3, 4)))
    res, lines = {"samples": {}}, []
    px0, _ = load(a.crops)
    for s, readers in samples:
        px = px0 if readers is None else {k: v[(px0["n_ann"] >= readers[0]) & (px0["n_ann"] <= readers[1])] for k, v in px0.items()}
        J = json.loads(run_file(s, tag).read_text())
        if len(px["S"]) != J["info"]["clusters"]:
            sys.exit(f"{s}: {len(px['S'])} nodules, JSON has {J['info']['clusters']}")
        hc = {h: L.half_fit(px, h)[1] for h in ("half1", "half2")}
        o = px["oS"]
        xh = {}
        for arm in ("model", "cp_C50"):
            v = np.full(len(o), np.nan)
            for h, other in (("half1", "half2"), ("half2", "half1")):
                sel = o & (px["half"] == h)
                v[sel] = L.correct(px["S"][sel], hc[other][arm])
            xh[arm] = v
        xm, xc = xh["model"][o], xh["cp_C50"][o]
        ch = L.band(xm) != L.band(xc)
        share = float(ch.mean())
        ref = J["point"]["clinical"]["model_vs_cp_C50"]
        if abs(share - ref) > 1e-12:
            sys.exit(f"CHECK FAIL {s}: band change {share!r} vs JSON {ref!r}")
        loop = sum(1 for u, w in zip(xm, xc) if sum(u >= t for t in L.BANDS) != sum(w >= t for t in L.BANDS))   # check 2
        if loop != int(ch.sum()):
            sys.exit(f"RECOUNT FAIL {s}: {loop} vs {int(ch.sum())}")
        dist = np.min(np.abs(xm[:, None] - np.array(L.BANDS)[None]), 1)
        e = {"nodules": int(len(o)), "detected": int(o.sum()), "changed": int(ch.sum()), "band_change_share": share,
             "within_0.25": float(np.mean(dist[ch] <= 0.25)), "within_0.5": float(np.mean(dist[ch] <= 0.5)),
             "within_1.0": float(np.mean(dist[ch] <= 1.0)), "all_detected_within_0.5": float(np.mean(dist <= 0.5)),
             "median_abs_diff_changed_mm": float(np.median(np.abs(xm - xc)[ch])),
             "median_abs_diff_all_mm": float(np.median(np.abs(xm - xc))),
             "changed_model_band_higher": int(np.sum(L.band(xm)[ch] > L.band(xc)[ch]))}
        res["samples"][s] = e
        lines.append(f"{s:>8}: {e['detected']} detected nodules, band differs for {e['changed']} ({100 * share:.1f}%, equals the JSON "
                     f"point); of these, model-corrected diameter within 0.25 / 0.5 / 1.0 mm of 6 or 8 mm: "
                     f"{100 * e['within_0.25']:.1f}% / {100 * e['within_0.5']:.1f}% / {100 * e['within_1.0']:.1f}% "
                     f"(all detected nodules within 0.5 mm: {100 * e['all_detected_within_0.5']:.1f}%); median |model - consensus "
                     f"corrected| among changed {e['median_abs_diff_changed_mm']:.2f} mm (all {e['median_abs_diff_all_mm']:.2f}); "
                     f"model band higher in {e['changed_model_band_higher']} of {e['changed']}")
    lines.append("CHECK OK: band-change shares equal the table8_lidc.py point estimates; changed sets recounted by a direct loop")
    paths.results_file(f"lidc_near_threshold{tag}.json").write_text(json.dumps(res, indent=1))
    paths.results_file(f"lidc_near_threshold{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
