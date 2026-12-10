"""Overlap description in LIDC-IDRI (descriptive, no criterion).

On primary clusters (2-4 readers) with the segmenter detected (not truncated, not shared): per-nodule Dice between the
segmenter reading and each marked reader, beside the Dice between each pair of marked readers on the same clusters.
Median and IQR over pairs, and over clusters (cluster mean).
Usage: python experiments/table8_lidc_overlap.py [--crops DIR] [--quick]
  --quick: the first 200 crop files only.
Output: <results>/table8_lidc_overlap.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import lidc_read as L  # noqa: E402
import paths  # noqa: E402


def dice(a, b):
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else np.nan


def summ(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return {"n": int(len(v)), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default=str(L.CROPS))
    ap.add_argument("--quick", action="store_true", help="the first 200 crop files only")
    a = ap.parse_args()
    files = sorted(L.require_crops(a.crops).glob("LIDC_*_n*.npz"))
    if a.quick:
        files = files[:200]
    sh = L.shared_components([f for f in files if str(np.load(f)["patient"]) not in L.EXCLUDE])
    sr, rr, sr_c, rr_c, n = [], [], [], [], 0
    for f in files:
        z = np.load(f)
        if str(z["patient"]) in L.EXCLUDE: continue
        k = int(z["n_ann"])
        if k < 2 or k > 4: continue
        R = z["readers"].astype(bool)
        m, det, tr = L.seg_reading(z["seg"], R)
        if not det or tr or f.stem in sh: continue
        n += 1
        ds = [dice(m, R[i]) for i in range(k)]
        dr = [dice(R[i], R[j]) for i in range(k) for j in range(i + 1, k)]
        sr += ds; rr += dr; sr_c.append(np.mean(ds)); rr_c.append(np.mean(dr))
    out = {"note": "overlap description; descriptive, no criterion",
           "clusters": n, "seg_reader_pairs": summ(sr), "reader_reader_pairs": summ(rr),
           "seg_reader_cluster_mean": summ(sr_c), "reader_reader_cluster_mean": summ(rr_c)}
    p = paths.results_file("lidc_overlap" + ("_quick" if a.quick else "") + ".json")
    p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
