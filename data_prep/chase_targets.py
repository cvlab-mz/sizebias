"""Two-observer statistics of a retinal dataset, the calibration targets of the phantom readers.

One observer is the reference (core pixels and w_ref from its mask, sizebias/width/width.py), the other is read at the same
pixels as w_oth. The difference d = w_oth - w_ref is binned on w_ref, on w_oth and on their mean (bins <=2, 2-3, 3-4,
4-6, 6-8, >8 px), each observer in turn as reference, with image-bootstrap intervals. Also written: the quantiles of
the core-pixel reference widths over both directions, from which the phantom draws its vessel widths.
Output: results/<set>_observers.json and results/<set>_width_quantiles.json.
Usage: python data_prep/chase_targets.py [chasedb1|stare|drive|fovea]
"""
import json
import pathlib
import sys

import numpy as np
from PIL import Image

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import width as gw  # noqa: E402
from observers import DATASETS, gray  # noqa: E402
import paths  # noqa: E402

EDGES = (2.0, 3.0, 4.0, 6.0, 8.0)
NAMES = ("<=2", "2-3", "3-4", "4-6", "6-8", ">8")
B, SEED = 2000, 20261111


def per_image(ds, ref, oth):
    d = ds["dir"]
    rows = []
    for stem in sorted(f.stem for f in d.glob(ds["glob"])):
        img = np.array(Image.open(ds["img"](d, stem)).convert("RGB"))
        L, P = gray(ds["obs"][ref](d, stem)), gray(ds["obs"][oth](d, stem))
        r = gw.measure_pair(L, P, img)
        rows.append((r["wL"], r["wP"], r["matched"], r["dice"]))
    return rows


def binned(rows, key, w):
    """Per-image sums for a pixel-weighted bin mean; key picks the binning variable."""
    S = np.zeros((len(rows), len(NAMES)))
    N = np.zeros((len(rows), len(NAMES)))
    for i, (wr, wo, m, _) in enumerate(rows):
        sel = m & np.isfinite(wr) & np.isfinite(wo)
        d = wo[sel] - wr[sel]
        x = {"ref": wr[sel], "oth": wo[sel], "mean": 0.5 * (wr[sel] + wo[sel])}[key]
        k = np.searchsorted(EDGES, x, side="right")
        np.add.at(S[i], k, d)
        np.add.at(N[i], k, 1)
    est = S.sum(0) / np.maximum(N.sum(0), 1)
    bs = np.stack([(S * wi[:, None]).sum(0) / np.maximum((N * wi[:, None]).sum(0), 1) for wi in w])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return {nm: {"mean": float(est[j]), "ci": [float(lo[j]), float(hi[j])], "n": int(N.sum(0)[j])}
            for j, nm in enumerate(NAMES)}


def marginal(rows, w):
    S = np.array([np.nansum((wo - wr)[m]) for wr, wo, m, _ in rows])
    N = np.array([m.sum() for _, _, m, _ in rows], float)
    bs = (w * S).sum(1) / (w * N).sum(1)
    return {"mean": float(S.sum() / N.sum()), "ci": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
            "n": int(N.sum())}


def main(name):
    ds = DATASETS[name]
    paths.require(ds["dir"], name)
    o1, o2 = ds["obs"]
    report = {"data": f"{ds['desc']}, observers {o1} and {o2}", "width_reader": "sizebias/width/width.py measure_pair",
              "bins_px": NAMES, "bootstrap": {"B": B, "seed": SEED, "unit": "image"}}
    widths = []
    for ref, oth in ((o1, o2), (o2, o1)):
        rows = per_image(ds, ref, oth)
        widths += [r[0][np.isfinite(r[0])] for r in rows]
        n = len(rows)
        w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=B).astype(float)  # image bootstrap
        cov = float(np.concatenate([r[2] for r in rows]).mean())
        res = {"matched_fraction": cov, "dice_mean": float(np.mean([r[3] for r in rows])),
               "marginal": marginal(rows, w)}
        for key in ("ref", "oth", "mean"):
            res[f"binned_on_{key}"] = binned(rows, key, w)
        report[f"ref={ref},other={oth}"] = res
        print(f"\nreference {ref}, other {oth}: matched {cov:.3f}, Dice {res['dice_mean']:.3f}, "
              f"marginal d {res['marginal']['mean']:+.3f} {np.round(res['marginal']['ci'], 3)}")
        print(f"  {'bin (px)':>9} | {'on ref width':>24} | {'on other width':>24} | {'on mean width':>24}")
        for nm in NAMES:
            cells = []
            for key in ("ref", "oth", "mean"):
                c = res[f"binned_on_{key}"][nm]
                cells.append(f"{c['mean']:+.3f} [{c['ci'][0]:+.2f},{c['ci'][1]:+.2f}] n={c['n']:>5}")
            print(f"  {nm:>9} | " + " | ".join(f"{c:>24}" for c in cells))
    out = paths.results_file(f"{name}_observers.json")
    out.write_text(json.dumps(report, indent=1))
    wl = np.concatenate(widths)
    q = paths.results_file(f"{name}_width_quantiles.json")
    q.write_text(json.dumps({"n": int(len(wl)), "quantiles": np.quantile(wl, np.linspace(0, 1, 101)).tolist()},
                            indent=1))
    print(f"\nwritten {out} and {q}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "chasedb1")
