"""Share of gross reader errors and the readers' noise in the phantom.

Inputs: the phantom cells of the four realistic regimes (seeds 2000, 20 blocks, six curvatures). Per regime, pooled
over blocks and curvatures.
Gross error: |reading - true width| > 3 px. Reported for A, for B, for both readers at one location, and the share of
B's gross errors among locations where A has one.
Reader noise: robust SD (1.4826 x MAD) and plain SD of reading - true width, over locations whose true width lies
between the 5th and 95th percentile of the true width at triple-read locations of the cell (per reader and regime).
Checks: the gross-error share by a second computation (sorted absolute errors); 1.4826 x MAD against the SD on
simulated normal data.
Output: <results>/gross_errors.{json,txt}.
Usage: python experiments/text_gross_errors.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, blocks 0-1 (cells: SIZEBIAS_CURVS=0.5 python sizebias/phantom/cells.py 2000 2 1.05 0.50).
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import truth as NT  # noqa: E402
import paths  # noqa: E402

REGIMES = {"1.05/0.50": "_mA1.05_mB0.50", "0.93/0.66": "_mA0.93_mB0.66", "1.52/0.76": "_mA1.52_mB0.76", "1.20/1.20": "_mA1.20_mB1.20"}
CURVS = ("-1.0", "-0.5", "+0.0", "+0.5", "+1.0", "+1.5")
SEED0, NBLK = 2000, 20
THR = 3.0


def cf(tag, c, b):
    return paths.CACHE / "curv" / f"s{SEED0}{tag}_c{c}_b{b}.npz"


def cell(a):
    tag, c, b = a
    px = NT.cell_points(cf(tag, c, b))
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(px["W"][tri], [0.05, 0.95])
    ins = (px["W"] >= lo) & (px["W"] <= hi)
    out = {}
    for k in "AB":
        o = px["o" + k]
        e = (px[k] - px["W"])[o]
        out["n_" + k], out["gross_" + k] = int(o.sum()), int((np.abs(e) > THR).sum())
        out["gross_second_" + k] = int(len(e) - np.searchsorted(np.sort(np.abs(e)), THR, side="right"))
        out["err_" + k] = (px[k] - px["W"])[o & ins].astype(np.float32)
    both = px["oA"] & px["oB"]
    gA, gB = np.abs(px["A"] - px["W"])[both] > THR, np.abs(px["B"] - px["W"])[both] > THR
    out["n_both"], out["gross_both"], out["gross_A_in_both"] = int(both.sum()), int((gA & gB).sum()), int(gA.sum())
    return a, out


def rsd(e):
    return float(1.4826 * np.median(np.abs(e - np.median(e))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, blocks 0-1")
    a = ap.parse_args()
    regimes, curvs, nblk = REGIMES, CURVS, NBLK
    if a.quick:
        regimes, curvs, nblk = {"1.05/0.50": REGIMES["1.05/0.50"]}, ("+0.5",), 2
    pending = [(tag, c, b) for tag in regimes.values() for c in curvs for b in range(nblk)]
    miss = [cf(*x).name for x in pending if not cf(*x).exists()]
    if miss:
        sys.exit(f"{len(miss)} phantom cells missing, e.g. {miss[:3]}; make them with sizebias/phantom/cells.py")
    with Pool(a.jobs) as p:
        R = dict(p.map(cell, pending, chunksize=8))
    z = np.random.default_rng(0).normal(0, 1.7, 1_000_000)
    ok = abs(rsd(z) - z.std()) < 0.01
    res, lines = {"threshold_px": THR, "regimes": {}}, []
    lines.append(f"CHECK {'OK' if ok else 'FAIL'}: 1.4826 x MAD {rsd(z):.4f} against SD {z.std():.4f} on normal data")
    for r, tag in regimes.items():
        v = [R[(tag, c, b)] for c in curvs for b in range(nblk)]
        e = {}
        for k in "AB":
            n, g, g_second = (sum(x[key + k] for x in v) for key in ("n_", "gross_", "gross_second_"))
            ok &= g == g_second
            err = np.concatenate([x["err_" + k] for x in v]).astype(float)
            e[k] = {"gross_share": g / n, "robust_sd": rsd(err), "sd": float(err.std()), "n": n}
        nb, gb, ga = (sum(x[key] for x in v) for key in ("n_both", "gross_both", "gross_A_in_both"))
        e["both_share"], e["B_given_A"] = gb / nb, gb / max(ga, 1)
        e["robust_sd_mean_AB"] = 0.5 * (e["A"]["robust_sd"] + e["B"]["robust_sd"])
        e["sd_mean_AB"] = 0.5 * (e["A"]["sd"] + e["B"]["sd"])
        res["regimes"][r] = e
        lines.append(f"{r:>10}: gross errors A {100 * e['A']['gross_share']:.2f}%, B {100 * e['B']['gross_share']:.2f}%, both "
                     f"{100 * e['both_share']:.2f}% (B given A {100 * e['B_given_A']:.0f}%); robust SD A {e['A']['robust_sd']:.2f}, "
                     f"B {e['B']['robust_sd']:.2f}, mean {e['robust_sd_mean_AB']:.2f} px; plain SD A {e['A']['sd']:.2f}, B {e['B']['sd']:.2f}, "
                     f"mean {e['sd_mean_AB']:.2f} px")
    lines.insert(1, f"CHECK {'OK' if ok else 'FAIL'}: gross-error counts by two computations agree")
    stem = "gross_errors_quick" if a.quick else "gross_errors"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
