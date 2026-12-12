"""Tables 1 and 2 rescored on the support common to all estimators.

Inputs: the phantom cells of the four realistic regimes (seeds 2000, 20 blocks, six curvatures); the cached curves of
the instrumental estimator, the near-Gaussian model and the combination (<cache>/est/); the truth curves of
experiments/table2_robust_truth.py (<cache>/fits/truth_<stem>.npz); <cache>/meanbin/<stem>.npz for the average scale.
Common support on A's scale: the supported grid widths between the instrumental estimator's outermost bin centres
(outside them its curve is a constant extension). Average scale: the supported grid widths between the outermost bin
centres of binning on the two-reader mean.
Output: <results>/common_support.{json,txt}: per regime the share of the supported grid excluded, the RMSE of each
curve on the supported range and on the common support (own-sample and population target), the ratio binned on A /
instrumental, the gain of the combination with its paired block-bootstrap interval (10,000 draws, seed 0), and the
ratio binned on the mean / model on the average scale.
Check: on the supported range the scores equal those of sizebias/phantom/score_cells.py (a second code path) to 1e-9.
Usage: python experiments/tableS2_common_support.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature -1.0, blocks 0-1 (after table2_model_fits.py fit, table2_robust_truth.py truths
           and meanbin-cache, each with --quick).
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import truth as NT  # noqa: E402
from truth import GRID  # noqa: E402
import estimators as E  # noqa: E402
import score_cells as SC  # noqa: E402
import table2_robust_truth as RT  # noqa: E402
from table2_robust_truth import cf, bin12, ci, NBOOT, FITS, EST, CACHE  # noqa: E402
import paths  # noqa: E402


def cell(a):
    tag, c, b = a
    f = cf(tag, c, b)
    px = NT.cell_points(f)
    t = np.load(FITS / f"truth_{f.stem}.npz")
    tri, k = E._ti_bins(px)
    xb, _ = E._bin_means(k, px["A"][tri], (px["S"] - px["A"])[tri])
    supA = t["sup_A"]
    com = supA & (GRID >= xb.min()) & (GRID <= xb.max())
    okA = px["oA"] & px["oS"]
    cur = {"cp_A": bin12((px["S"] - px["A"])[okA], px["A"][okA]), "ti": np.load(EST / f"{f.stem}__ti.npy"),
           "model": np.load(EST / f"{f.stem}__mem2_30.npy"), "gs": np.load(EST / f"{f.stem}__gs_mem2_30.npy")}
    out = {"excl_A": float(1 - com.sum() / supA.sum())}
    for e, v in cur.items():
        for tg in ("own", "pop"):
            out[f"{e}|{tg}|supported"] = NT.rmse(v, t[f"A_{tg}_mean"], supA)
            out[f"{e}|{tg}|common"] = NT.rmse(v, t[f"A_{tg}_mean"], com)
    z = np.load(CACHE / "meanbin" / f"{f.stem}.npz")
    mean = 0.5 * (px["A"] + px["B"])[tri]
    km = NT.qbins(mean, 12)
    xm = np.bincount(km, mean, 12) / np.bincount(km, None, 12)
    supM = t["sup_avg"]
    comM = supM & (GRID >= xm.min()) & (GRID <= xm.max())
    out["excl_avg"] = float(1 - comM.sum() / supM.sum())
    for e in ("cp_mean", "model_avg"):
        for tg in ("own", "pop"):
            out[f"{e}|{tg}|supported"] = NT.rmse(z[e], t[f"avg_{tg}_mean"], supM)
            out[f"{e}|{tg}|common"] = NT.rmse(z[e], t[f"avg_{tg}_mean"], comM)
    _, tg2, sup2 = SC.load(f, pop=True, same_seed=True)                    # second code path, supported range
    out["second_path_diff"] = max(abs(float(np.sqrt(np.mean((cur[e] - tg2[t2])[sup2] ** 2))) - out[f"{e}|{tg}|supported"])
                                  for e in ("ti", "model", "gs") for tg, t2 in (("own", "A"), ("pop", "Apop")))
    return a, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature -1.0, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        RT.set_quick()
    REAL4, CURVS, NBLK, REGIMES = RT.REAL4, RT.CURVS, RT.NBLK, RT.REGIMES
    pending = [(REGIMES[r], c, b) for r in REAL4 for c in CURVS for b in range(NBLK)]
    q = " --quick" if a.quick else ""
    for d, what, cmd in ((FITS, "truth_{}.npz", f"table2_robust_truth.py truths{q}"), (CACHE / "meanbin", "{}.npz", f"table2_robust_truth.py meanbin-cache{q}")):
        miss = [cf(*x).stem for x in pending if not (d / what.format(cf(*x).stem)).exists()]
        if miss:
            sys.exit(f"{len(miss)} files missing in {d}, e.g. {what.format(miss[0])}. Run first: python experiments/{cmd}")
    with RT._pool(a.jobs) as p:
        R = dict(p.map(cell, pending, chunksize=8))
    idx = np.random.default_rng(0).integers(0, NBLK, (NBOOT, NBLK))
    res, lines = {"regimes": {}}, []
    worst = max(v.pop("second_path_diff") for v in R.values())
    for r in REAL4:
        tag = REGIMES[r]
        B = {k: np.array([np.mean([R[(tag, c, b)][k] for c in CURVS]) for b in range(NBLK)]) for k in R[pending[0]]}
        cells = np.array([R[(tag, c, b)]["excl_A"] for c in CURVS for b in range(NBLK)])
        e = {k: float(v.mean()) for k, v in B.items()}
        e["excl_A_max"] = float(cells.max())
        for tg in ("own", "pop"):
            for sup in ("supported", "common"):
                g = B[f"ti|{tg}|{sup}"] - B[f"gs|{tg}|{sup}"]
                e[f"gain|{tg}|{sup}"] = {"mean": float(g.mean()), "ci95": ci(g, idx), "rel": float(g.mean() / B[f"ti|{tg}|{sup}"].mean())}
                e[f"ratio_cpA_ti|{tg}|{sup}"] = e[f"cp_A|{tg}|{sup}"] / e[f"ti|{tg}|{sup}"]
                e[f"ratio_cpmean_model|{tg}|{sup}"] = e[f"cp_mean|{tg}|{sup}"] / e[f"model_avg|{tg}|{sup}"]
        res["regimes"][r] = e
        lines.append(f"{r:>10}: excluded {100 * e['excl_A']:.1f}% of the supported grid (max {100 * e['excl_A_max']:.1f}%), average scale "
                     f"{100 * e['excl_avg']:.1f}% | own, supported -> common: binned on A {e['cp_A|own|supported']:.3f} -> {e['cp_A|own|common']:.3f}, "
                     f"instrumental {e['ti|own|supported']:.3f} -> {e['ti|own|common']:.3f}, model {e['model|own|supported']:.3f} -> {e['model|own|common']:.3f}, "
                     f"combination {e['gs|own|supported']:.3f} -> {e['gs|own|common']:.3f}; ratio {e['ratio_cpA_ti|own|supported']:.2f} -> "
                     f"{e['ratio_cpA_ti|own|common']:.2f}; gain {e['gain|own|supported']['mean']:+.3f} -> {e['gain|own|common']['mean']:+.3f} "
                     f"[{e['gain|own|common']['ci95'][0]:+.3f}, {e['gain|own|common']['ci95'][1]:+.3f}]; mean/model ratio "
                     f"{e['ratio_cpmean_model|own|supported']:.2f} -> {e['ratio_cpmean_model|own|common']:.2f}")
    res["check_second_code_path"] = worst
    lines.insert(0, f"CHECK {'OK' if worst <= 1e-9 else 'FAIL'}: supported-range scores equal those of score_cells.py (second code path), "
                    f"max |diff| {worst:.2e}")
    stem = "common_support_quick" if a.quick else "common_support"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if worst <= 1e-9 else 1)


if __name__ == "__main__":
    main()
