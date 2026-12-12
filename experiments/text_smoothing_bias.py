"""Bias and spread of each estimator per curvature in the phantom, and the smoothing bias of the instrumental estimator.

Inputs: the phantom cells of the four realistic regimes (seeds 2000, 20 blocks, six curvatures); the cached curves
(instrumental estimator, near-Gaussian model, combination); the fitted states and truth files of
experiments/table2_model_fits.py and experiments/table2_robust_truth.py (<cache>/fits/).
Truth a_S per regime and curvature: the A-scale mean truth pooled over all blocks (60 bins of the true width W, placed
at the bin mean of A); for the robust model the pooled Student-t location truth. Common grid: the widths supported in
all blocks.
Per estimator: RMS over the grid of the bias (mean curve over the blocks minus the truth) and of the SD over blocks.
Smoothed target of the instrumental estimator per cell: in each of its 15 bins of Y_B, the mean of the pooled truth
evaluated at each location's true width, placed at the bin's mean of Y_A (what binning on the instrument estimates).
Reported per regime and curvature: RMS of (instrumental mean curve - a_S), of (instrumental mean curve - mean
smoothed target) and of (mean smoothed target - a_S).
All quantities are given on the common grid ("full") and on its interior ("interior"): the widths between the
outermost bin centres of the instrumental estimator and of the true-width bins in all blocks. Outside its outermost
bin centres a binned curve is a constant extension, which is part of its error on the full grid.
Check of the code: on the pooled locations and with the truth's own 60 bins of the true width, the binning and
placement code returns the truth exactly when each location carries the truth value of its own bin. The effect of
interpolating the truth between its bins is reported as a floor. Also reported ("baseline"): the smoothed target with
15 bins on the true width per cell, whose distance from the truth measures what is not smoothing by the instrument:
the coarser bins and the difference between triple-read locations and locations read by S and A.
Output: <results>/smoothing_bias.{json,txt}.
Usage: python experiments/text_smoothing_bias.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature -1.0, blocks 0-1 (after table2_model_fits.py fit --quick and
           table2_robust_truth.py truths --quick).
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import truth as NT  # noqa: E402
from truth import GRID  # noqa: E402
import table2_robust_truth as RT  # noqa: E402
from table2_robust_truth import cf, FITS, EST  # noqa: E402
import paths  # noqa: E402


def group(a):
    tag, c = a
    fl = [cf(tag, c, b) for b in range(RT.NBLK)]
    pxs = [NT.cell_points(f) for f in fl]
    W, YS, YA, _ = NT.pool(pxs, "A")
    k = NT.qbins(W, 60)
    n = np.bincount(k, None, 60)
    wm, am, dm = (np.bincount(k, v, 60) / n for v in (W, YA, YS - YA))
    truth = NT.on_grid(am, dm)
    tau_pool = np.interp(W, wm, dm)
    code_curve = NT.on_grid(am, np.bincount(k, dm[k], 60) / n)            # exact identity: truth value of each location's own bin
    interp_curve = NT.on_grid(am, np.bincount(k, tau_pool, 60) / n)       # with the interpolated truth used for the smoothed target
    rob = NT.truth_curves(W, YS, YA, None, 60, kinds=("rob",))["rob"]
    sup = np.all([np.load(FITS / f"truth_{f.stem}.npz")["sup_A"] for f in fl], 0)
    cur = {"ti": [], "model": [], "gs": [], "nu4": [], "smooth": [], "smooth_W": []}
    lo_, hi_ = [], []
    for f, px in zip(fl, pxs):
        cur["ti"].append(np.load(EST / f"{f.stem}__ti.npy"))
        cur["model"].append(np.load(EST / f"{f.stem}__mem2_30.npy"))
        cur["gs"].append(np.load(EST / f"{f.stem}__gs_mem2_30.npy"))
        z = np.load(FITS / f"{f.stem}.npz")
        cur["nu4"].append(NT.on_grid(z["nu4_g"], z["nu4_a_S"]))
        tri = px["oA"] & px["oB"] & px["oS"]
        tau = np.interp(px["W"][tri], wm, dm)                    # pooled truth at each location's true width
        for nm, v in (("smooth", px["B"][tri]), ("smooth_W", px["W"][tri])):
            kb = NT.qbins(v, 15)
            nb = np.bincount(kb, None, 15)
            xc = np.bincount(kb, px["A"][tri], 15) / nb
            lo_.append(xc.min())
            hi_.append(xc.max())
            cur[nm].append(NT.on_grid(xc, np.bincount(kb, tau, 15) / nb))
    M = {k_: np.mean(v, 0) for k_, v in cur.items()}
    SD = {k_: np.std(v, 0, ddof=1) for k_, v in cur.items()}
    inner = sup & (GRID >= max(lo_)) & (GRID <= min(hi_))
    out = {"grid_points": int(sup.sum()), "interior_points": int(inner.sum()),
           "code_check": float(np.sqrt(np.mean((code_curve - truth)[sup] ** 2))), "code_check_max": float(np.max(np.abs(code_curve - truth)[sup])),
           "interp_floor": float(np.sqrt(np.mean((interp_curve - truth)[sup] ** 2)))}

    def ri(x):
        return float(np.sqrt(np.mean(x[inner] ** 2)))

    def rf(x):
        return float(np.sqrt(np.mean(x[sup] ** 2)))

    for e in ("ti", "model", "gs"):
        out[f"bias_{e}_in"], out[f"sd_{e}_in"] = ri(M[e] - truth), ri(SD[e])
    out["bias_nu4_in"], out["sd_nu4_in"] = ri(M["nu4"] - rob), ri(SD["nu4"])
    out["ti_minus_smooth_in"], out["smooth_minus_truth_in"] = ri(M["ti"] - M["smooth"]), ri(M["smooth"] - truth)
    out["check_smooth_W_minus_truth_in"] = ri(M["smooth_W"] - truth)
    for e in ("ti", "model", "gs"):
        out[f"bias_{e}"], out[f"sd_{e}"] = rf(M[e] - truth), rf(SD[e])
    out["bias_nu4"], out["sd_nu4"] = rf(M["nu4"] - rob), rf(SD["nu4"])
    out["ti_minus_smooth"], out["smooth_minus_truth"] = rf(M["ti"] - M["smooth"]), rf(M["smooth"] - truth)
    out["check_smooth_W_minus_truth"] = rf(M["smooth_W"] - truth)
    return a, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature -1.0, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        RT.set_quick()
    REAL4, CURVS, NBLK, REGIMES = RT.REAL4, RT.CURVS, RT.NBLK, RT.REGIMES
    q = " --quick" if a.quick else ""
    pending = [(REGIMES[r], c) for r in REAL4 for c in CURVS]
    stems = [cf(tag, c, b).stem for tag, c in pending for b in range(NBLK)]
    for what, cmd in (("{}.npz", f"table2_model_fits.py fit{q}"), ("truth_{}.npz", f"table2_robust_truth.py truths{q}")):
        miss = [s for s in stems if not (FITS / what.format(s)).exists()]
        if miss:
            sys.exit(f"{len(miss)} files missing in {FITS}, e.g. {what.format(miss[0])}. Run first: python experiments/{cmd}")
    with RT._pool(a.jobs) as p:
        R = dict(p.map(group, pending))
    res, lines = {"regimes": {}}, []
    chk = max(v["code_check"] for v in R.values())
    small = chk < 1e-12
    b_in = [v["check_smooth_W_minus_truth_in"] for v in R.values()]
    lines.append(f"CHECK {'OK' if small else 'FAIL'}: smoothed-target code path on the pooled locations with the truth's own bins against the truth "
                 f"over the common grid, largest RMS {chk:.2e} px (largest pointwise {max(v['code_check_max'] for v in R.values()):.2e} px)")
    lines.append(f"interpolating the truth between its bins changes it by an RMS of at most {max(v['interp_floor'] for v in R.values()):.3f} px (floor of the smoothed target)")
    lines.append(f"baseline (15 bins on the true width per cell against the truth): interior {min(b_in):.3f}-{max(b_in):.3f} px; full grid up to "
                 f"{max(v['check_smooth_W_minus_truth'] for v in R.values()):.3f} px")
    for r in REAL4:
        res["regimes"][r] = {c: R[(REGIMES[r], c)] for c in CURVS}
        for c in CURVS:
            v = R[(REGIMES[r], c)]
            lines.append(f"{r:>10} c {c}: bias / SD (px) instrumental {v['bias_ti']:.3f} / {v['sd_ti']:.3f}, model {v['bias_model']:.3f} / "
                         f"{v['sd_model']:.3f}, combination {v['bias_gs']:.3f} / {v['sd_gs']:.3f}, robust model {v['bias_nu4']:.3f} / {v['sd_nu4']:.3f}; "
                         f"instrumental - smoothed target {v['ti_minus_smooth']:.3f}, smoothed target - truth {v['smooth_minus_truth']:.3f} | interior "
                         f"({v['interior_points']} of {v['grid_points']} widths): bias instrumental {v['bias_ti_in']:.3f}, model {v['bias_model_in']:.3f}, combination "
                         f"{v['bias_gs_in']:.3f}, robust {v['bias_nu4_in']:.3f}; instrumental - smoothed {v['ti_minus_smooth_in']:.3f}, smoothed - truth "
                         f"{v['smooth_minus_truth_in']:.3f}, baseline {v['check_smooth_W_minus_truth_in']:.3f}")
    res["check_smooth_W"] = chk
    stem = "smoothing_bias_quick" if a.quick else "smoothing_bias"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if small else 1)


if __name__ == "__main__":
    main()
