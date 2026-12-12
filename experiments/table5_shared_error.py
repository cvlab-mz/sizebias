"""Shared reader error in the phantom, all estimators (rows of Table 5 and the lower panel of Supplementary Table S3).

Conditions (per-vessel offset shared by readers A and B, standard deviation in px): SR25 (0.25), SR50 (0.50), SA50
(0.50, shared also by the segmenter), the cells of experiments/table5_robustness.py; SR100 (1.0) and SR150 (1.5), made
here with the same generator and seeds (seeds 2000, blocks 0-9, curvatures -1.0, +0.5, +1.5, the four realistic
regimes).
Per cell: the near-Gaussian (nu = 30) and the robust (nu = 4) model by table2_model_fits.fit_px (anchor A, default
settings); the instrumental estimator and the combination (cached curves of table5_robustness.py for its three
conditions).
Scores (RMSE over the supported range, own-sample truth, mean over the curvatures within a block):
  reader A's scale       instrumental estimator, combination, near-Gaussian model against the mean truth;
                         robust model against the robust truth (Student-t location, nu = 4)
  reader-average scale   near-Gaussian model and binning on the two-reader mean (12 bins) against the mean truth;
                         robust model against the robust truth
Paired change from the unperturbed cells of the same blocks, paired block bootstrap (10,000 draws, seed 0).
  check    the generator of this script reproduces a cell of table5_robustness.py (SR50) exactly
  cells    the SR100 and SR150 cells -> <cache>/robustness/<cond>/ (resumable)
  fit      [--conds SR25,SR50,SA50,SR100,SR150]   model fits on the cells of the listed conditions (resumable) ->
           <cache>/shared_error/; unperturbed cells that experiments/table2_model_fits.py has not fitted are fitted too
  summary  <results>/shared_error.{json,txt}; checks: the changes of the instrumental estimator and the combination
           equal those of table5_robustness.py; refitted near-Gaussian curves equal its cached curves
Needs: table5_robustness.py cells, fit and summary; table2_model_fits.py fit; text_gross_errors.py (reader noise).
Usage: python experiments/table5_shared_error.py <check|cells|fit|summary> [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, blocks 0-1, conditions SR50 and SR100 (after the --quick runs of
           table1_phantom_accuracy.py, table5_robustness.py cells, fit and summary, and text_gross_errors.py).
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
import truth as NT  # noqa: E402
import table2_model_fits as MF  # noqa: E402
from regime_grid import GRID  # noqa: E402
from cells import target, CACHE as CURV  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
import paths  # noqa: E402

SEED0, NB, CURVS = 2000, 10, (-1.0, 0.5, 1.5)
ROB = SC.CACHE / "robustness"
OUT = SC.CACHE / "shared_error"
FITS = SC.CACHE / "fits"
EST = SC.CACHE / "est"
SD = {"SR25": 0.25, "SR50": 0.50, "SA50": 0.50, "SR100": 1.0, "SR150": 1.5}
OLD, NEW = ("SR25", "SR50", "SA50"), ("SR100", "SR150")
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}
KEYS = ("ti_A", "gs_A", "nu30_A", "nu4_A", "nu30_avg", "nu4_avg", "cpmean_avg", "ti_pop", "gs_pop")
CAP = 300
QUICK = [False]


def set_quick():
    """Smallest setting: regime 1.05/0.50, curvature +0.5, blocks 0-1, conditions SR50 and SR100."""
    global RT, CURVS, NB, OLD, NEW
    QUICK[0] = True
    RT = {"1.05/0.50": REGIMES["1.05/0.50"]}
    CURVS, NB, OLD, NEW = (0.5,), 2, ("SR50",), ("SR100",)


def _pool(jobs):
    """Worker pool; spawned workers do not inherit the --quick setting, so each repeats it."""
    return Pool(jobs, initializer=set_quick if QUICK[0] else None)


def cell_file(cond, tag, c, b):
    d = CURV if cond == "base" else ROB / cond
    return d / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"


def make_cell(cond, tag, c, b, out_dir=None):
    """The generator of table5_robustness.make_cell for a shared offset of any standard deviation (check: reproduces SR50)."""
    from regime_grid import read_at, width_quantiles, calibration, ann_params
    from annotators import draw
    from phantom import render
    f = (out_dir or ROB / cond) / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"
    if f.exists():
        return f
    wq = width_quantiles()
    cal = calibration()
    mA, mB = (float(x) for x in tag.replace("_mA", "").split("_mB"))
    cal = dict(cal, mA=mA, mB=mB)
    bias = (lambda cc: (lambda w: 0.3 + cc * ((w - 6.0) / 6.0) ** 2))(c)
    pool, drawn = [], []
    for s in range(SEED0 + 24 * b, SEED0 + 24 * (b + 1)):
        ph = render(s, wq=wq)
        rng = np.random.default_rng(s)
        rng_shared = np.random.default_rng(s + 1_000_000)
        sh = {v["id"]: float(rng_shared.normal(0, SD[cond])) for v in ph["vessels"]}
        drawn += list(sh.values())
        pA, pB = ann_params(cal, "A"), ann_params(cal, "B")
        pS = dict(g=0.0, c=0.0, tau=0.15, sig=0.1, ell=20.0, p0=0.4, w50=1.9, bias_fn=bias)
        pA["shared"], pB["shared"] = sh, sh
        if cond == "SA50":
            pS["shared"] = sh
        A, Bm = draw(ph, pA, rng), draw(ph, pB, rng)
        S = draw(ph, pS, rng)
        r = read_at((A.astype(int) + Bm + S) >= 2, {"A": A, "B": Bm, "S": S}, ph)
        r["img"] = np.full(len(r["W"]), s - SEED0 - 24 * b)
        pool.append(r)
    px = {k: np.concatenate([p[k] for p in pool]) for k in pool[0]}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part.npz")
    np.savez_compressed(tmp, target=target(px), **px)
    tmp.rename(f)
    (f.parent / (f.stem + ".offsets.json")).write_text(json.dumps({"n": len(drawn), "sd": float(np.std(drawn, ddof=1))}))
    return f


def check():
    tag = RT["0.93/0.66"] if "0.93/0.66" in RT else next(iter(RT.values()))
    ref_file = ROB / "SR50" / f"s{SEED0}{tag}_c+0.5_b0.npz"
    if not ref_file.exists():
        sys.exit(f"{ref_file} not found. Run first: python experiments/table5_robustness.py cells" + (" --quick" if QUICK[0] else ""))
    f = make_cell("SR50", tag, 0.5, 0, OUT / "check_SR50")
    ref, got = np.load(ref_file), np.load(f)
    d = max(float(np.nanmax(np.abs(ref[k].astype(float) - got[k].astype(float)))) if len(ref[k]) else 0.0 for k in ref.files)
    same = all(len(ref[k]) == len(got[k]) for k in ref.files)
    print(f"CHECK {'OK' if same and d == 0 else 'FAIL'}: the generator reproduces the SR50 cell {f.name} of table5_robustness.py: same lengths {same}, max |diff| {d:.2e}")
    return same and d == 0


def _fit_job(a):
    """Model states and curves of one cell. Condition cells -> <cache>/shared_error/<cond>_<stem>.npz; an unperturbed
    cell without a state -> <cache>/fits/<stem>.npz by table2_model_fits.fit_cell."""
    cond, f = a
    if cond == "base":
        MF.fit_cell(f)
        return
    out = OUT / f"{cond}_{f.stem}.npz"
    if out.exists():
        return
    px, _, _ = SC.load(f)
    res = MF.fit_px(px)
    stem = f"rob_{cond}_{f.stem}"
    cur30 = E.on_grid(res["nu30_g"], res["nu30_a_S"])
    f30 = EST / f"{stem}__mem2_30.npy"
    if f30.exists():
        res["repro_mem2_30"] = np.array(np.max(np.abs(cur30 - np.load(f30))))
    else:
        np.save(f30, cur30)
    for est in ("ti", "gs_mem2_30"):                  # the combination reads the cached near-Gaussian curve
        fe = EST / f"{stem}__{est}.npy"
        if not fe.exists():
            q = dict(px, _stem=stem)
            np.save(fe, np.asarray(getattr(E, est)(q), float))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, **res)
    tmp.rename(out)


def cond_cells(conds):
    return [(cd, cell_file(cd, tag, c, b)) for cd in conds for tag in RT.values() for c in CURVS for b in range(NB)]


def fit(conds, jobs):
    fl = [(cd, f) for cd, f in cond_cells(conds) if not (OUT / f"{cd}_{f.stem}.npz").exists()]
    fl += [(cd, f) for cd, f in cond_cells(("base",)) if not (FITS / f"{f.stem}.npz").exists()]
    q = " --quick" if QUICK[0] else ""
    for cd, f in fl:
        if not f.exists():
            sys.exit(f"cell missing: {f}. " + (f"Run first: python experiments/table5_shared_error.py cells{q}" if cd in ("SR100", "SR150") else
                     f"Run first: python experiments/table5_robustness.py cells{q}" if cd != "base" else "Make it with sizebias/phantom/cells.py (README.md)"))
        if cd == "base" and not (EST / f"{f.stem}__mem2_30.npy").exists():
            sys.exit(f"cached curves of {f.stem} missing. Run first: python experiments/table1_phantom_accuracy.py{q}")
    with _pool(jobs) as p:
        for i, _ in enumerate(p.imap_unordered(_fit_job, fl, chunksize=1), 1):
            if i % 20 == 0 or i == len(fl):
                print(f"fit {i}/{len(fl)}", flush=True)


def _cell_job(a):
    return make_cell(*a)


def cells(jobs):
    fl = [(cd, tag, c, b) for cd in NEW for tag in RT.values() for c in CURVS for b in range(NB)]
    with _pool(jobs) as p:
        for i, _ in enumerate(p.imap_unordered(_cell_job, fl), 1):
            if i % 20 == 0 or i == len(fl):
                print(f"cells {i}/{len(fl)}", flush=True)


# ------------------------------------------------------------------------------------------------- scores
def bin12(d, x):
    k = NT.qbins(x, 12)
    n = np.bincount(k, None, 12)
    return np.interp(GRID, np.bincount(k, x, 12) / n, np.bincount(k, d, 12) / n)


def cell_scores(cond, tag, c, b):
    f = cell_file(cond, tag, c, b)
    px = NT.cell_points(f)
    if cond == "base":
        z = np.load(FITS / f"{f.stem}.npz")
        stem = f.stem
    else:
        z = np.load(OUT / f"{cond}_{f.stem}.npz")
        stem = f"rob_{cond}_{f.stem}"
    tA = NT.truth_curves(*NT.points(px, "A"), 30)
    tV = NT.truth_curves(*NT.points(px, "avg"), 30)
    sA, sV = NT.support(px, "A"), NT.support(px, "avg")
    _, tg, sup = SC.load(f, pop=True, same_seed=True)
    if np.max(np.abs(tg["A"] - tA["mean"])) > 1e-9 or not np.array_equal(sup, sA):
        sys.exit(f"CHECK FAIL: truth or supported range by the two code paths differ in {f.name}")
    tri = px["oA"] & px["oB"] & px["oS"]
    mean = 0.5 * (px["A"] + px["B"])
    cur30 = NT.on_grid(z["nu30_g"], z["nu30_a_S"])
    if np.max(np.abs(cur30 - np.load(EST / f"{stem}__mem2_30.npy"))) > 1e-9:
        sys.exit(f"CHECK FAIL: stored near-Gaussian state differs from the cached curve in {stem}")
    return {"ti_A": NT.rmse(np.load(EST / f"{stem}__ti.npy"), tA["mean"], sA),
            "gs_A": NT.rmse(np.load(EST / f"{stem}__gs_mem2_30.npy"), tA["mean"], sA),
            "nu30_A": NT.rmse(cur30, tA["mean"], sA),
            "ti_pop": NT.rmse(np.load(EST / f"{stem}__ti.npy"), tg["Apop"], sA),
            "gs_pop": NT.rmse(np.load(EST / f"{stem}__gs_mem2_30.npy"), tg["Apop"], sA),
            "nu4_A": NT.rmse(NT.on_grid(z["nu4_g"], z["nu4_a_S"]), tA["rob"], sA),
            "nu30_avg": NT.rmse(NT.avg_curve(z["nu30_g"], z["nu30_a_S"], z["nu30_a_B"]), tV["mean"], sV),
            "nu4_avg": NT.rmse(NT.avg_curve(z["nu4_g"], z["nu4_a_S"], z["nu4_a_B"]), tV["rob"], sV),
            "cpmean_avg": NT.rmse(bin12((px["S"] - mean)[tri], mean[tri]), tV["mean"], sV),
            "iters": [int(z["nu4_iters"]), int(z["nu30_iters"])]}


def block_scores(a):
    cond, tag, b = a
    sc = [cell_scores(cond, tag, c, b) for c in CURVS]
    out = {k: float(np.mean([s[k] for s in sc])) for k in KEYS}
    out["cap"] = int(sum(i >= CAP for s in sc for i in s["iters"]))
    return a, out


def summary(jobs):
    q = "_quick" if QUICK[0] else ""
    need = {"robustness": "table5_robustness.py summary", "gross_errors": "text_gross_errors.py"}
    J = {}
    for nm, cmd in need.items():
        f = paths.RESULTS / f"{nm}{q}.json"
        if not f.exists():
            sys.exit(f"{f} not found. Run first: python experiments/{cmd}" + (" --quick" if q else ""))
        J[nm] = json.loads(f.read_text())
    ref, noise = J["robustness"]["conditions"], J["gross_errors"]["regimes"]
    idx = np.random.default_rng(0).integers(0, NB, (NBOOT, NB))
    conds = [c for c in OLD + NEW if all((OUT / f"{c}_{f.stem}.npz").exists() for _, f in cond_cells((c,)))]
    miss = [f.stem for _, f in cond_cells(("base",)) if not (FITS / f"{f.stem}.npz").exists()]
    if miss or not conds:
        sys.exit("model fits missing. Run first: python experiments/table5_shared_error.py fit" + (" --quick" if q else ""))
    res = {"conditions": {}, "shared_sd_px": {c: SD[c] for c in conds},
           "ratio_to_reader_noise_sd": {c: {r: SD[c] / noise[r]["robust_sd_mean_AB"] for r in RT} for c in conds}}
    lines, worst = [], 0.0
    with _pool(jobs) as p:
        BS = dict(p.map(block_scores, [(cd, tag, b) for cd in ["base"] + conds for tag in RT.values() for b in range(NB)], chunksize=1))
    base = {r: [BS[("base", tag, b)] for b in range(NB)] for r, tag in RT.items()}

    def A(sc, k):
        return np.array([s[k] for s in sc])

    for cond in ["base"] + conds:
        rr = {}
        for r, tag in RT.items():
            sc = base[r] if cond == "base" else [BS[(cond, tag, b)] for b in range(NB)]
            e = {"rmse": {k: float(A(sc, k).mean()) for k in KEYS}, "fits_at_iteration_limit": int(sum(s["cap"] for s in sc))}
            adv = A(sc, "cpmean_avg") - A(sc, "nu30_avg")
            e["cpmean_minus_nu30_avg"] = {"mean": float(adv.mean()), "ci95": interval(adv, idx)}
            adv_rob = A(sc, "cpmean_avg") - A(sc, "nu4_avg")
            e["cpmean_minus_nu4_avg"] = {"mean": float(adv_rob.mean())}
            g = A(sc, "ti_A") - A(sc, "gs_A")
            e["gain_gs"] = {"mean": float(g.mean()), "ci95": interval(g, idx), "rel": float(g.mean() / A(sc, "ti_A").mean())}
            gp = A(sc, "ti_pop") - A(sc, "gs_pop")
            e["gain_gs_pop"] = {"mean": float(gp.mean()), "ci95": interval(gp, idx), "rel": float(gp.mean() / A(sc, "ti_pop").mean())}
            if cond == "base" or cond in OLD:        # check: gains under both targets against table5_robustness.py
                for t_, e_ in (("A", e["gain_gs"]), ("Apop", e["gain_gs_pop"])):
                    worst = max(worst, abs(e_["mean"] - ref[cond][r][t_]["gain"]), abs(e_["rel"] - ref[cond][r][t_]["rel"]))
            if cond != "base":
                e["delta"] = {}
                for k in KEYS:
                    d = A(sc, k) - A(base[r], k)
                    e["delta"][k] = {"mean": float(d.mean()), "ci95": interval(d, idx)}
                if cond in OLD:                       # check: the two binned estimators against table5_robustness.py
                    for k, kb in (("ti_A", "delta_vs_base_ti"), ("gs_A", "delta_vs_base_gs_mem2_30")):
                        worst = max(worst, abs(e["delta"][k]["mean"] - ref[cond][r][kb]["mean"]),
                                    *(abs(x - y) for x, y in zip(e["delta"][k]["ci95"], ref[cond][r][kb]["ci95"])))
                lines.append(f"{cond:>6} {r:>10}: change in RMSE (px) " + "  ".join(
                    f"{k} {e['delta'][k]['mean']:+.3f} [{e['delta'][k]['ci95'][0]:+.3f}, {e['delta'][k]['ci95'][1]:+.3f}]" for k in KEYS))
            lines.append(f"{cond:>6} {r:>10}: RMSE " + " ".join(f"{k} {e['rmse'][k]:.3f}" for k in KEYS) +
                         f"; binning on the mean minus near-Gaussian model {e['cpmean_minus_nu30_avg']['mean']:+.3f} "
                         f"[{e['cpmean_minus_nu30_avg']['ci95'][0]:+.3f}, {e['cpmean_minus_nu30_avg']['ci95'][1]:+.3f}]; "
                         f"minus robust model {e['cpmean_minus_nu4_avg']['mean']:+.3f}; fits at the iteration limit {e['fits_at_iteration_limit']}")
            rr[r] = e
        res["conditions"][cond] = rr
    for c in NEW:
        if c in conds:
            sds = [json.loads((ROB / c / (f.stem + ".offsets.json")).read_text())["sd"] for _, f in cond_cells((c,))]
            res.setdefault("drawn_offset_sd", {})[c] = [float(min(sds)), float(max(sds))]
            lines.append(f"{c}: standard deviation of the drawn offsets per cell {min(sds):.3f} to {max(sds):.3f} px (nominal {SD[c]})")
    res["check_robustness_max_abs_diff"] = worst
    lines.append(f"CHECK {'OK' if worst <= 1e-12 else 'FAIL'}: changes of the instrumental estimator and the combination equal those of table5_robustness.py, max |diff| {worst:.1e}")
    rep = [float(np.load(OUT / f"{c}_{f.stem}.npz")["repro_mem2_30"]) for c in conds if c in OLD for _, f in cond_cells((c,))]
    if rep:
        res["check_refit_nu30_max_abs_diff"] = max(rep)
        lines.append(f"CHECK {'OK' if max(rep) <= 1e-9 else 'FAIL'}: refitted near-Gaussian curves equal the cached curves of table5_robustness.py in {len(rep)} cells, max |diff| {max(rep):.1e} px")
    paths.results_file(f"shared_error{q}.json").write_text(json.dumps(res, indent=1))
    paths.results_file(f"shared_error{q}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if worst > 1e-12 or (rep and max(rep) > 1e-9):
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cells", "fit", "summary"])
    ap.add_argument("--conds", default=None, help="conditions of fit, comma-separated (default: all)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, blocks 0-1, conditions SR50 and SR100")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    {"fit": lambda: fit(tuple(a.conds.split(",")) if a.conds else OLD + NEW, a.jobs), "cells": lambda: cells(a.jobs), "summary": lambda: summary(a.jobs)}[a.cmd]()


if __name__ == "__main__":
    main()
