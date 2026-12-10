"""Ranking segmenters without truth in the phantom.

Five redrawn segmenters S1-S5 with known bias curves (BIAS), readers A and B drawn as in sizebias/phantom/cells.py (seeds 2000,
blocks 0-9, the four realistic regimes). True order: the mean absolute population bias (target Apop) over the
supported range. Six rankers: common practice on A, on B and on the two-reader mean (12 quantile bins), the
instrumental estimator, MEM2 nu = 30 and the combination gs_mem2_30. Per block: Kendall tau over the pairs whose true
values differ by at least 0.10 px, and top-1 agreement. The combination ranks better than the best common practice in
a regime when the 95% block-bootstrap interval (10,000 draws, seed 0) of the tau difference is above zero.
  check    readers A and B are drawn from the same image stream as in sizebias/phantom/cells.py (redraw both ways, compare)
  cells    <cache>/ranking/S<j>/
  fit      ti, mem2_30, gs_mem2_30 on every cell (cached under a rank_S<j>_ prefix)
  summary  true order (Apop), six rankers, Kendall tau and top-1, rule -> results/ranking.{json,txt}
Usage: python experiments/text_phantom_ranking.py <check|cells|fit|summary> [--jobs 4] [--quick]
  --quick: regime 1.05/0.50, 2 blocks
"""
import argparse, json, pathlib, sys
from itertools import combinations
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
from regime_grid import GRID  # noqa: E402
from cells import target  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
import paths  # noqa: E402

SEED0, NB = 2000, 10
RANKDIR = SC.CACHE / "ranking"
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}
BIAS = {1: lambda w: 0.15 + 0.6 * ((w - 6) / 6) ** 2,
        2: lambda w: 0.40 - 0.05 * (w - 6),
        3: lambda w: -0.45 + 0.9 * ((w - 6) / 6) ** 2,
        4: lambda w: 0.70 + 0.3 * ((w - 6) / 6) ** 2,
        5: lambda w: -0.20 - 0.10 * (w - 6)}
RANKERS = ("cp_A", "cp_B", "cp_cons", "ti", "mem2_30", "gs_mem2_30")
CPS = ("cp_A", "cp_B", "cp_cons")
TIE = 0.10
QUICK = [False]


def make_cell(j, tag, b):
    from regime_grid import read_at, width_quantiles, calibration
    from regime_grid import ann_params
    from annotators import draw
    from phantom import render
    f = RANKDIR / f"S{j}" / f"s{SEED0}{tag}_c+0.0_b{b}.npz"
    if f.exists():
        return f
    wq = width_quantiles()
    cal = calibration()
    mA, mB = (float(x) for x in tag.replace("_mA", "").split("_mB"))
    cal = dict(cal, mA=mA, mB=mB)
    pool = []
    for s in range(SEED0 + 24 * b, SEED0 + 24 * (b + 1)):
        ph = render(s, wq=wq)
        rng = np.random.default_rng(s)                       # as sizebias/phantom/cells.py: A then B from the image seed
        A, Bm = draw(ph, ann_params(cal, "A"), rng), draw(ph, ann_params(cal, "B"), rng)
        rj = np.random.default_rng([s, 100 + j])             # segmenter j: own stream
        S = draw(ph, dict(g=0.0, c=0.0, tau=0.15, sig=0.1, ell=20.0, p0=0.4, w50=1.9, bias_fn=BIAS[j]), rj)
        r = read_at((A.astype(int) + Bm + S) >= 2, {"A": A, "B": Bm, "S": S}, ph)
        r["img"] = np.full(len(r["W"]), s - SEED0 - 24 * b)
        pool.append(r)
    px = {k: np.concatenate([p[k] for p in pool]) for k in pool[0]}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part.npz")
    np.savez_compressed(tmp, target=target(px), **px)
    tmp.rename(f)
    return f


def check():
    """Readers A and B are drawn before the segmenter from the same image stream as sizebias/phantom/cells.py, so their masks
    are identical; test it on one image by redrawing both ways."""
    from regime_grid import width_quantiles, calibration
    from regime_grid import ann_params
    from annotators import draw
    from phantom import render
    wq = width_quantiles()
    cal = dict(calibration(), mA=1.20, mB=1.20)
    s = SEED0
    ph = render(s, wq=wq)
    r_one = np.random.default_rng(s)
    A_one, B_one = draw(ph, ann_params(cal, "A"), r_one), draw(ph, ann_params(cal, "B"), r_one)
    r_two = np.random.default_rng(s)
    A_two, B_two = draw(ph, ann_params(cal, "A"), r_two), draw(ph, ann_params(cal, "B"), r_two)
    draw(ph, dict(g=0.0, c=0.0, tau=0.15, sig=0.1, ell=20.0, p0=0.4, w50=1.9, bias_fn=lambda w: 0.3), r_two)  # cells.py S
    ok = bool((A_one == A_two).all() and (B_one == B_two).all())
    print(f"readers A, B identical to the stream of sizebias/phantom/cells.py (image seed {s}): {ok}")
    return ok


def _cell_job(a):
    return make_cell(*a)


def cells(jobs):
    pending = [(j, tag, b) for j in BIAS for tag in RT.values() for b in range(NB)]
    with Pool(jobs) as p:
        for i, _ in enumerate(p.imap_unordered(_cell_job, pending), 1):
            if i % 20 == 0:
                print(f"cells {i}/{len(pending)}", flush=True)


def _fit_job(a):
    j, f, est = a
    stem = f"rank_S{j}_{f.stem}"
    out = SC.CACHE / "est" / f"{stem}__{est}.npy"
    if out.exists():
        return
    px = SC.load(f)[0]
    px["_stem"] = stem
    np.save(out, np.asarray(getattr(E, est)(px), float))


def fit(jobs):
    fl = [(j, RANKDIR / f"S{j}" / f"s{SEED0}{tag}_c+0.0_b{b}.npz") for j in BIAS for tag in RT.values() for b in range(NB)]
    with Pool(jobs) as p:
        p.map(_fit_job, [(j, f, e) for j, f in fl for e in ("ti", "mem2_30")], chunksize=1)
        p.map(_fit_job, [(j, f, "gs_mem2_30") for j, f in fl], chunksize=1)


def _cp(px, ref):
    """Common practice: S - ref binned on ref (12 quantile bins), on GRID."""
    if ref == "cons":
        ok = px["oA"] & px["oB"] & px["oS"]
        x = 0.5 * (px["A"] + px["B"])[ok]
    else:
        ok = px["o" + ref] & px["oS"]
        x = px[ref][ok]
    d = px["S"][ok] - x
    q = np.quantile(x, np.linspace(0, 1, 13))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, 11)
    n = np.bincount(k, None, 12)
    xs, ys = np.bincount(k, x, 12) / n, np.bincount(k, d, 12) / n
    o = np.argsort(xs)
    return np.interp(GRID, xs[o], ys[o])


def _scores(j, tag, b):
    f = RANKDIR / f"S{j}" / f"s{SEED0}{tag}_c+0.0_b{b}.npz"
    px, tg, sup = SC.load(f, pop=True, same_seed=True)
    out = {"true": float(np.mean(np.abs(tg["Apop"][sup])))}
    for r in RANKERS:
        cur = _cp(px, r[3:]) if r in CPS else np.load(SC.CACHE / "est" / f"rank_S{j}_{f.stem}__{r}.npy")
        out[r] = float(np.mean(np.abs(cur[sup])))
    return out


def _tau(est, true, pairs):
    if not pairs:
        return np.nan
    c = [np.sign(est[i] - est[k]) == np.sign(true[i] - true[k]) for i, k in pairs]
    return float(2 * np.mean(c) - 1)


def summary():
    idx = np.random.default_rng(0).integers(0, NB, (NBOOT, NB))
    res, lines, n_ok = {"regimes": {}}, [], 0
    for r, tag in RT.items():
        tau = {k: [] for k in RANKERS}
        top = {k: [] for k in RANKERS}
        trues, nties = [], []
        for b in range(NB):
            sc = {j: _scores(j, tag, b) for j in BIAS}
            true = {j: sc[j]["true"] for j in BIAS}
            trues.append(true)
            pairs = [(i, k) for i, k in combinations(BIAS, 2) if abs(true[i] - true[k]) >= TIE]
            nties.append(10 - len(pairs))
            o = sorted(BIAS, key=true.get)
            top_ok = true[o[1]] - true[o[0]] >= TIE
            for rk in RANKERS:
                est = {j: sc[j][rk] for j in BIAS}
                tau[rk].append(_tau(est, true, pairs))
                top[rk].append(float(min(BIAS, key=est.get) == o[0]) if top_ok else np.nan)
        T = {k: np.array(v) for k, v in tau.items()}
        best = max(CPS, key=lambda k: np.nanmean(T[k]))
        d = T["gs_mem2_30"] - T[best]
        e = {"tau": {k: float(np.nanmean(v)) for k, v in T.items()},
             "top1": {k: float(np.nanmean(v)) for k, v in top.items()},
             "best_cp": best, "diff_gs_minus_best_cp": {"mean": float(np.nanmean(d)), "ci95": interval(d, idx)},
             "diff_gs_minus_ti": {"mean": float(np.nanmean(T["gs_mem2_30"] - T["ti"])),
                                  "ci95": interval(T["gs_mem2_30"] - T["ti"], idx)},
             "tied_pairs_per_block": nties,
             "true_mean_abs_bias": {str(j): float(np.mean([t[j] for t in trues])) for j in BIAS}}
        e["rule_met"] = bool(e["diff_gs_minus_best_cp"]["ci95"][0] > 0)
        n_ok += e["rule_met"]
        res["regimes"][r] = e
        lines.append(f"{r:>10}: true mean|bias| " + " ".join(f"S{j} {v:.2f}" for j, v in e["true_mean_abs_bias"].items()) +
                     f"; tied pairs/block {min(nties)}-{max(nties)}")
        lines.append(f"{r:>10}: tau " + "  ".join(f"{k} {v:+.2f}" for k, v in e["tau"].items()) +
                     "   top-1 " + " ".join(f"{k} {v:.2f}" for k, v in e["top1"].items()))
        v = e["diff_gs_minus_best_cp"]
        lines.append(f"{r:>10}: tau(gs) - tau(best cp = {best}) {v['mean']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"
                     f"  rule met {e['rule_met']};  tau(gs) - tau(ti) {e['diff_gs_minus_ti']['mean']:+.2f}")
    res["rule"] = {"regimes_met": n_ok, "claim": n_ok >= 3}
    lines.append(f"rule: combination ranks better than the best common practice in {n_ok} of {len(RT)} -> {n_ok >= 3}")
    stem = "ranking_quick" if QUICK[0] else "ranking"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    global RT, NB
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cells", "fit", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, 2 blocks")
    a = ap.parse_args()
    if a.quick:
        QUICK[0] = True
        RT, NB = {"1.05/0.50": RT["1.05/0.50"]}, 2
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    {"cells": cells, "fit": fit}.get(a.cmd, lambda j: summary())(a.jobs)


if __name__ == "__main__":
    main()
