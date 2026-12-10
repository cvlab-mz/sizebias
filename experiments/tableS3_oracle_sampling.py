"""Oracle-sampling phantom arm, unperturbed and with a biased anchor.

Sampling rules: maj = core pixels of the majority mask of A, B and S; orc = core pixels of the true mask, widths read
along the true mask's normals (regime_grid.read_at with the true mask as sampling mask).
Conditions: base; AB (anchor reads 1.10 w + 0.3 px); AB2 (anchor reads 1.25 w + 0.3 px).
Cells: seeds 2000, blocks 0-9, curvatures -1.0, +0.5, +1.5, the four realistic regimes, 24 images per cell, same seeds
and random streams in every arm. maj_base = the paper-experiment cells (<cache>/curv, sizebias/phantom/cells.py), maj_AB = the
robustness cells (<cache>/robustness/AB, experiments/table5_robustness.py) when present, else made here; made here:
maj_AB2, orc_base, orc_AB, orc_AB2 (<cache>/oracle/<arm>/).
Estimators: instrumental (ti), MEM2 nu = 30, combination (gs_mem2_30), MEM2 nu = 4; anchor A.
Scores: RMSE over the supported range (5th-95th percentile of A over triple-read locations) against the mean truth on
A's scale, own sample (30 bins of the true width, "own") and population (60 bins, pooled over the other blocks of the
arm, "pop"), each width bin placed at the mean of A; nu = 4 also against the Student-t (nu = 4) location truth. Paired
block bootstrap, 10,000 draws, seed 0, per block mean over the three curvatures.
Hard stops: the generator under the majority rule reproduces the existing base cell (and the AB cell, when present)
of block 0 per regime exactly (max |diff| 0); a mask equal to the true mask, read under oracle sampling, returns the
reference reading everywhere.
Reading rule (AB, instrumental estimator, own-sample target): oracle degradation has an interval including zero or is
below 0.03 px in >= 3 of 4 regimes -> "sampling"; else oracle degradation at least half of the majority value in
>= 3 of 4 -> "scale and detection"; else "both".
  check    the two hard stops (about 4 minutes, single process)
  cells    hard stops, then the new arms
  fit      estimator curves per cell (est/ under each arm)
  summary  results/oracle_sampling.{json,txt}   (--conds base,AB on fit and summary gives a result without AB2,
           marked "partial": true)
--quick: regime 1.05/0.50, curvature -1.0, blocks 0-1 (needs the base cells of sizebias/phantom/cells.py for them).
Usage: python experiments/tableS3_oracle_sampling.py <cmd> [--jobs N] [--conds base,AB] [--quick]
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
import paths  # noqa: E402
from cells import target, CACHE as CURV  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
from tableS4_further_segmenters import truth_curve, points, pool_points, others, rm  # noqa: E402

SEED0, NB, CURVS = 2000, 10, (-1.0, 0.5, 1.5)
ORACLE, ROBUST_AB = SC.CACHE / "oracle", SC.CACHE / "robustness" / "AB"
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}
RULES, CONDS = ("maj", "orc"), ("base", "AB", "AB2")
ANCHOR = {"base": {}, "AB": {"g": 0.10, "c": 0.3}, "AB2": {"g": 0.25, "c": 0.3}}
ESTS = ("ti", "mem2_30", "gs_mem2_30", "mem2_4")
TT = ("own", "pop")
GEN = ("maj_AB", "maj_AB2", "orc_base", "orc_AB", "orc_AB2")
CHECK_C = [0.5]
QUICK = [False]


def set_quick():
    """Smallest setting: one regime, one curvature, two blocks."""
    global RT, CURVS, NB
    RT = {"1.05/0.50": REGIMES["1.05/0.50"]}
    CURVS, NB = (-1.0,), 2
    CHECK_C[0] = -1.0
    QUICK[0] = True


def _pool(jobs):
    """Worker pool; spawned workers do not inherit the --quick setting, so each repeats it."""
    return Pool(jobs, initializer=set_quick if QUICK[0] else None)


def quad(c):
    return lambda w: 0.3 + c * ((w - 6.0) / 6.0) ** 2


def gen_cell(f, tag, b, rule, a_extra, bias_fn):
    """One cell of 24 images, made as sizebias/phantom/cells.py and experiments/table5_robustness.py make_cell (same seeds, streams).
    rule 'maj': locations from the majority mask of A, B, S. rule 'orc': locations from the true mask."""
    from regime_grid import read_at, ann_params, width_quantiles, calibration
    from annotators import draw
    from phantom import render
    if f.exists():
        return f
    wq = width_quantiles()
    cal = calibration()
    if tag:
        mA, mB = (float(x) for x in tag.replace("_mA", "").split("_mB"))
        cal = dict(cal, mA=mA, mB=mB)
    pool = []
    for s in range(SEED0 + 24 * b, SEED0 + 24 * (b + 1)):
        ph = render(s, wq=wq)
        rng = np.random.default_rng(s)
        A, Bm = draw(ph, ann_params(cal, "A", **a_extra), rng), draw(ph, ann_params(cal, "B"), rng)
        S = draw(ph, dict(g=0.0, c=0.0, tau=0.15, sig=0.1, ell=20.0, p0=0.4, w50=1.9, bias_fn=bias_fn), rng)
        C = ((A.astype(int) + Bm + S) >= 2) if rule == "maj" else ph["ref"]
        r = read_at(C, {"A": A, "B": Bm, "S": S}, ph)
        r["img"] = np.full(len(r["W"]), s - SEED0 - 24 * b)
        pool.append(r)
    px = {k: np.concatenate([p[k] for p in pool]) for k in pool[0]}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.stem + ".part.npz")
    np.savez_compressed(tmp, target=target(px), **px)
    tmp.rename(f)
    return f


def name(tag, c, b):
    return f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"


def cell(arm, tag, c, b):
    if arm == "maj_base":
        return CURV / name(tag, c, b)
    if arm == "maj_AB" and (ROBUST_AB / name(tag, c, b)).exists():
        return ROBUST_AB / name(tag, c, b)
    return ORACLE / arm / name(tag, c, b)


def curve_file(arm, f, est):
    if est != "mem2_4" and arm == "maj_base":
        return SC.CACHE / "est" / f"{f.stem}__{est}.npy"
    return ORACLE / arm / "est" / f"{f.stem}__{est}.npy"


def _gen_job(a):
    arm, tag, c, b = a
    rule, cond = arm.split("_")
    return gen_cell(cell(arm, tag, c, b), tag, b, rule, ANCHOR[cond], quad(c))


def _same(f, g):
    ref, got = np.load(f), np.load(g)
    if set(ref.files) != set(got.files) or any(len(ref[k]) != len(got[k]) for k in ref.files):
        return np.inf
    return max(float(np.nanmax(np.abs(ref[k].astype(float) - got[k].astype(float)))) if len(ref[k]) else 0.0 for k in ref.files)


def _repro_job(a):
    cond, tag, c = a
    g = gen_cell(ORACLE / "check" / f"{cond}_{name(tag, c, 0)}", tag, 0, "maj", ANCHOR[cond], quad(c))
    return cond, tag, _same(cell(f"maj_{cond}", tag, c, 0), g)


def check(jobs=1):
    ok = True
    c = CHECK_C[0]
    miss = [name(tag, c, 0) for tag in RT.values() if not cell("maj_base", tag, c, 0).exists()]
    if miss:
        sys.exit(f"paper-experiment cells missing in {CURV}, e.g. {miss[0]}; make them with sizebias/phantom/cells.py")
    pending = [("base", tag, c) for tag in RT.values()] + [("AB", tag, c) for tag in RT.values() if (ROBUST_AB / name(tag, c, 0)).exists()]
    if len(pending) == len(RT):
        print(f"robustness AB cells not present in {ROBUST_AB}: the AB check is skipped and maj_AB is made here", flush=True)
    with _pool(jobs) as p:
        for cond, tag, d in p.imap_unordered(_repro_job, pending):
            good = d == 0
            ok &= good
            print(f"CHECK {'OK' if good else 'FAIL'}: majority rule, {cond}{tag}: remade cell against the cached cell, max |diff| {d:.2e}", flush=True)
    from regime_grid import read_at, width_quantiles
    from phantom import render
    wq = width_quantiles()
    ph = render(SEED0, wq=wq)
    r = read_at(ph["ref"], {"A": ph["ref"], "B": ph["ref"], "S": ph["ref"]}, ph)
    d = float(np.max(np.abs(r["A"] - r["op"]))) if r["oA"].all() else np.inf
    good = d == 0 and bool(r["oA"].all())
    ok &= good
    print(f"CHECK {'OK' if good else 'FAIL'}: oracle sampling, a mask equal to the true mask returns the reference reading at all "
          f"{len(r['W'])} locations (max |diff| {d:.2e}, all detected {bool(r['oA'].all())})", flush=True)
    return ok


def _fit_job(a):
    arm, tag, c, b = a
    f = cell(arm, tag, c, b)
    need = [e for e in ESTS if not curve_file(arm, f, e).exists()]
    if not need:
        return
    (ORACLE / arm / "est").mkdir(parents=True, exist_ok=True)
    px = SC.load(f)[0]
    px["_stem"] = f.stem
    E.CACHE = ORACLE / arm                          # gs_mem2_30 reads the nu = 30 curve from est/ under it
    for e in ("ti", "mem2_30", "gs_mem2_30", "mem2_4"):
        if e in need:
            out = curve_file(arm, f, e)
            tmp = out.with_name(out.stem + ".part.npy")
            np.save(tmp, np.asarray(getattr(E, e)(px), float))
            tmp.rename(out)


def _score_job(a):
    arm, tag, c, b = a
    f = cell(arm, tag, c, b)
    _, _, sup = SC.load(f)
    oth = others(f)
    own, pop = points(f, "A"), pool_points(oth, "A")
    T = {"own": truth_curve(*own, 30, "mean"), "pop": truth_curve(*pop, 60, "mean")}
    out = {}
    cur = {e: np.load(curve_file(arm, f, e)) for e in ESTS}
    for t in TT:
        for e in ESTS:
            out[(e, t)] = rm(cur[e], T[t], sup)
    out[("mem2_4_vs_rob", "own")] = rm(cur["mem2_4"], truth_curve(*own, 30, "rob"), sup)
    out[("mem2_4_vs_rob", "pop")] = rm(cur["mem2_4"], truth_curve(*pop, 60, "rob"), sup)
    return a, out


def summary(jobs, conds=CONDS):
    arms = [f"{r}_{c}" for r in RULES for c in conds]
    pending = [(arm, tag, c, b) for arm in arms for tag in RT.values() for c in CURVS for b in range(NB)]
    with _pool(jobs) as p:
        R = dict(p.imap_unordered(_score_job, pending, chunksize=2))
    idx = np.random.default_rng(0).integers(0, NB, (NBOOT, NB))
    blk = lambda arm, tag, key: np.array([np.mean([R[(arm, tag, c, b)][key] for c in CURVS]) for b in range(NB)])
    ci = lambda d: {"mean": float(d.mean()), "ci95": interval(d, idx)}
    res = {"conditions": list(conds), "partial": bool(tuple(conds) != CONDS),
           "targets": "own: own sample, pop: population; each width bin placed at the mean of A",
           "arms": {}, "delta_vs_base": {}, "selection_component": {}}
    lines = []
    for arm in arms:
        res["arms"][arm] = {}
        for r, tag in RT.items():
            e = {}
            for t in TT:
                v = {k: blk(arm, tag, (k, t)) for k in ESTS}
                e[t] = {k: float(x.mean()) for k, x in v.items()}
                g = v["ti"] - v["gs_mem2_30"]
                e[t]["gain_ti_minus_gs"] = dict(ci(g), rel=float(g.mean() / v["ti"].mean()))
                if t in ("own", "pop"):
                    e[t]["mem2_4_vs_rob"] = float(blk(arm, tag, ("mem2_4_vs_rob", t)).mean())
            res["arms"][arm][r] = e
            lines.append(f"{arm:>8} {r:>10}: " + "  ".join(
                f"{t}: ti {e[t]['ti']:.3f} mem30 {e[t]['mem2_30']:.3f} gs {e[t]['gs_mem2_30']:.3f} nu4 {e[t]['mem2_4']:.3f} gain "
                f"{e[t]['gain_ti_minus_gs']['mean']:+.3f} [{e[t]['gain_ti_minus_gs']['ci95'][0]:+.3f}, {e[t]['gain_ti_minus_gs']['ci95'][1]:+.3f}]"
                for t in ("own", "pop")) + f"  nu4 vs robust {e['own']['mem2_4_vs_rob']:.3f}")
    for cond in [c for c in conds if c != "base"]:
        res["delta_vs_base"][cond], res["selection_component"][cond] = {}, {}
        for r, tag in RT.items():
            dd, sel = {}, {}
            for t in TT:
                dd[t], sel[t] = {}, {}
                for e in ESTS:
                    d = {rule: blk(f"{rule}_{cond}", tag, (e, t)) - blk(f"{rule}_base", tag, (e, t)) for rule in RULES}
                    dd[t][e] = {rule: ci(d[rule]) for rule in RULES}
                    sel[t][e] = ci(d["maj"] - d["orc"])
            res["delta_vs_base"][cond][r], res["selection_component"][cond][r] = dd, sel
            for t in ("own", "pop"):
                x = dd[t]["ti"]
                lines.append(f"dRMSE {cond:>3} {r:>10} {t:>10} ti: maj {x['maj']['mean']:+.3f} [{x['maj']['ci95'][0]:+.3f}, {x['maj']['ci95'][1]:+.3f}]  "
                             f"orc {x['orc']['mean']:+.3f} [{x['orc']['ci95'][0]:+.3f}, {x['orc']['ci95'][1]:+.3f}]  selection "
                             f"{sel[t]['ti']['mean']:+.3f} [{sel[t]['ti']['ci95'][0]:+.3f}, {sel[t]['ti']['ci95'][1]:+.3f}]   gs: maj "
                             f"{dd[t]['gs_mem2_30']['maj']['mean']:+.3f} orc {dd[t]['gs_mem2_30']['orc']['mean']:+.3f}   mem30: maj "
                             f"{dd[t]['mem2_30']['maj']['mean']:+.3f} orc {dd[t]['mem2_30']['orc']['mean']:+.3f}   nu4: maj "
                             f"{dd[t]['mem2_4']['maj']['mean']:+.3f} orc {dd[t]['mem2_4']['orc']['mean']:+.3f}")

    def rule(cond, t):
        per = {}
        for r in RT:
            x = res["delta_vs_base"][cond][r][t]["ti"]
            o, m = x["orc"], x["maj"]
            per[r] = {"oracle_zero_or_below_0.03": bool(o["ci95"][0] <= 0 <= o["ci95"][1] or o["mean"] < 0.03),
                      "oracle_at_least_half_of_majority": bool(o["mean"] >= 0.5 * m["mean"])}
        n_samp = sum(v["oracle_zero_or_below_0.03"] for v in per.values())
        n_scl = sum(v["oracle_at_least_half_of_majority"] for v in per.values())
        out = "sampling rule" if n_samp >= 3 else (
            "scale and detection, mechanism within them not isolated" if n_scl >= 3 else "both named")
        return {"per_regime": per, "n_sampling": int(n_samp), "n_scale": int(n_scl), "outcome": out}

    if "AB" in conds:
        res["rule"] = rule("AB", "own")
        lines.append(f"RULE (AB): sampling in {res['rule']['n_sampling']} of {len(RT)}, at least half in {res['rule']['n_scale']} of {len(RT)} -> {res['rule']['outcome']}")
    if "AB2" in conds:
        res["rule_AB2_descriptive"] = rule("AB2", "own")
        lines.append(f"AB2 (descriptive): {res['rule_AB2_descriptive']['outcome']}")
    txt = "\n".join(lines)
    print(txt)
    def js(o):
        return {(" ".join(k) if isinstance(k, tuple) else k): js(v) for k, v in o.items()} if isinstance(o, dict) else o
    stem = "oracle_sampling_quick" if QUICK[0] else "oracle_sampling"
    paths.results_file(stem + ".json").write_text(json.dumps(js(res), indent=1))
    paths.results_file(stem + ".txt").write_text(txt + "\n")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cells", "fit", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--conds", default=",".join(CONDS), help="fit / summary: subset of conditions, e.g. base,AB")
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature -1.0, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    conds = tuple(a.conds.split(","))
    grid = [(tag, c, b) for tag in RT.values() for c in CURVS for b in range(NB)]
    if a.cmd == "check":
        sys.exit(0 if check(1) else 1)
    if a.cmd == "cells":
        if not check(a.jobs):
            sys.exit("HARD STOP: reproduction failed")
        pending = [(arm, *g) for arm in GEN for g in grid]
        with _pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(_gen_job, pending), 1):
                if i % 20 == 0:
                    print(f"cells {i}/{len(pending)}", flush=True)
        print("cells done", flush=True)
    elif a.cmd == "fit":
        pending = [(arm, *g) for arm in [f"{r}_{c}" for r in RULES for c in conds] for g in grid]
        with _pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(_fit_job, pending, chunksize=1), 1):
                if i % 20 == 0:
                    print(f"fit {i}/{len(pending)}", flush=True)
        print("fit done", flush=True)
    else:
        ok = summary(a.jobs, conds)
        print("summary done" + (" (partial, without AB2)" if conds != CONDS else ""), flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
