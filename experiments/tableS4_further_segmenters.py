"""Phantom arm with computed (image-driven) segmenters: curves scored against known truth, and diagnostics.

Inputs: the cells of experiments/tableS4_computed_segmenters.py (seeds 2000, blocks 0-9, the four realistic regimes;
segmenters thr08, thr12, frangi; one cell per segmenter, regime and block, 24 images each) in
<cache>/imgseg/<seg>/. GRID 2-14 px (50 points); latent grid 0.5-25 px.
Per cell (fit): instrumental estimator (ti), MEM2 nu = 30 and nu = 4 with anchor A (fitted states kept),
combination (gs_mem2_30), binned on A (12 bins), binned on the two-reader mean (12 bins), and two mean-based
comparators (S - A binned on (S + A)/2 and on (A + B)/2, each bin placed at its mean of A).
Truths: mean and Student-t (nu = 4) location, on A's scale and on the reader-average scale, own sample (30 bins of the
true width) and population (60 bins pooled over the other blocks); each width bin is placed at the functional of the
reference reading.
Scoring: RMSE over the supported range (5th-95th percentile of A, or of (A + B)/2, over triple-read locations);
paired block bootstrap, 10,000 draws, seed 0.
Check: the mean truth on A's scale equals the targets of sizebias/phantom/score_cells.py (own sample and population).
Reading rule: binned on the mean minus the nu = 30 model on the average scale (own-sample target) has a 95%
interval above zero in at least 3 of 4 regimes for every segmenter -> binning on the two-reader mean is worse than the
model for the computed segmenters too; otherwise for the redrawn segmenters only.
Diagnostics: (a) non-increasing steps of the population E[Y_S | W] > 5% of steps, (b) EM iteration-limit hits
> 20% of cells, (c) projection RMSE of the truth on the spline basis > 0.10 px, (d) detection RMSE above twice that of
the threshold segmenters, (e) boundary error of the nu = 30 model (outer against inner tenths of the supported range).
  check    make the first block's cells, print their array digests and check the truth code
  cells    make the cells (experiments/tableS4_computed_segmenters.py make_block)
  fit      per-cell curves and fitted states -> <cache>/imgseg/<seg>/fits/<stem>.npz
  summary  results/further_segmenters.{json,txt}
--quick: regime 1.05/0.50, blocks 0-1 (three segmenters).
Usage: python experiments/tableS4_further_segmenters.py <cmd> [--jobs N] [--quick]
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
from regime_grid import GRID  # noqa: E402
from mem_model import MEM2, bspline_basis  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
from tloc import tloc  # noqa: E402

SEED0, NB = 2000, 10
SEGS = ("thr08", "thr12", "frangi")
IMGSEG = SC.CACHE / "imgseg"
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}
CAP = 300
QUICK = [False]


def set_quick():
    """Smallest setting: one regime, two blocks."""
    global RT, NB
    RT = {"1.05/0.50": REGIMES["1.05/0.50"]}
    NB = 2
    QUICK[0] = True


def _pool(jobs):
    """Worker pool; spawned workers do not inherit the --quick setting, so each repeats it."""
    return Pool(jobs, initializer=set_quick if QUICK[0] else None)


# shared helpers (also used by experiments/tableS3_oracle_sampling.py and experiments/tableS4_bias_shapes.py)
def qbins(x, nq):
    q = np.quantile(x, np.linspace(0, 1, nq + 1))
    return np.clip(np.searchsorted(q, x, side="right") - 1, 0, nq - 1)


def binplace(d, v, x, nb=12):
    """Mean of d in nb quantile bins of v, each bin placed at its mean of x; curve on GRID."""
    k = qbins(v, nb)
    n = np.bincount(k, None, nb)
    return SC.on_grid(np.bincount(k, x, nb) / n, np.bincount(k, d, nb) / n)


def _T(y, kind):
    return float(np.mean(y)) if kind == "mean" else tloc(y)[0]


def truth_curve(W, YS, YA, YB, nq, kind):
    """Truth curve on GRID from pooled points. YB None: A's scale, T(Y_S) - T(Y_A) at T(Y_A). Else the reader-average
    scale, T(Y_S) - (T(Y_A) + T(Y_B))/2 at (T(Y_A) + T(Y_B))/2. Bins: nq quantile bins of the true width W."""
    k = qbins(W, nq)
    x, y = np.empty(nq), np.empty(nq)
    for j in range(nq):
        m = k == j
        ts, ta = _T(YS[m], kind), _T(YA[m], kind)
        ref = ta if YB is None else 0.5 * (ta + _T(YB[m], kind))
        x[j], y[j] = ref, ts - ref
    return SC.on_grid(x, y)


def points(f, scale):
    z = np.load(f)
    oA, oB, oS = (z[k].astype(bool) for k in ("oA", "oB", "oS"))
    ok = (oS & oA) if scale == "A" else (oS & oA & oB)
    return z["W"][ok], z["S"][ok], z["A"][ok], (None if scale == "A" else z["B"][ok])


def pool_points(files, scale):
    P = [points(g, scale) for g in files]
    return tuple(None if P[0][i] is None else np.concatenate([p[i] for p in P]) for i in range(4))


def others(f):
    """The other cached blocks of the same directory, regime, curvature and seed set (as score_cells.pop_target)."""
    key = SC._cell_key(f.stem)
    return [g for g in sorted(f.parent.glob("s*.npz")) if g != f and ".part" not in g.name
            and SC._cell_key(g.stem) == key and SC._seed(g.stem) == SC._seed(f.stem)]


def state(m):
    return {"aS": m.a["S"], "aB": m.a["B"], "sA": m.s["A"], "sB": m.s["B"], "sS": m.s["S"], "piS": m.pi["S"],
            "iters": np.array(m.iters), "ll": np.array(m.loglik)}


def avg_curve(g, aS, aB):
    x = g + aB / 2
    o = np.argsort(x)
    return np.interp(GRID, x[o], (aS - aB / 2)[o])


def fit_cell(a):
    """Curves and fitted states of one cell. root holds est/ (estimator cache of estimators.py) and fits/ (this file)."""
    f, root = a
    out = root / "fits" / f"{f.stem}.npz"
    if out.exists():
        return
    E.CACHE = root
    (root / "est").mkdir(parents=True, exist_ok=True)
    (root / "fits").mkdir(parents=True, exist_ok=True)
    px = SC.load(f)[0]
    px["_stem"] = f.stem
    Y, O = {k: px[k] for k in "ABS"}, {k: px["o" + k] for k in "ABS"}
    res = {}
    for nu, tag in ((30.0, "30"), (4.0, "4")):
        m = MEM2(nu=nu).fit(Y, O, "A")
        st = state(m)
        res.update({f"{k}{tag}": v for k, v in st.items()})
        res[f"mem{tag}_A"] = E.on_grid(m.g, m.a["S"])
        res[f"mem{tag}_avg"] = avg_curve(m.g, m.a["S"], m.a["B"])
        np.save(root / "est" / f"{f.stem}__mem2_{tag}.npy", res[f"mem{tag}_A"])     # gs_mem2_30 reads the nu = 30 curve
        res["g"] = m.g
    okA, tri = px["oA"] & px["oS"], px["oA"] & px["oB"] & px["oS"]
    mean, d = 0.5 * (px["A"] + px["B"]), px["S"] - px["A"]
    res.update(ti=E.ti(px), gs=E.gs_mem2_30(px), cp_A=binplace(d[okA], px["A"][okA], px["A"][okA]),
               cp_mean=binplace((px["S"] - mean)[tri], mean[tri], mean[tri]),
               ba=binplace(d[okA], 0.5 * (px["S"] + px["A"])[okA], px["A"][okA]),
               mb=binplace(d[tri], mean[tri], px["A"][tri]))
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez(tmp, **res)
    tmp.rename(out)


def rm(x, t, s):
    return float(np.sqrt(np.mean((x - t)[s] ** 2)))


A_KEYS = ("cp_A", "ti", "mem30_A", "gs", "ba", "mb")


def score_cell(f, root):
    """RMSE of every curve of a cell against the mean and the robust truths (own sample and population)."""
    px, tg, supA = SC.load(f, pop=True, same_seed=True)
    cur = dict(np.load(root / "fits" / f"{f.stem}.npz"))
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(0.5 * (px["A"] + px["B"])[tri], [0.05, 0.95])
    supM = (GRID >= lo) & (GRID <= hi)
    oth = others(f)
    T = {}
    for sc in ("A", "avg"):
        own, pop = points(f, sc), pool_points(oth, sc)
        for kind in ("mean", "rob"):
            T[(sc, kind, "own")] = truth_curve(*own, 30, kind)
            T[(sc, kind, "pop")] = truth_curve(*pop, 60, kind)
    chk = max(np.max(np.abs(T[("A", "mean", "own")] - tg["A"])), np.max(np.abs(T[("A", "mean", "pop")] - tg["Apop"])))
    out = {("truth_code_check", "own"): float(chk)}
    for t in ("own", "pop"):
        for k in A_KEYS:
            out[(k, t)] = rm(cur[k], T[("A", "mean", t)], supA)
        for k in ("cp_mean", "mem30_avg"):
            out[(k, t)] = rm(cur[k], T[("avg", "mean", t)], supM)
        out[("mem4_A_vs_mean", t)] = rm(cur["mem4_A"], T[("A", "mean", t)], supA)
        out[("mem4_avg_vs_mean", t)] = rm(cur["mem4_avg"], T[("avg", "mean", t)], supM)
    for t in ("own", "pop"):
        out[("mem4_A_vs_rob", t)] = rm(cur["mem4_A"], T[("A", "rob", t)], supA)
        out[("mem4_avg_vs_rob", t)] = rm(cur["mem4_avg"], T[("avg", "rob", t)], supM)
        out[("mem30_A_vs_rob", t)] = rm(cur["mem30_A"], T[("A", "rob", t)], supA)
    tgA, tgApop = T[("A", "mean", "own")], T[("A", "mean", "pop")]
    out[("bias_range", "own")] = float(np.ptp(tgA[supA]))
    out[("iters30", "own")], out[("iters4", "own")] = float(cur["iters30"]), float(cur["iters4"])
    # (e) boundary: nu = 30 model, outer tenths of the supported grid against the inner eight tenths (population target)
    g = GRID[supA]
    e1, e2 = g[0] + 0.1 * (g[-1] - g[0]), g[0] + 0.9 * (g[-1] - g[0])
    outer = supA & ((GRID < e1) | (GRID > e2))
    inner = supA & ~outer
    out[("edge_outer", "own")] = rm(cur["mem30_A"], tgApop, outer) if outer.any() else np.nan
    out[("edge_inner", "own")] = rm(cur["mem30_A"], tgApop, inner)
    # (d) fitted detection curve of S against the observed detection share by true width
    k = qbins(px["W"], 30)
    oA, oS = px["oA"], px["oS"]
    xs = np.array([np.mean(px["A"][(k == j) & oA]) if ((k == j) & oA).any() else np.nan for j in range(30)])
    sh = np.array([oS[k == j].mean() for j in range(30)])
    ok = np.isfinite(xs) & (xs >= GRID[supA][0]) & (xs <= GRID[supA][-1])
    out[("det_rmse", "own")] = float(np.sqrt(np.mean((np.interp(xs[ok], cur["g"], cur["piS30"]) - sh[ok]) ** 2)))
    return out


def self_check_truth(f):
    """Independent check of the truth code: the mean functional on A's scale reproduces the targets of
    sizebias/phantom/score_cells.py (own sample and population)."""
    _, tg, _ = SC.load(f, pop=True, same_seed=True)
    d = [np.max(np.abs(truth_curve(*points(f, "A"), 30, "mean") - tg["A"])),
         np.max(np.abs(truth_curve(*pool_points(others(f), "A"), 60, "mean") - tg["Apop"]))]
    return float(max(d))


def cell_file(seg, tag, b):
    return IMGSEG / seg / f"s{SEED0}{tag}_c+0.0_b{b}.npz"


def _score_job(a):
    seg, tag, b = a
    return a, score_cell(cell_file(seg, tag, b), IMGSEG / seg)


def _diag_ac(seg, tag):
    """(a) monotonicity of the population E[Y_S | W]; (c) projection of the population truth on the spline basis."""
    fl = [cell_file(seg, tag, b) for b in range(NB)]
    Z = [np.load(f) for f in fl]
    cat = lambda k: np.concatenate([z[k] for z in Z])
    W, S, A = cat("W"), cat("S"), cat("A")
    oA, oB, oS = (cat(k).astype(bool) for k in ("oA", "oB", "oS"))
    tri = oA & oB & oS
    lo, hi = np.quantile(W[tri], [0.05, 0.95])
    m = oS & (W >= lo) & (W <= hi)
    k = qbins(W[m], 60)
    es = np.bincount(k, S[m], 60) / np.bincount(k, None, 60)
    a_share = float(np.mean(np.diff(es) <= 0))
    okA = oS & oA
    truth = truth_curve(W[okA], S[okA], A[okA], None, 60, "mean")
    slo, shi = np.quantile(A[tri], [0.05, 0.95])
    sup = (GRID >= slo) & (GRID <= shi)
    glo, top = 0.5, np.quantile(A[oA], 0.995) + 2
    Bg = bspline_basis(np.clip(GRID, glo, top), glo, top, 6)
    beta = np.linalg.lstsq(Bg, truth, rcond=None)[0]
    return a_share, rm(Bg @ beta, truth, sup)


TT = ("own", "pop")
DIFFS = {"cp_minus_ti": ("cp_A", "ti"), "ti_minus_gs": ("ti", "gs"), "ti_minus_mem": ("ti", "mem30_A"),
         "cpmean_minus_modelavg": ("cp_mean", "mem30_avg"), "cpA_minus_mem": ("cp_A", "mem30_A"),
         "ba_minus_ti": ("ba", "ti"), "mb_minus_ti": ("mb", "ti"), "ba_minus_gs": ("ba", "gs"), "mb_minus_gs": ("mb", "gs")}


def block_table(sc, idx, diffs=DIFFS):
    """Per target type ("own": own-sample truth, "pop": population truth): mean RMSE of every scored curve over blocks
    and the paired block-bootstrap contrasts."""
    e = {}
    for t in TT:
        v = {k: np.array([s[(k, tt)] for s in sc]) for (k, tt) in sc[0] if tt == t and k not in ("truth_code_check", "bias_range")
             and not k.startswith(("iters", "edge", "det"))}
        e[t] = {k: float(x.mean()) for k, x in v.items()}
        for nm, (p, q) in diffs.items():
            if p in v and q in v:
                d = v[p] - v[q]
                e[t][nm] = {"mean": float(d.mean()), "ci95": interval(d, idx), "blocks_positive": int((d > 0).sum())}
    return e


def summary(jobs):
    pending = [(s, tag, b) for s in SEGS for tag in RT.values() for b in range(NB)]
    with _pool(jobs) as p:
        R = dict(p.imap_unordered(_score_job, pending, chunksize=1))
    idx = np.random.default_rng(0).integers(0, NB, (NBOOT, NB))
    res = {"targets": "own: own-sample truth, pop: population truth; each width bin placed at the functional of the "
                      "reference reading", "segmenters": {}, "diagnostics": {}}
    lines = []
    lc = max(R[a][("truth_code_check", "own")] for a in pending)
    res["truth_code_check_max"] = lc
    lines.append(f"CHECK {'OK' if lc <= 1e-12 else 'FAIL'}: mean truth on A's scale equals the score_cells targets in all {len(pending)} cells (max |diff| {lc:.2e})")
    for seg in SEGS:
        res["segmenters"][seg], dg = {}, {"a": [], "c": [], "d": [], "it30": [], "it4": [], "eo": [], "ei": []}
        for r, tag in RT.items():
            sc = [R[(seg, tag, b)] for b in range(NB)]
            e = block_table(sc, idx)
            e["target_range_px"] = float(np.mean([s[("bias_range", "own")] for s in sc]))
            it30, it4 = [s[("iters30", "own")] for s in sc], [s[("iters4", "own")] for s in sc]
            e["em"] = {"iters30_mean": float(np.mean(it30)), "iters30_max": float(np.max(it30)), "iters4_mean": float(np.mean(it4)),
                       "iters4_max": float(np.max(it4))}
            a_share, proj = _diag_ac(seg, tag)
            e["diag"] = {"a_nonincreasing_share": a_share, "c_projection_rmse": proj,
                         "d_detection_rmse": float(np.mean([s[("det_rmse", "own")] for s in sc])),
                         "e_outer_rmse": float(np.nanmean([s[("edge_outer", "own")] for s in sc])),
                         "e_inner_rmse": float(np.mean([s[("edge_inner", "own")] for s in sc]))}
            for k_, v_ in (("a", a_share), ("c", proj), ("d", e["diag"]["d_detection_rmse"]), ("eo", e["diag"]["e_outer_rmse"]),
                           ("ei", e["diag"]["e_inner_rmse"])):
                dg[k_].append(v_)
            dg["it30"] += it30
            dg["it4"] += it4
            res["segmenters"][seg][r] = e
            for t in ("own", "pop"):
                o = e[t]
                rob = (f" | nu4 vs robust: A {o['mem4_A_vs_rob']:.3f} avg {o['mem4_avg_vs_rob']:.3f}" if t == "own" else "")
                lines.append(f"{seg:7s} {r:>10} {t:>10}: cp_A {o['cp_A']:.3f} ti {o['ti']:.3f} mem30 {o['mem30_A']:.3f} gs {o['gs']:.3f} BA {o['ba']:.3f} "
                             f"meanbin@A {o['mb']:.3f} | avg: cp_mean {o['cp_mean']:.3f} mem30 {o['mem30_avg']:.3f} diff "
                             f"{o['cpmean_minus_modelavg']['mean']:+.3f} [{o['cpmean_minus_modelavg']['ci95'][0]:+.3f}, "
                             f"{o['cpmean_minus_modelavg']['ci95'][1]:+.3f}]{rob} | nu4 vs mean: A {o['mem4_A_vs_mean']:.3f} avg {o['mem4_avg_vs_mean']:.3f}")
            lines.append(f"{seg:7s} {r:>10} bias range of the truth {e['target_range_px']:.2f} px")
        res["diagnostics"][seg] = {"a_nonincreasing_share_max": float(max(dg["a"])), "c_projection_rmse_max": float(max(dg["c"])),
                                   "d_detection_rmse_mean": float(np.mean(dg["d"])),
                                   "b_cap_share_nu30": float(np.mean(np.array(dg["it30"]) >= CAP)),
                                   "b_cap_share_nu4": float(np.mean(np.array(dg["it4"]) >= CAP)),
                                   "b_iters30_mean": float(np.mean(dg["it30"])), "b_iters4_mean": float(np.mean(dg["it4"])),
                                   "e_outer_rmse_mean": float(np.mean(dg["eo"])), "e_inner_rmse_mean": float(np.mean(dg["ei"]))}
    thr_d = max(res["diagnostics"][s]["d_detection_rmse_mean"] for s in ("thr08", "thr12"))
    for seg in SEGS:
        d = res["diagnostics"][seg]
        d["candidate"] = {"a": bool(d["a_nonincreasing_share_max"] > 0.05),
                          "b": bool(max(d["b_cap_share_nu30"], d["b_cap_share_nu4"]) > 0.20),
                          "c": bool(d["c_projection_rmse_max"] > 0.10),
                          "d": bool(seg == "frangi" and d["d_detection_rmse_mean"] > 2 * thr_d)}
        lines.append(f"DIAG {seg:7s}: (a) non-increasing steps max {100 * d['a_nonincreasing_share_max']:.1f}%  (b) cap hits nu30 "
                     f"{100 * d['b_cap_share_nu30']:.0f}% nu4 {100 * d['b_cap_share_nu4']:.0f}% (mean iters {d['b_iters30_mean']:.0f}/"
                     f"{d['b_iters4_mean']:.0f})  (c) projection RMSE max {d['c_projection_rmse_max']:.3f}  (d) detection RMSE "
                     f"{d['d_detection_rmse_mean']:.3f}  (e) outer {d['e_outer_rmse_mean']:.3f} inner {d['e_inner_rmse_mean']:.3f}  "
                     f"candidates {[k for k, v in d['candidate'].items() if v]}")
    fr = res["diagnostics"]["frangi"]["candidate"]
    res["diagnostics"]["frangi_mechanism"] = [k for k, v in fr.items() if v] or "not isolated"

    def rule(t):
        per = {seg: {r: bool(res["segmenters"][seg][r][t]["cpmean_minus_modelavg"]["ci95"][0] > 0) for r in RT} for seg in SEGS}
        okseg = {seg: bool(sum(per[seg].values()) >= 3) for seg in SEGS}
        return {"per_segmenter_regime_interval_above_zero": per, "segmenter_supports": okseg, "all_segmenters": bool(all(okseg.values())),
                "outcome": "binning on the two-reader mean is worse than the model for the redrawn and the computed segmenters"
                if all(okseg.values()) else "binning on the two-reader mean is worse than the model for the redrawn segmenters only"}

    res["rule"] = rule("own")                                  # applied to the corrected scores
    lines.append(f"RULE: {res['rule']['segmenter_supports']} -> {res['rule']['outcome']}")
    lines.append(f"FRANGI MECHANISM: {res['diagnostics']['frangi_mechanism']}")
    txt = "\n".join(lines)
    print(txt)
    stem = "further_segmenters_quick" if QUICK[0] else "further_segmenters"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cells", "fit", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    import tableS4_computed_segmenters as A
    pending = [(tag, b) for tag in RT.values() for b in range(NB)]
    if a.cmd == "check":
        A.make_block(pending[0])
        ok = True
        for s in SEGS:
            f = cell_file(s, pending[0][0], 0)
            print(f"DIGEST {s}/{f.name} {A.digest(f)}")
        if len(others(cell_file("thr08", pending[0][0], 0))) >= 1:
            d = self_check_truth(cell_file("thr08", pending[0][0], 0))
            print(f"CHECK {'OK' if d <= 1e-12 else 'FAIL'}: mean truth on A's scale equals the score_cells targets (max |diff| {d:.2e})")
            ok &= d <= 1e-12
        sys.exit(0 if ok else 1)
    elif a.cmd == "cells":
        with _pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(A.make_block, pending), 1):
                print(f"blocks {i}/{len(pending)}", flush=True)
        print("cells done", flush=True)
    elif a.cmd == "fit":
        fl = [(cell_file(s, tag, b), IMGSEG / s) for s in SEGS for tag, b in pending]
        miss = [f.name for f, _ in fl if not f.exists()]
        if miss:
            sys.exit(f"{len(miss)} cells missing, e.g. {miss[0]}; make them with the cells command")
        with _pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(fit_cell, fl, chunksize=1), 1):
                if i % 10 == 0:
                    print(f"fit {i}/{len(fl)}", flush=True)
        print("fit done", flush=True)
    else:
        d = self_check_truth(cell_file("thr08", pending[0][0], 0))
        print(f"CHECK {'OK' if d <= 1e-12 else 'FAIL'}: mean truth on A's scale equals the score_cells targets (max |diff| {d:.2e})")
        if d > 1e-12:
            sys.exit(1)
        summary(a.jobs)
        print("summary done", flush=True)


if __name__ == "__main__":
    main()
