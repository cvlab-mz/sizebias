"""Robustness of the combination's gain over the instrumental estimator in the phantom.

Conditions (paired perturbations of the cells of sizebias/phantom/cells.py: seeds 2000, blocks 0-9, curvatures -1.0, +0.5,
+1.5, the four realistic regimes):
  SR25, SR50  a per-vessel offset (SD 0.25 or 0.50 px) shared by readers A and B
  SA50        a per-vessel offset (SD 0.50 px) shared by A, B and the segmenter
  AB          biased anchor: reader A reads 1.10 w + 0.3 px
  L           large segmenter bias: 3 px added to the bias curve
  k6, k12     the first 6 or 12 images of each base cell (small samples)
The gain of gs_mem2_30 over ti holds in a regime when its 95% paired block-bootstrap interval (10,000 draws, seed 0)
is above zero under both targets (A, Apop); the claim holds when it holds in at least 3 of the 4 realistic regimes.
Anchor swap: the role-swap gap (RMSE between the reader-average curves of MEM2 nu = 4 fitted with A and with B as
anchor) and the instrument-model gap (RMSE between the instrumental estimator and MEM2 nu = 30, anchor A or B), on the
base cells (five regimes) and the L cells.
  check   make one base cell with this generator and compare it with the cell of sizebias/phantom/cells.py (must be identical)
  cells   make the condition cells: <cache>/robustness/<cond>/
  fit     ti, mem2_30, gs_mem2_30 on every condition cell and on the k = 6, 12 image subsets of the base cells
  anchor  the anchor-swap gaps on the base cells and the L cells
  summary rules and tables -> results/robustness.{json,txt}
Usage: python experiments/table5_robustness.py <check|cells|fit|anchor|summary> [--jobs 4] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks (base cells: SIZEBIAS_CURVS=0.5 python sizebias/phantom/cells.py 2000 2 1.05 0.50)
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
from regime_grid import binned, GRID  # noqa: E402
from cells import target, CACHE as CURV  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
import paths  # noqa: E402

SEED0, NB, CURVS = 2000, 10, (-1.0, 0.5, 1.5)
ROB = SC.CACHE / "robustness"
CONDS = ("SR25", "SR50", "SA50", "AB", "L")
KS = (6, 12)
ESTS = ("ti", "mem2_30", "gs_mem2_30")
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}
AREG = REGIMES                     # regimes of the anchor swap on the base cells
QUICK = [False]


# ---------------------------------------------------------------------------------------------------------- cells
def make_cell(cond, tag, c, b, out_dir):
    from regime_grid import read_at, width_quantiles, calibration
    from regime_grid import ann_params
    from annotators import draw
    from phantom import render
    f = out_dir / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"
    if f.exists():
        return f
    wq = width_quantiles()
    cal = calibration()
    if tag:
        mA, mB = (float(x) for x in tag.replace("_mA", "").split("_mB"))
        cal = dict(cal, mA=mA, mB=mB)
    off = 3.0 if cond == "L" else 0.0
    bias = (lambda cc: (lambda w: 0.3 + off + cc * ((w - 6.0) / 6.0) ** 2))(c)
    pool = []
    for s in range(SEED0 + 24 * b, SEED0 + 24 * (b + 1)):
        ph = render(s, wq=wq)
        rng = np.random.default_rng(s)
        sh = {}
        if cond in ("SR25", "SR50", "SA50"):
            sd = {"SR25": 0.25, "SR50": 0.50, "SA50": 0.50}[cond]
            r2 = np.random.default_rng(s + 1_000_000)
            sh = {v["id"]: float(r2.normal(0, sd)) for v in ph["vessels"]}
        pA = ann_params(cal, "A", **({"g": 0.10, "c": 0.3} if cond == "AB" else {}))
        pB = ann_params(cal, "B")
        pS = dict(g=0.0, c=0.0, tau=0.15, sig=0.1, ell=20.0, p0=0.4, w50=1.9, bias_fn=bias)
        if sh:
            pA["shared"], pB["shared"] = sh, sh
            if cond == "SA50":
                pS["shared"] = sh
        A, Bm = draw(ph, pA, rng), draw(ph, pB, rng)
        S = draw(ph, pS, rng)
        r = read_at((A.astype(int) + Bm + S) >= 2, {"A": A, "B": Bm, "S": S}, ph)
        r["img"] = np.full(len(r["W"]), s - SEED0 - 24 * b)
        pool.append(r)
    px = {k: np.concatenate([p[k] for p in pool]) for k in pool[0]}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part.npz")
    np.savez_compressed(tmp, target=target(px), **px)
    tmp.rename(f)
    return f


def _cell_job(a):
    return make_cell(*a)


def check():
    tag = RT["1.20/1.20"] if "1.20/1.20" in RT else next(iter(RT.values()))
    f = make_cell("base", tag, 0.5, 0, ROB / "base_check")
    ref, got = np.load(CURV / f.name), np.load(f)
    d = max(float(np.nanmax(np.abs(ref[k].astype(float) - got[k].astype(float)))) if len(ref[k]) else 0.0
            for k in ref.files)
    same_len = all(len(ref[k]) == len(got[k]) for k in ref.files)
    print(f"REPRODUCTION {f.name}: same lengths {same_len}, max |diff| {d:.2e}")
    return same_len and d == 0


def cells(jobs):
    pending = [(cd, tag, c, b, ROB / cd) for cd in CONDS for tag in RT.values() for c in CURVS for b in range(NB)]
    with Pool(jobs) as p:
        for i, f in enumerate(p.imap_unordered(_cell_job, pending), 1):
            if i % 20 == 0:
                print(f"cells {i}/{len(pending)}", flush=True)


# ------------------------------------------------------------------------------------------------------------ fit
def _subset_load(f, k):
    """SC.load on the first k images of a base cell; target A and the supported range recomputed on the subset."""
    px, tg, _ = SC.load(f)
    m = px["img"] < k
    px = {key: v[m] for key, v in px.items()}
    ok = px["oS"] & px["oA"]
    tx, ty = binned((px["S"] - px["A"])[ok], px["W"][ok], 30)
    ax = SC.place(px["A"][ok], px["W"][ok], 30)
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(px["A"][tri], [0.05, 0.95])
    return px, SC.on_grid(ax, ty), (GRID >= lo) & (GRID <= hi)


def _fit_job(a):
    kind, f, est = a                       # kind: condition name, or "k6"/"k12" (base subset)
    stem = f"rob_{kind}_{f.stem}"
    out = SC.CACHE / "est" / f"{stem}__{est}.npy"
    if out.exists():
        return
    px = _subset_load(f, int(kind[1:]))[0] if kind.startswith("k") else SC.load(f)[0]
    px["_stem"] = stem
    np.save(out, np.asarray(getattr(E, est)(px), float))


def fit(jobs):
    fl = [(cd, f) for cd in CONDS for f in sorted((ROB / cd).glob("s*.npz")) if ".part" not in f.name]
    fl += [(f"k{k}", CURV / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz") for k in KS for tag in RT.values()
           for c in CURVS for b in range(NB)]
    with Pool(jobs) as p:                  # mem2_30 first: gs_mem2_30 reads its cached curve
        p.map(_fit_job, [(kd, f, e) for kd, f in fl for e in ("ti", "mem2_30")], chunksize=1)
        p.map(_fit_job, [(kd, f, "gs_mem2_30") for kd, f in fl], chunksize=1)


# --------------------------------------------------------------------------------------------------------- anchor
def _anchor_job(a):
    kind, f = a
    out = SC.CACHE / "est" / f"anchor_{kind}_{f.stem}.json"
    if out.exists():
        return kind, f.name, json.loads(out.read_text())
    from mem_model import MEM2
    import table7_retina_checks as RC
    G = np.linspace(2, 12, 41)
    px = SC.load(f)[0]
    Y = {k: px[k] for k in "ABS"}
    O = {k: px["o" + k] for k in "ABS"}
    t = px["oA"] & px["oB"] & px["oS"]
    c = (px["A"][t] + px["B"][t]) / 2
    lo, hi = np.percentile(c, [5, 95])
    cur = {}
    for anc, oth in (("A", "B"), ("B", "A")):              # role-swap gap: MEM2 nu4 reader-average-scale curves
        m = MEM2().fit(Y, O, anc)
        cur[anc] = np.interp(G, m.g + m.a[oth] / 2, m.a["S"] - m.a[oth] / 2, left=np.nan, right=np.nan)
    d = cur["A"] - cur["B"]
    s = (G >= max(2, lo)) & (G <= hi)
    res = {"swap_gap": float(np.sqrt(np.nanmean(d[s] ** 2)))}
    RC.G = G
    sel = (G >= 2) & (G <= 10)
    for R, Q in (("A", "B"), ("B", "A")):                 # instrument-model gap: ti vs MEM2 nu30 (experiments/table7_retina_checks.py)
        ti = RC.third_instrument(px, R, Q)
        m = MEM2(nu=30.0).fit(Y, O, R)
        mc = RC.interp(m.g, m.a["S"])
        res[f"ti_model_gap_{R}"] = float(np.sqrt(np.nanmean((mc - ti)[sel] ** 2)))
    out.write_text(json.dumps(res))
    return kind, f.name, res


def anchor(jobs):
    fl = [("base", CURV / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz") for tag in AREG.values() for c in CURVS
          for b in range(NB)]
    fl += [("L", f) for f in sorted((ROB / "L").glob("s*.npz")) if ".part" not in f.name]
    with Pool(jobs) as p:
        p.map(_anchor_job, fl, chunksize=1)


# -------------------------------------------------------------------------------------------------------- summary
def _rmse(kind, f, est, tg, sup):
    stem = f.stem if kind == "base" else f"rob_{kind}_{f.stem}"
    cur = np.load(SC.CACHE / "est" / f"{stem}__{est}.npy")
    return float(np.sqrt(np.mean((cur - tg)[sup] ** 2)))


def _block_scores(kind, tag, b):
    """Per block (mean over curvatures): RMSE of ti and gs against targets A and Apop."""
    out = {}
    for t in ("A", "Apop"):
        for e in ("ti", "gs_mem2_30"):
            out[(e, t)] = []
    for c in CURVS:
        if kind in CONDS:
            f = ROB / kind / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"
            _, tg, sup = SC.load(f, pop=True, same_seed=True)
            tgs = {"A": (tg["A"], sup), "Apop": (tg["Apop"], sup)}
        elif kind == "base":
            f = CURV / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"
            _, tg, sup = SC.load(f, pop=True, same_seed=True)
            tgs = {"A": (tg["A"], sup), "Apop": (tg["Apop"], sup)}
        else:
            f = CURV / f"s{SEED0}{tag}_c{c:+.1f}_b{b}.npz"
            _, tA, sup = _subset_load(f, int(kind[1:]))
            tgs = {"A": (tA, sup), "Apop": (SC.pop_target(f, same_seed=True), sup)}
        for t, (tv, sp) in tgs.items():
            for e in ("ti", "gs_mem2_30"):
                out[(e, t)].append(_rmse(kind, f, e, tv, sp))
    return {k: float(np.mean(v)) for k, v in out.items()}


def summary():
    idx = np.random.default_rng(0).integers(0, NB, (NBOOT, NB))
    res, lines = {"conditions": {}, "anchor": {}}, []
    base = {r: [_block_scores("base", tag, b) for b in range(NB)] for r, tag in RT.items()}
    for kind in ("base",) + CONDS + tuple(f"k{k}" for k in KS):
        rr, n_ok = {}, 0
        for r, tag in RT.items():
            sc = base[r] if kind == "base" else [_block_scores(kind, tag, b) for b in range(NB)]
            e = {}
            for t in ("A", "Apop"):
                ti_ = np.array([s[("ti", t)] for s in sc])
                gs_ = np.array([s[("gs_mem2_30", t)] for s in sc])
                g = ti_ - gs_
                e[t] = {"ti": float(ti_.mean()), "gs": float(gs_.mean()), "gain": float(g.mean()),
                        "gain_ci95": interval(g, idx), "rel": float(g.mean() / ti_.mean())}
            if kind != "base":
                for est in ("ti", "gs_mem2_30"):
                    d = np.array([s[(est, "A")] for s in sc]) - np.array([s[(est, "A")] for s in base[r]])
                    e[f"delta_vs_base_{est}"] = {"mean": float(d.mean()), "ci95": interval(d, idx)}
            e["holds"] = bool(all(e[t]["gain_ci95"][0] > 0 for t in ("A", "Apop")))
            n_ok += e["holds"]
            rr[r] = e
            lines.append(f"{kind:>5} {r:>10}: " + "  ".join(
                f"{t} ti {e[t]['ti']:.3f} gs {e[t]['gs']:.3f} gain {e[t]['gain']:+.3f} [{e[t]['gain_ci95'][0]:+.3f}, "
                f"{e[t]['gain_ci95'][1]:+.3f}] ({100 * e[t]['rel']:+.1f}%)" for t in ("A", "Apop")) +
                ("" if kind == "base" else "  dRMSE vs base (A): " + " ".join(
                    f"{est} {e[f'delta_vs_base_{est}']['mean']:+.3f} [{e[f'delta_vs_base_{est}']['ci95'][0]:+.3f}, "
                    f"{e[f'delta_vs_base_{est}']['ci95'][1]:+.3f}]" for est in ("ti", "gs_mem2_30"))) +
                f"  holds {e['holds']}")
        rr["rule"] = {"regimes_holding": int(n_ok), "claim_holds": bool(n_ok >= 3)}
        lines.append(f"{kind:>5} rule: claim holds in {n_ok} of {len(RT)} -> {n_ok >= 3}")
        res["conditions"][kind] = rr
    # anchor swap
    for kind, regs in (("base", AREG), ("L", RT)):
        for r, tag in regs.items():
            v = [json.loads((SC.CACHE / "est" / f"anchor_{kind}_s{SEED0}{tag}_c{c:+.1f}_b{b}.json").read_text())
                 for c in CURVS for b in range(NB)]
            m = {k: float(np.mean([x[k] for x in v])) for k in ("swap_gap", "ti_model_gap_A", "ti_model_gap_B")}
            m["ratio_B_over_A"] = m["ti_model_gap_B"] / m["ti_model_gap_A"]
            res["anchor"][f"{kind} {r}"] = m
            lines.append(f"anchor {kind:>4} {r:>10}: role-swap gap {m['swap_gap']:.3f}  ti-model gap, anchor A "
                         f"{m['ti_model_gap_A']:.3f}  anchor B {m['ti_model_gap_B']:.3f}  ratio B/A {m['ratio_B_over_A']:.2f}")
    a = res["anchor"]
    noise = any(a[f"base {r}"]["ratio_B_over_A"] >= 1.5 for r in ("1.20/1.20", "0.93/0.66") if f"base {r}" in a)
    bias = any(a[f"L {r}"]["ratio_B_over_A"] >= 1.5 and a[f"base {r}"]["ratio_B_over_A"] < 1.5 for r in RT)
    res["anchor_classification"] = {"reproduced_by_noise_structure": bool(noise), "reproduced_by_large_bias": bool(bias)}
    lines.append(f"anchor classification: by noise structure {noise}; by large bias {bias}")
    stem = "robustness_quick" if QUICK[0] else "robustness"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def set_quick():
    """Smallest setting: regime 1.05/0.50, curvature +0.5, 2 blocks."""
    global RT, AREG, CURVS, NB
    QUICK[0] = True
    RT = {"1.05/0.50": REGIMES["1.05/0.50"]}
    AREG, CURVS, NB = RT, (0.5,), 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cells", "fit", "anchor", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    {"cells": cells, "fit": fit, "anchor": anchor}.get(a.cmd, lambda j: summary())(a.jobs)


if __name__ == "__main__":
    main()
