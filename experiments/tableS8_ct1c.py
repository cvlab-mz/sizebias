"""QIBA CT-1C against known truth: bias of readers, reference and segmenter, and the comparators against the oracle.

Input: the tables of data_prep/ct1c_readings.py collect, <results>/ct1c/ct1c_table.csv (one row per (lesion,
series); 66 rows) and <results>/ct1c/ct1c_reads.csv (462 reads).
Estimands (descriptive, no pass/fail), at each level k in {5, 10, 20} mm:
  E1 truth-based bias of R1..R7, RM, C50, S0, S1 (lesions with truth; S over detected pairs), mm and % of d_true;
  E2 detection of S per fold; E3 relative bias S - RM (reader-average scale, at mean RM) and S - R1 (anchor scale);
  E4 comparators read at the E3 positions: cp_RM, cp_C50, cp_R1 (12 quantile bins), ti (A = R1, B = R2), and the
     MEM2 model (nu = 4, R1..R7 and S, anchor R1; point estimate only); reported as estimate - oracle.
     Readout: cp and ti are interpolated on their bin points, not on the 0.25 mm grid (the grid step leaves the 5 mm
     level undefined); the model's reader-average curve is read on the branch of x = W + m(W) with W inside the
     anchor's observed range, because the mapping folds back outside the data; the LIDC sorted readout is kept as
     mem2_ra_sorted;
  E5 the reference itself: B_RM and B_C50 (from E1), and b_S + B_RM against B_S.
Intervals: series bootstrap (11 scanner-arm series), B = 2,000, seed 20261204, 95% percentile; MEM2 not refitted.
Pooled S = mean of the fold-specific estimates (per draw for intervals).
Usage: python experiments/tableS8_ct1c.py [run|check] [--tables DIR]   |   --quick: the check only
Output: <results>/tableS8_ct1c.json and .txt
"""
import csv, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from lidc_read import GRID_MM  # noqa: E402
from table8_lidc import ti, _on, NB_CP  # noqa: E402
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

TABLES = paths.RESULTS / "ct1c"
TABLE = TABLES / "ct1c_table.csv"
READS = TABLES / "ct1c_reads.csv"
LEVELS = (5.0, 10.0, 20.0)
READERS = tuple(f"R{j}" for j in range(1, 8))
FOLDS = ("S0", "S1")
B, SEED = 2000, 20261204
V_NOMINAL_20SPIC = 4188.79


def ved(v):
    return (6.0 * v / np.pi) ** (1.0 / 3.0)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# ------------------------------------------------------------------------------------------------- data
def load(variant="primary"):
    rows = list(csv.DictReader(open(TABLE)))
    D = {"lesion": np.array([int(r["lesion"]) for r in rows]),
         "level": np.array([fnum(r["level"]) for r in rows]),
         "shape": np.array([r["shape"] for r in rows]),
         "d_true": np.array([fnum(r["d_true"]) for r in rows]),
         "C50": np.array([fnum(r["d_C50"]) for r in rows])}
    uids = sorted({r["series_uid"] for r in rows})
    D["series"] = np.array([uids.index(r["series_uid"]) for r in rows])
    for j in READERS:
        col = "drep_" if variant == "reported" else "d_"
        d = np.array([fnum(r[col + j]) for r in rows])
        if variant == "norepeat":
            d = np.where(np.array([int(fnum(r["repeat_" + j])) for r in rows]) == 1, np.nan, d)
        D[j] = d
    D["RM"] = np.nanmean(np.array([D[j] for j in READERS]), 0)
    for f in FOLDS:
        if variant == "keep":
            D["o" + f] = np.array([int(fnum(r[f + "_any"])) == 1 for r in rows])
            D[f] = np.array([fnum(r[f + "_d_any"]) for r in rows])
        else:
            D["o" + f] = np.array([int(fnum(r[f + "_detected"])) == 1 for r in rows])
            D[f] = np.array([fnum(r[f + "_d"]) for r in rows])
    if variant == "nominal":
        D["d_true"] = np.where(D["lesion"] == 6, ved(V_NOMINAL_20SPIC), D["d_true"])
    return D


def sub(D, idx):
    return {k: v[idx] for k, v in D.items()}


# ------------------------------------------------------------------------------------------------- estimands
def _mean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def e1(D, shape=None):
    """Truth-based bias per instrument and level: (mm, % of d_true)."""
    out = {}
    for I in READERS + ("RM", "C50") + FOLDS:
        out[I] = {}
        for k in LEVELS:
            sel = (D["level"] == k) & np.isfinite(D["d_true"])
            if shape:
                sel &= D["shape"] == shape
            if I in FOLDS:
                sel &= D["o" + I]
            e = D[I][sel] - D["d_true"][sel]
            out[I][k] = (_mean(e), _mean(100.0 * e / D["d_true"][sel]))
    out["S"] = {k: tuple(np.nanmean([out[f][k][i] for f in FOLDS]) for i in (0, 1)) for k in LEVELS}
    return out


def e2(D):
    out = {f: {k: _mean(D["o" + f][D["level"] == k].astype(float)) for k in LEVELS} for f in FOLDS}
    out["S"] = {k: float(np.mean([out[f][k] for f in FOLDS])) for k in LEVELS}
    return out


def _px(D, f):
    px = {j: D[j] for j in READERS}
    px.update({"o" + j: np.isfinite(D[j]) for j in READERS})
    px["S"], px["oS"] = D[f], D["o" + f]
    px["C50"], px["RM"] = D["C50"], D["RM"]
    return px


def cp(d, x):
    """table8_lidc.cp (12 quantile bins of x, bin means of x and d), returned as its bin points (xb, yb)."""
    ok = np.isfinite(d) & np.isfinite(x)
    d, x = d[ok], x[ok]
    q = np.quantile(x, np.linspace(0, 1, NB_CP + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, NB_CP - 1)
    n = np.bincount(k, None, NB_CP)
    return np.bincount(k, x, NB_CP) / n, np.bincount(k, d, NB_CP) / n


def _read(curve, x):
    """Linear interpolation at x: on the bin points (xb, yb) for cp and ti, so that no 0.25 mm grid step is lost;
    on GRID_MM for the model curves; nan outside the defined range."""
    if not np.isfinite(x):
        return np.nan
    if isinstance(curve, tuple) and isinstance(curve[0], str):
        # model on the reader-average scale: x = W + m(W) is not monotone outside the data (three support points),
        # so b_S is read where x crosses x_k with W inside the anchor's observed range (the supported branch)
        _, g, xg, yg, (lo, hi) = curve
        vals = []
        for i in np.flatnonzero(np.diff(np.sign(xg - x)) != 0):
            t = (x - xg[i]) / (xg[i + 1] - xg[i])
            w = g[i] + t * (g[i + 1] - g[i])
            if lo <= w <= hi:
                vals.append(yg[i] + t * (yg[i + 1] - yg[i]))
        return float(vals[0]) if len(vals) == 1 else np.nan
    if isinstance(curve, tuple):
        xb, yb = curve
        ok = np.isfinite(xb) & np.isfinite(yb)
        o = np.argsort(xb[ok])
        return float(np.interp(x, xb[ok][o], yb[ok][o], left=np.nan, right=np.nan))
    return float(np.interp(x, GRID_MM, curve))


def e3e4(D, model=False):
    """Oracle relative bias per fold and level, and each comparator minus the oracle."""
    out = {}
    for f in FOLDS:
        o = D["o" + f]
        px = _px(D, f)
        cps = {"cp_RM": cp((D[f] - D["RM"])[o], D["RM"][o]),
               "cp_C50": cp((D[f] - D["C50"])[o], D["C50"][o])}
        r1 = o & np.isfinite(D["R1"])
        cps["cp_R1"] = cp((D[f] - D["R1"])[r1], D["R1"][r1])
        xb, yb, _, _ = ti(px, "R1", "R2")
        cps["ti"] = (xb, yb)
        if model:
            m = fit_mem2(D, f)
            mg = np.mean([m.a[j] for j in READERS], 0)
            cps["mem2_ra_sorted"] = _on(m.g + mg, m.a["S"] - mg)
            cps["mem2_anchor"] = _on(m.g, m.a["S"])
            r1 = D["R1"][np.isfinite(D["R1"])]
            branch = ("branch", m.g, m.g + mg, m.a["S"] - mg, (r1.min(), r1.max()))
        out[f] = {}
        for k in LEVELS:
            sel = o & (D["level"] == k)
            x_ra, x_an = _mean(D["RM"][sel]), _mean(D["R1"][sel])
            orc_ra, orc_an = _mean((D[f] - D["RM"])[sel]), _mean((D[f] - D["R1"])[sel])
            row = {"n": int(sel.sum()), "x_ra": x_ra, "x_anchor": x_an, "oracle_ra": orc_ra, "oracle_anchor": orc_an}
            if model:
                cps["mem2_ra"] = branch
            for c, curve in cps.items():
                ra = c in ("cp_RM", "cp_C50", "mem2_ra", "mem2_ra_sorted")
                v = _read(curve, x_ra if ra else x_an)
                row[c] = v
                row[c + "_minus_oracle"] = v - (orc_ra if ra else orc_an)
            out[f][k] = row
    out["S"] = {k: {key: float(np.nanmean([out[f][k][key] for f in FOLDS]))
                    for key in out["S0"][k] if key != "n"} for k in LEVELS}
    return out


def fit_mem2(D, f):
    ks = READERS + ("S",)
    Y = {j: np.where(np.isfinite(D[j]), D[j], 0.0) for j in READERS}
    O = {j: np.isfinite(D[j]) for j in READERS}
    Y["S"], O["S"] = np.where(D["o" + f], D[f], 0.0), D["o" + f].copy()
    Y = {k: Y[k] for k in ks}
    O = {k: O[k] for k in ks}
    return MEM2(nu=4.0, grid=GRID_MM.copy()).fit(Y, O, "R1")


def estimates(D, model=False):
    return {"E1": e1(D), "E2": e2(D), "E3E4": e3e4(D, model)}


# ------------------------------------------------------------------------------------------------- bootstrap
def flat(d, pre=""):
    o = {}
    for k, v in d.items():
        key = f"{pre}/{k}" if pre else str(k)
        if isinstance(v, dict):
            o.update(flat(v, key))
        elif isinstance(v, tuple):
            o.update({f"{key}/{i}": x for i, x in enumerate(v)})
        else:
            o[key] = v
    return o


def bootstrap(D, nb=B, seed=SEED):
    rng = np.random.default_rng(seed)
    ns = D["series"].max() + 1
    rows = [np.flatnonzero(D["series"] == s) for s in range(ns)]
    draws = []
    with np.errstate(all="ignore"):
        for _ in range(nb):
            idx = np.concatenate([rows[s] for s in rng.integers(0, ns, ns)])
            draws.append(flat(estimates(sub(D, idx))))
    keys = draws[0].keys()
    ci = {}
    for k in keys:
        v = np.array([d.get(k, np.nan) for d in draws], float)
        ok = np.isfinite(v)
        ci[k] = (float(np.percentile(v[ok], 2.5)) if ok.any() else None,
                 float(np.percentile(v[ok], 97.5)) if ok.any() else None, int((~ok).sum()))
    return ci


def reader_agreement():
    r = list(csv.DictReader(open(READS)))
    d = np.array([fnum(x["d_seg"]) - fnum(x["d_rep"]) for x in r])
    return {"n": len(d), "median": float(np.median(d)), "p05": float(np.percentile(d, 5)),
            "p95": float(np.percentile(d, 95))}


# ------------------------------------------------------------------------------------------------- run
def _j(o):
    if isinstance(o, dict):
        return {str(k): _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run():
    D = load()
    with np.errstate(all="ignore"):
        P = estimates(D, model=True)
        res = {"primary": P, "ci": bootstrap(D), "reader_seg_vs_reported": reader_agreement(),
               "E1_by_shape": {s: e1(D, s) for s in ("spherical", "spiculated")},
               "sensitivity": {v: estimates(load(v)) for v in ("norepeat", "keep", "reported", "nominal")},
               "counts": {"pairs": int(len(D["lesion"])), "series": int(D["series"].max() + 1),
                          "detected": {f: int(D["o" + f].sum()) for f in FOLDS},
                          "detected_by_lesion": {f: {int(l): int(D["o" + f][D["lesion"] == l].sum())
                                                     for l in range(1, 7)} for f in FOLDS}},
               "settings": {"B": B, "seed": SEED, "levels": LEVELS}}
        # E5: the absolute statement for S = model b_S at x_k + B_RM(k), against B_S(k) from truth
        e5 = {}
        for f in FOLDS:
            e5[f] = {k: {"bS_plus_BRM": P["E3E4"][f][k]["mem2_ra"] + P["E1"]["RM"][k][0],
                         "oracle_plus_BRM": P["E3E4"][f][k]["oracle_ra"] + P["E1"]["RM"][k][0],
                         "B_S_truth": P["E1"][f][k][0]} for k in LEVELS}
        res["E5"] = e5
    paths.results_file("tableS8_ct1c.json").write_text(json.dumps(_j(res), indent=1))
    paths.results_file("tableS8_ct1c.txt").write_text(summary(res))
    print(summary(res))


def summary(res):
    P, ci = res["primary"], res["ci"]

    def c(key):
        lo, hi, nn = ci[key]
        return "[n/a]" if lo is None else f"[{lo:+.2f}, {hi:+.2f}]" + (f" ({nn} empty draws)" if nn else "")

    L = ["QIBA CT-1C against known truth (descriptive; intervals over 11 series, B=2000)", ""]
    L.append("E1 truth-based bias, mm (% of d_true); S over detected pairs; 20 mm = spherical lesion only")
    for I in READERS + ("RM", "C50") + FOLDS + ("S",):
        L.append(f"  {I:4s} " + "  ".join(f"{int(k):2d} mm {P['E1'][I][k][0]:+.2f} ({P['E1'][I][k][1]:+.1f}%) "
                                         f"{c(f'E1/{I}/{k}/0')}" for k in LEVELS))
    L.append("E2 detection of S")
    for f in FOLDS + ("S",):
        L.append(f"  {f:4s} " + "  ".join(f"{int(k)} mm {P['E2'][f][k]:.2f}" for k in LEVELS))
    L.append("E3 oracle relative bias, mm, and E4 comparator minus oracle")
    for f in FOLDS + ("S",):
        for k in LEVELS:
            r = P["E3E4"][f][k]
            L.append(f"  {f} {int(k):2d} mm  x_ra {r['x_ra']:.2f}  S-RM {r['oracle_ra']:+.2f} {c(f'E3E4/{f}/{k}/oracle_ra')}"
                     f"  x_an {r['x_anchor']:.2f}  S-R1 {r['oracle_anchor']:+.2f} {c(f'E3E4/{f}/{k}/oracle_anchor')}")
            L.append("      " + "  ".join(f"{m} {r[m + '_minus_oracle']:+.2f}"
                                          for m in ("cp_RM", "cp_C50", "cp_R1", "ti", "mem2_ra", "mem2_ra_sorted", "mem2_anchor")))
    L.append("E5 reference error and the absolute statement")
    for f in FOLDS:
        for k in LEVELS:
            e = res["E5"][f][k]
            L.append(f"  {f} {int(k):2d} mm  b_S+B_RM {e['bS_plus_BRM']:+.2f}  oracle+B_RM {e['oracle_plus_BRM']:+.2f}"
                     f"  B_S truth {e['B_S_truth']:+.2f}")
    a = res["reader_seg_vs_reported"]
    L.append(f"Reader SEG vs reported diameter: median {a['median']:+.3f} mm, 90% range [{a['p05']:+.3f}, {a['p95']:+.3f}]")
    L.append("Sensitivity (E1 S, RM, C50 bias in mm at 5/10/20; E3 S-RM pooled)")
    for v, S in res["sensitivity"].items():
        L.append(f"  {v:9s} " + "  ".join(f"{I} " + "/".join(f"{S['E1'][I][k][0]:+.2f}" for k in LEVELS)
                                          for I in ("S", "RM", "C50"))
                 + "  S-RM " + "/".join(f"{S['E3E4']['S'][k]['oracle_ra']:+.2f}" for k in LEVELS))
    for s, E in res["E1_by_shape"].items():
        L.append(f"  {s:10s} " + "  ".join(f"{I} " + "/".join(f"{E[I][k][0]:+.2f}" for k in LEVELS)
                                           for I in ("S", "RM", "C50")))
    L.append(f"Counts: {res['counts']}")
    return "\n".join(L) + "\n"


def check():
    """Synthetic check: known biases recovered by E1/E3, and an independent recomputation of one E1 cell."""
    D = load()
    with np.errstate(all="ignore"):
        E = e1(D)
    sel = (D["level"] == 10.0) & np.isfinite(D["d_true"])
    direct = float(np.mean(D["RM"][sel] - D["d_true"][sel]))
    assert abs(E["RM"][10.0][0] - direct) < 1e-12
    # synthetic: S = RM + 0.3 exactly -> oracle S-RM = 0.3 at every level, cp_RM minus oracle = 0
    T = dict(D)
    for f in FOLDS:
        T[f] = D["RM"] + 0.3
        T["o" + f] = np.ones_like(D["o" + f])
    with np.errstate(all="ignore"):
        R = e3e4(T)
    for k in LEVELS:
        assert abs(R["S0"][k]["oracle_ra"] - 0.3) < 1e-9, R["S0"][k]
        assert abs(R["S0"][k]["cp_RM_minus_oracle"]) < 1e-6, R["S0"][k]
    # bootstrap with all series once = point estimate
    idx = np.arange(len(D["lesion"]))
    with np.errstate(all="ignore"):
        assert flat(estimates(sub(D, idx)))["E1/RM/10.0/0"] == flat(estimates(D))["E1/RM/10.0/0"]
    print("check OK")


def main():
    global TABLE, READS
    import argparse
    ap = argparse.ArgumentParser(description="QIBA CT-1C against known truth.")
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "check"])
    ap.add_argument("--tables", default=str(TABLES), help="folder of ct1c_table.csv and ct1c_reads.csv")
    ap.add_argument("--quick", action="store_true", help="the check only")
    a = ap.parse_args()
    TABLE, READS = pathlib.Path(a.tables) / "ct1c_table.csv", pathlib.Path(a.tables) / "ct1c_reads.csv"
    for f in (TABLE, READS):
        paths.require(f, "ct1c", f"CT-1C table {f.name} (made by python data_prep/ct1c_readings.py collect)")
    {"check": check, "run": run}["check" if a.quick else a.cmd]()


if __name__ == "__main__":
    main()
