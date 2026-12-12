"""Uncertainty of the retinal segmenter ranking and its two components (panel (b) of Supplementary Table S5).

Inputs: the readings of experiments/table7_retina_ranking.py (<cache>/ranking_retina/<set>_<segmenter>.npz; nine
segmenters, four datasets; A is the anchor observer of table7_retina.ANCHOR, B the other observer) and its result
<results>/ranking_retina.json. No model fit.
Curves on the estimators' grid: S - A binned on A, S - B binned on B, S - mean binned on the two-observer mean
(12 quantile bins, as table7_retina_ranking._cp); the instrumental estimator with A as anchor and B as instrument, and
with B as anchor and A as instrument (15 bins, as estimators.ti).
Ranking quantity: mean absolute curve over a supported range (5th to 95th percentile over triple-read locations).
  table definition   both observer-binned curves over A's range (the Kendall tau of the article's retinal table)
  own range          every curve on B's scale over B's range, every curve on A's scale over A's range
Kendall tau between two orders of the nine segmenters:
  tau_table      binned on A against binned on B (table definition)
  tau_artefact_A binned on A against the instrumental estimator with A as anchor (both on A's scale)
  tau_artefact_B binned on B against the instrumental estimator with B as anchor (both on B's scale)
  tau_convention the instrumental estimator with A as anchor against the one with B as anchor
Bootstrap: 1,000 image resamples (the nine segmenters of a dataset share each resample; resample b uses
default_rng([20261112, b])), percentile intervals; cached in <cache>/ranking_retina/intervals_<set>_b<boot>.npz.
A pair of segmenters is resolved under a ranker when the sign of their difference in the resamples agrees with the
point estimate in at least 97.5% of them. A rank change is a pair ordered differently by binning on A and on B at the
point estimate (table definition); it is a resolved change when the pair is resolved under both.
Checks: the point values of the three binned rankers and of the instrumental estimator, and tau_table, equal the
result of table7_retina_ranking.py.
Output: <results>/retina_ranking_intervals.{json,txt}.
Usage: python experiments/tableS5_retina_ranking_intervals.py [--boot 1000] [--sets ...] [--jobs N] [--quick]
  --quick: STARE only, segmenters frangi and dice1, 20 resamples (after python experiments/table7_retina_ranking.py --quick).
"""
import argparse, json, pathlib, sys
from itertools import combinations
from multiprocessing import Pool

import numpy as np
from scipy.stats import kendalltau

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import estimators as E  # noqa: E402
import real_data as RD  # noqa: E402
import table7_retina_ranking as RR  # noqa: E402
import paths  # noqa: E402

CACHE = paths.CACHE / "ranking_retina"
SEGS = RR.SEGS
SETS = RR.SETS
SEED = 20261112
Q = ("cpA", "cpB_onA", "cons", "tiA", "cpB", "tiB")          # ranking quantities per segmenter
GRID = E.GRID
_G = {}


def _bin(x, nb):
    q = np.quantile(x, np.linspace(0, 1, nb + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nb - 1)
    n = np.bincount(k, None, nb)
    return k, n


def cp(x, d):
    k, n = _bin(x, 12)
    xs, ys = np.bincount(k, x, 12) / n, np.bincount(k, d, 12) / n
    o = np.argsort(xs)
    return np.interp(GRID, xs[o], ys[o])


def ti(anchor, inst, S):
    k, n = _bin(inst, 15)
    xb, yb = np.bincount(k, anchor, 15) / n, np.bincount(k, S - anchor, 15) / n
    o = np.argsort(xb)
    return np.interp(GRID, xb[o], yb[o])


def quantities(A, B, S, oA, oB, oS):
    tri = oA & oB & oS
    sA = (GRID >= np.quantile(A[tri], 0.05)) & (GRID <= np.quantile(A[tri], 0.95))
    sB = (GRID >= np.quantile(B[tri], 0.05)) & (GRID <= np.quantile(B[tri], 0.95))
    a, b = oA & oS, oB & oS
    cA, cB = cp(A[a], (S - A)[a]), cp(B[b], (S - B)[b])
    m = 0.5 * (A + B)[tri]
    cM = cp(m, S[tri] - m)
    tA, tB = ti(A[tri], B[tri], S[tri]), ti(B[tri], A[tri], S[tri])

    def f(c, s):
        return float(np.mean(np.abs(c[s])))

    return [f(cA, sA), f(cB, sA), f(cM, sA), f(tA, sA), f(cB, sB), f(tB, sB)]


def load(name, seg):
    z = RR.readings((name, seg))[2]
    d = {k: z[k] for k in ("A", "B", "S")}
    d.update({k: z[k].astype(bool) for k in ("oA", "oB", "oS")})
    img = z["img"].astype(int)
    order = np.argsort(img, kind="stable")
    cut = np.searchsorted(img[order], np.arange(img.max() + 2))
    return d, [order[cut[i]:cut[i + 1]] for i in range(img.max() + 1)]


def tau(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(kendalltau(rx, ry).statistic)


def taus(V):
    """V: array (segmenter, quantity)."""
    c = {q: V[:, i] for i, q in enumerate(Q)}
    return {"tau_table": tau(c["cpA"], c["cpB_onA"]), "tau_artefact_A": tau(c["cpA"], c["tiA"]), "tau_artefact_B": tau(c["cpB"], c["tiB"]),
            "tau_convention": tau(c["tiA"], c["tiB"]), "tau_binned_own_ranges": tau(c["cpA"], c["cpB"]),
            "tau_mean_vs_tiA": tau(c["cons"], c["tiA"])}


def _init(data, segs, n_img):
    _G.update(data=data, segs=segs, n_img=n_img)


def _resample(b):
    data, segs, n_img = _G["data"], _G["segs"], _G["n_img"]
    idx = np.random.default_rng([SEED, b]).integers(0, n_img, n_img)
    out = np.empty((len(segs), len(Q)))
    for j, s in enumerate(segs):
        d, rows = data[s]
        r = np.concatenate([rows[i] for i in idx])
        out[j] = quantities(**{k: v[r] for k, v in d.items()})
    return b, out


def run_set(name, segs, boot, jobs):
    data = {s: load(name, s) for s in segs}
    n_img = len(data[segs[0]][1])
    P = np.array([quantities(**data[s][0]) for s in segs])
    Bq = np.empty((boot, len(segs), len(Q)))
    with Pool(jobs, initializer=_init, initargs=(data, segs, n_img)) as p:
        for i, (b, v) in enumerate(p.imap_unordered(_resample, range(boot), chunksize=4), 1):
            Bq[b] = v
            if i % 100 == 0:
                print(f"{name}: {i}/{boot} resamples", flush=True)
    return P, Bq


def summarise(segs, P, Bq):
    pairs = list(combinations(range(len(segs)), 2))
    pt = taus(P)
    bt = [taus(v) for v in Bq]
    out = {"point_quantities": {s: dict(zip(Q, map(float, P[j]))) for j, s in enumerate(segs)}, "boot": len(Bq)}
    for k in pt:
        v = np.array([t[k] for t in bt])
        out[k] = {"est": pt[k], "ci95": [float(x) for x in np.percentile(v, [2.5, 97.5])], "boot_median": float(np.median(v)),
                  "share_resamples_equal_one": float(np.mean(v >= 1 - 1e-12))}
    res = {}
    for qi, q in enumerate(Q):                        # pairwise order: sign agreement with the point estimate
        sp = np.sign(P[:, None, qi] - P[None, :, qi])
        sb = np.sign(Bq[:, :, None, qi] - Bq[:, None, :, qi])
        agree = (sb == sp[None]).mean(0)
        res[q] = {"agree": agree, "resolved": int(sum(agree[i, j] >= 0.975 for i, j in pairs))}
    out["pairs"] = len(pairs)
    out["resolved_pairs"] = {q: res[q]["resolved"] for q in Q}
    ch = [(i, j) for i, j in pairs if np.sign(P[i, 0] - P[j, 0]) != np.sign(P[i, 1] - P[j, 1])]
    rc = [(i, j) for i, j in ch if res["cpA"]["agree"][i, j] >= 0.975 and res["cpB_onA"]["agree"][i, j] >= 0.975]
    out["rank_changes"] = {"pairs": len(ch), "resolved_changes": len(rc),
                           "list": [{"pair": [segs[i], segs[j]], "agree_binned_A": float(res["cpA"]["agree"][i, j]),
                                     "agree_binned_B": float(res["cpB_onA"]["agree"][i, j]),
                                     "abs_diff_binned_A": float(abs(P[i, 0] - P[j, 0])), "abs_diff_binned_B": float(abs(P[i, 1] - P[j, 1]))} for i, j in ch]}
    # the same count for the two components, each on a common scale
    for nm, (x, y) in {"artefact_A": ("cpA", "tiA"), "artefact_B": ("cpB", "tiB"), "convention": ("tiA", "tiB")}.items():
        xi, yi = Q.index(x), Q.index(y)
        changed = [(i, j) for i, j in pairs if np.sign(P[i, xi] - P[j, xi]) != np.sign(P[i, yi] - P[j, yi])]
        resolved = [(i, j) for i, j in changed if res[x]["agree"][i, j] >= 0.975 and res[y]["agree"][i, j] >= 0.975]
        out[f"changes_{nm}"] = {"pairs": len(changed), "resolved_changes": len(resolved)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--segs", default=",".join(SEGS))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="STARE only, segmenters frangi and dice1, 20 resamples")
    a = ap.parse_args()
    if a.quick:
        a.sets, a.segs, a.boot = "stare", "frangi,dice1", 20
    sets, segs = a.sets.split(","), a.segs.split(",")
    q = "_quick" if a.quick else ""
    for n in sets:                                    # readings: cached by table7_retina_ranking.py, otherwise read from the data
        for s in segs:
            if not (CACHE / f"{n}_{s}.npz").exists():
                RD.require(n)
                paths.require(RD.MASKS / n / s, n, f"masks of segmenter {s} (data/masks/{n}/{s}/<stem>_mask.png)"
                              + ("; write them with python sizebias/retina/frangi.py" if s == "frangi" else ""))
    fr = paths.RESULTS / f"ranking_retina{q}.json"
    if not fr.exists():
        sys.exit(f"{fr} not found. Run first: python experiments/table7_retina_ranking.py" + (" --quick" if q else ""))
    REF = json.loads(fr.read_text())["datasets"]
    out, lines, worst = {"datasets": {}}, [], 0.0
    for name in sets:
        ck = CACHE / f"intervals_{name}_b{a.boot}{q}.npz"
        if ck.exists():
            z = np.load(ck)
            P, Bq = z["P"], z["Bq"]
        else:
            P, Bq = run_set(name, segs, a.boot, a.jobs)
            np.savez_compressed(ck, P=P, Bq=Bq)
        d = summarise(segs, P, Bq)
        for j, s in enumerate(segs):                  # check against the point values of table7_retina_ranking.py
            for qn, r in (("cpA", "cp_A"), ("cpB_onA", "cp_B"), ("cons", "cp_cons"), ("tiA", "ti")):
                worst = max(worst, abs(P[j, Q.index(qn)] - REF[name]["point"][s][r]))
        worst = max(worst, abs(d["tau_table"]["est"] - REF[name]["tau_cpA_vs_cpB"]))
        out["datasets"][name] = d

        def f(e):
            return f"{e['est']:+.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]"

        lines.append(f"{name:>8}: tau binned A vs binned B (table) {f(d['tau_table'])}; artefact on A's scale {f(d['tau_artefact_A'])}; on B's scale {f(d['tau_artefact_B'])}; "
                     f"convention {f(d['tau_convention'])}; binned on own ranges {f(d['tau_binned_own_ranges'])}")
        lines.append(f"{name:>8}: resolved pairs of {d['pairs']}: " + ", ".join(f"{k} {n}" for k, n in d["resolved_pairs"].items()) +
                     f"; rank changes (table definition) {d['rank_changes']['pairs']}, resolved {d['rank_changes']['resolved_changes']}; "
                     f"changes artefact A {d['changes_artefact_A']}, artefact B {d['changes_artefact_B']}, convention {d['changes_convention']}")
    tot = sum(d["rank_changes"]["pairs"] for d in out["datasets"].values())
    rsv = sum(d["rank_changes"]["resolved_changes"] for d in out["datasets"].values())
    out["rank_changes_all_datasets"] = {"rank_changes": tot, "resolved_changes": rsv, "unresolved": tot - rsv, "more_than_half_unresolved": bool(tot - rsv > tot / 2)}
    out["check_ranking_retina_max_abs_diff"] = worst
    lines.append(f"{tot} rank changes over the datasets, {rsv} resolved, {tot - rsv} unresolved; more than half unresolved: {out['rank_changes_all_datasets']['more_than_half_unresolved']}")
    lines.append(f"CHECK {'OK' if worst <= 1e-12 else 'FAIL'}: point values and tau reproduce the result of table7_retina_ranking.py, max |diff| {worst:.1e}")
    paths.results_file(f"retina_ranking_intervals{q}.json").write_text(json.dumps(out, indent=1))
    paths.results_file(f"retina_ranking_intervals{q}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if worst > 1e-12:
        sys.exit(1)


if __name__ == "__main__":
    main()
