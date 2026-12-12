"""The order of the five simulated segmenters scored on each reader's own scale (phantom).

Inputs: the ranking cells of experiments/text_phantom_ranking.py (<cache>/ranking/S<j>/, seeds 2000, blocks 0-9, four
realistic regimes) and its cached curves of the instrumental estimator. No model fit.
True order on reader A's scale: mean absolute population truth of S - A placed at the mean of A (score_cells, as
text_phantom_ranking.py), over the supported range of A. True order on reader B's scale: the same construction with B
in place of A (60 bins of the true width pooled over the other blocks, S - B placed at the mean of B), over the
supported range of B (5th to 95th percentile of B over triple-read locations).
Rankers: binning on A (S - A on A), binning on B (S - B on B), each over A's range (as text_phantom_ranking.py) and
over its own range. Kendall tau against each true order over the pairs whose true values differ by at least 0.10 px,
mean over blocks.
Check: tau of binning on A and on B against the A-scale order equals the result of text_phantom_ranking.py.
Output: <results>/ranking_scales.{json,txt}.
Usage: python experiments/text_ranking_scales.py [--jobs N] [--quick]
  --quick: regime 1.05/0.50, 2 blocks (after text_phantom_ranking.py cells, fit and summary, each with --quick).
"""
import argparse, json, pathlib, sys
from itertools import combinations
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import text_phantom_ranking as DK  # noqa: E402
from regime_grid import binned, GRID  # noqa: E402
import paths  # noqa: E402

TIE = DK.TIE


def truth_B(f):
    """Population truth on B's scale from the other blocks of the same segmenter and regime."""
    key = SC._cell_key(f.stem)
    pool = [g for g in sorted(f.parent.glob("s*.npz")) if g != f and SC._cell_key(g.stem) == key and SC._seed(g.stem) == SC._seed(f.stem)]
    W, Bv, d = [], [], []
    for g in pool:
        z = np.load(g)
        ok = z["oS"].astype(bool) & z["oB"].astype(bool)
        W.append(z["W"][ok])
        Bv.append(z["B"][ok])
        d.append((z["S"] - z["B"])[ok])
    W, Bv, d = (np.concatenate(x) for x in (W, Bv, d))
    _, bx = binned(Bv, W, 60)
    _, ty = binned(d, W, 60)
    return SC.on_grid(bx, ty)


def cell_file(j, tag, b):
    return DK.RANKDIR / f"S{j}" / f"s{DK.SEED0}{tag}_c+0.0_b{b}.npz"


def scores(a):
    j, tag, b = a
    f = cell_file(j, tag, b)
    px, tg, supA = SC.load(f, pop=True, same_seed=True)
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(px["B"][tri], [0.05, 0.95])
    supB = (GRID >= lo) & (GRID <= hi)
    cA, cB = DK._cp(px, "A"), DK._cp(px, "B")

    def m(c, s):
        return float(np.mean(np.abs(c[s])))

    return a, {"true_A": m(tg["Apop"], supA), "true_B": m(truth_B(f), supB), "cp_A": m(cA, supA), "cp_B_onA": m(cB, supA), "cp_B": m(cB, supB),
               "ti": m(np.load(SC.CACHE / "est" / f"rank_S{j}_{f.stem}__ti.npy"), supA)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, 2 blocks")
    a = ap.parse_args()
    regimes, nb = DK.RT, DK.NB
    if a.quick:
        regimes, nb = {"1.05/0.50": DK.RT["1.05/0.50"]}, 2
    q = " --quick" if a.quick else ""
    fr = paths.RESULTS / ("ranking_quick.json" if a.quick else "ranking.json")
    pending = [(j, tag, b) for tag in regimes.values() for b in range(nb) for j in DK.BIAS]
    if not fr.exists() or any(not cell_file(*x).exists() for x in pending):
        sys.exit(f"{fr} or the ranking cells not found. Run first: python experiments/text_phantom_ranking.py cells{q}, then fit{q} and summary{q}")
    REF = json.loads(fr.read_text())["regimes"]
    with Pool(a.jobs) as p:
        SCR = dict(p.map(scores, pending, chunksize=2))
    res, lines, worst = {"regimes": {}}, [], 0.0
    for r, tag in regimes.items():
        T = {k: [] for k in ("cp_A|A", "cp_B_onA|A", "cp_B|B", "cp_A|B", "ti|A", "trueA_vs_trueB")}
        for b in range(nb):
            sc = {j: SCR[(j, tag, b)] for j in DK.BIAS}
            for tk in ("A", "B"):
                true = {j: sc[j][f"true_{tk}"] for j in DK.BIAS}
                pairs = [(i, k) for i, k in combinations(DK.BIAS, 2) if abs(true[i] - true[k]) >= TIE]
                for rk in (("cp_A", "cp_B_onA", "ti") if tk == "A" else ("cp_B", "cp_A")):
                    T[f"{rk}|{tk}"].append(DK._tau({j: sc[j][rk] for j in DK.BIAS}, true, pairs))
                if tk == "A":
                    T["trueA_vs_trueB"].append(DK._tau({j: sc[j]["true_B"] for j in DK.BIAS}, true, pairs))
        e = {k: float(np.nanmean(v)) for k, v in T.items()}
        worst = max(worst, abs(e["cp_A|A"] - REF[r]["tau"]["cp_A"]), abs(e["cp_B_onA|A"] - REF[r]["tau"]["cp_B"]), abs(e["ti|A"] - REF[r]["tau"]["ti"]))
        res["regimes"][r] = e
        lines.append(f"{r:>10}: tau against the order on A's scale: binned on A {e['cp_A|A']:+.2f}, binned on B {e['cp_B_onA|A']:+.2f}; against the order on B's scale: "
                     f"binned on B {e['cp_B|B']:+.2f}, binned on A {e['cp_A|B']:+.2f}; true order on B's scale against that on A's {e['trueA_vs_trueB']:+.2f}")
    res["check_ranking_max_abs_diff"] = worst
    ok = worst <= 1e-12 or not np.isfinite(worst)
    lines.append(f"CHECK {'OK' if ok else 'FAIL'}: tau on A's scale reproduces the result of text_phantom_ranking.py, max |diff| {worst:.1e}")
    stem = "ranking_scales_quick" if a.quick else "ranking_scales"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
