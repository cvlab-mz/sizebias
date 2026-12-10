"""Retinal check: do the instrumental estimator and the model agree?

Same readings as sizebias/retina/real_data.py (neutral sampling, segmenter runs dice1 and cbdice1). Per anchor observer R
(other observer Q), on R's scale:
- instrumental estimator: d = w_S - w_R binned on w_Q (15 quantile bins), placed at the bin mean of w_R;
- model: a_S from MEM2 (nu = 4), MEM2 (nu = 30) and MEM1 fitted with R as anchor.
Prints each curve at 2-12 px and the RMSE between the instrumental estimator and each model over 2-10 px (FOVEA:
grid and range to 20 px). G, interp and third_instrument are also used by experiments/table5_robustness.py and
experiments/tableS5_retina_model_free.py.
Usage: python experiments/table7_retina_checks.py [--sets stare,chasedb1] [--quick]
  --quick: STARE only, the Frangi stand-in in place of both runs.
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from real_data import load, read  # noqa: E402
from mem_model import MEM1, MEM2  # noqa: E402
import paths  # noqa: E402

G = np.linspace(2, 12, 41)
SHOW = (2, 4, 6, 8, 10, 12)


def interp(x, y):
    o = np.argsort(x)
    return np.interp(G, x[o], y[o], left=np.nan, right=np.nan)


def third_instrument(px, R, Q):
    tri = px["o" + R] & px["o" + Q] & px["oS"]
    q = np.quantile(px[Q][tri], np.linspace(0, 1, 16))
    k = np.clip(np.searchsorted(q, px[Q][tri], side="right") - 1, 0, 14)
    n = np.bincount(k, None, 15)
    return interp(np.bincount(k, px[R][tri], 15) / n, np.bincount(k, (px["S"] - px[R])[tri], 15) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="stare,chasedb1", help="datasets; FOVEA alone: --sets fovea (own grid)")
    ap.add_argument("--quick", action="store_true", help="STARE only, Frangi stand-in")
    a = ap.parse_args()
    if a.quick:
        a.sets = "stare"
    sets = tuple(a.sets.split(","))
    runs = ("dice1", "cbdice1")
    global G
    hi = 10
    if "fovea" in sets:                  # FOVEA: grid to 20 px, RMSE over 2-20 px where both cover
        assert sets == ("fovea",), "run FOVEA alone (own grid)"
        G, hi = np.linspace(2, 20, 73), 20
    report = {"grid_px": G.tolist(), "rmse_range_px": [2, hi], "datasets": {}}
    for name in sets:
        items, obs = load(name, a.quick, runs)
        report["datasets"][name] = {"raters": obs, "runs": {}}
        for r in runs:
            rows = [read(img, A, B, S[r]) for _, img, A, B, S in items]
            px = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
            Y = {k: px[k] for k in "ABS"}
            O = {k: px["o" + k] for k in "ABS"}
            out = {}
            for R, Q in (("A", "B"), ("B", "A")):
                cur = {"third instrument": third_instrument(px, R, Q)}
                for nm, m in (("MEM2 nu4", MEM2()), ("MEM2 nu30", MEM2(nu=30.0)), ("MEM1", MEM1())):
                    m.fit(Y, O, R)
                    cur[nm] = interp(m.g, m.a["S"])
                sel = (G >= 2) & (G <= hi)
                gap = {nm: float(np.sqrt(np.nanmean((v - cur["third instrument"])[sel] ** 2)))
                       for nm, v in cur.items() if nm != "third instrument"}
                out[R] = {"curves": {k: v.tolist() for k, v in cur.items()}, "rmse_vs_third_instrument": gap}
                print(f"{name} {r}, anchor {obs[0] if R == 'A' else obs[1]}:", flush=True)
                for nm, v in cur.items():
                    print(f"   {nm:>17}: " + " ".join(f"{x}:{v[np.argmin(abs(G - x))]:+.2f}" for x in SHOW) +
                          (f"   gap {gap[nm]:.2f}" if nm in gap else ""))
            report["datasets"][name]["runs"][r] = out
    stem = "instrument_check" + ("" if sets == ("stare", "chasedb1") else f"_{'-'.join(sets)}") + ("_quick" if a.quick else "")
    paths.results_file(stem + ".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
