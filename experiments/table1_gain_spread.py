"""Spread over blocks of the combination's gain over the instrumental estimator in the phantom.

Input: the result of experiments/table1_phantom_accuracy.py (<results>/table1_phantom_accuracy.json), which stores the gain
of every block. Per regime and target: mean, standard deviation over blocks, blocks won, smallest and largest gain.
Checks: the mean and the blocks won equal the stored values; the standard deviation is computed two ways.
Output: <results>/gain_spread.{json,txt}.
Usage: python experiments/table1_gain_spread.py [--jobs N] [--quick]
  --quick: reads phantom_accuracy_quick.json (python experiments/table1_phantom_accuracy.py --quick: regime 1.05/0.50,
           curvature +0.5, 2 blocks). --jobs is accepted for a uniform interface; the script runs serially.
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1, help="accepted for a uniform interface; the script runs serially")
    ap.add_argument("--quick", action="store_true", help="reads the quick result of table1_phantom_accuracy.py (regime 1.05/0.50, curvature +0.5, 2 blocks)")
    a = ap.parse_args()
    f = paths.RESULTS / ("phantom_accuracy_quick.json" if a.quick else "table1_phantom_accuracy.json")
    if not f.exists():
        sys.exit(f"{f} not found. Run first: python experiments/table1_phantom_accuracy.py" + (" --quick" if a.quick else ""))
    P = json.loads(f.read_text())
    res, lines = {"regimes": {}}, []
    for r, rr in P["regimes"].items():
        res["regimes"][r] = {}
        for t in ("A", "Apop"):
            d = rr[t]["gs_mem2_30"]
            g = np.array(d["gain_block"], float)
            n = len(g)
            sd = float(g.std(ddof=1))
            sd_second = float(np.sqrt((np.mean(g ** 2) - g.mean() ** 2) * n / (n - 1)))      # second computation
            won = int((g > 0).sum())
            if abs(g.mean() - d["gain_mean"]) > 1e-12 or won != d["blocks_positive"] or abs(sd - sd_second) > 1e-12:
                sys.exit(f"CHECK FAIL {r} {t}")
            res["regimes"][r][t] = {"blocks": n, "gain_mean": float(g.mean()), "gain_sd": sd, "blocks_won": won,
                                    "gain_min": float(g.min()), "gain_max": float(g.max()),
                                    "rmse_ti_mean": rr[t]["rmse_ti_mean"], "rmse_gs_mean": d["rmse_mean"]}
            lines.append(f"{r:>10} {t:>4}: gain {g.mean():+.4f} px, SD over blocks {sd:.4f}, won {won}/{n}, "
                         f"min {g.min():+.3f}, max {g.max():+.3f}")
    lines.append("CHECK OK: means and blocks won equal the stored values; SD agrees by two computations")
    stem = "gain_spread_quick" if a.quick else "gain_spread"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
