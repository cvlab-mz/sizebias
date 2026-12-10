"""Phantom benchmark against NGSE-Corr (correlated and diagonal error covariance), the instrumental estimator and MEM2.

Replicates: 4 image blocks (seeds 400 + 24b ... 423 + 24b) x 3 threshold segmenters (network-like, flat-narrow,
steep), majority-mask sampling, pixel level, CHASE-calibrated noise. Target: E[w_S - w_op | W] (anchor A is
unbiased). NGSE-Corr is fitted on a random subsample of 2,000 complete cases (all three readings present) with
anchor A, and reports the line (u_S - 1) a + v_S.
Usage: python experiments/text_ngse_benchmark.py [--quick]
  --quick: block 0 and the network-like segmenter only
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from regime_grid import binned, rmse, segmenter  # noqa: E402
from regime_grid import read_at, width_quantiles, calibration  # noqa: E402
from regime_grid import ann_params  # noqa: E402
from annotators import draw  # noqa: E402
from phantom import render  # noqa: E402
from mem_model import MEM2  # noqa: E402
from ngse_corr import NGSECorr  # noqa: E402
import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="block 0 and the network-like segmenter only")
    a = ap.parse_args()
    blocks, shapes = (1, ("network-like",)) if a.quick else (4, ("network-like", "flat-narrow", "steep"))
    wq = width_quantiles()
    cal = calibration()
    rows = []
    for b in range(blocks):
        for shape in shapes:
            pool = []
            for s in range(400 + 24 * b, 424 + 24 * b):
                ph = render(s, wq=wq)
                rng = np.random.default_rng(s)
                A, Bm = draw(ph, ann_params(cal, "A"), rng), draw(ph, ann_params(cal, "B"), rng)
                S = segmenter(ph, shape, rng)
                pool.append(read_at((A.astype(int) + Bm + S) >= 2, {"A": A, "B": Bm, "S": S}, ph))
            px = {k: np.concatenate([p[k] for p in pool]) for k in pool[0]}
            okS = px["oS"] & px["oop"]
            tx, ty = binned((px["S"] - px["op"])[okS], px["W"][okS], 30)
            _, oy = binned((px["op"] - px["W"])[okS], px["W"][okS], 30)
            TX = tx + oy                                         # anchor (exact-mask reading) scale
            res = {}
            tri = px["oA"] & px["oB"] & px["oS"]
            d = px["S"] - px["A"]
            q = np.quantile(px["B"][tri], np.linspace(0, 1, 16))
            k = np.clip(np.searchsorted(q, px["B"][tri], side="right") - 1, 0, 14)
            nb = np.bincount(k, None, 15)
            res["third instrument"] = rmse(np.bincount(k, px["A"][tri], 15) / nb, np.bincount(k, d[tri], 15) / nb, TX, ty)
            xs, ys = binned(d[px["oA"] & px["oS"]], px["A"][px["oA"] & px["oS"]])
            res["binned on reference"] = rmse(xs, ys, TX, ty)
            m = MEM2().fit({k_: px[k_] for k_ in "ABS"}, {k_: px["o" + k_] for k_ in "ABS"}, "A")
            res["MEM2"] = rmse(m.g, m.a["S"], TX, ty)
            idx = np.random.default_rng(b).choice(np.nonzero(tri)[0], min(2000, tri.sum()), replace=False)
            Y = np.c_[px["A"][idx], px["B"][idx], px["S"][idx]]
            g = np.linspace(1, 15, 60)
            for nm, diag in (("NGSE-Corr (correlated, as published)", False), ("NGSE (diagonal, RWT-type)", True)):
                n = NGSECorr(diagonal=diag).fit(Y, 0)
                res[nm] = rmse(g, n.bias_line(2, g), TX, ty)
            rows.append({"block": b, "segmenter": shape, **res})
            print(f"b{b} {shape:>13}: " + " | ".join(f"{k_} {v:.3f}" for k_, v in res.items()), flush=True)
    names = [k for k in rows[0] if k not in ("block", "segmenter")]
    print("\nmean: " + " | ".join(f"{k} {np.mean([r[k] for r in rows]):.3f}" for k in names))
    wins = np.bincount(np.argmin([[r[k] for k in names] for r in rows], 1), minlength=len(names))
    print("wins: " + " | ".join(f"{k} {w}" for k, w in zip(names, wins)))
    paths.results_file("ngse_benchmark_quick.json" if a.quick else "text_ngse_benchmark.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
