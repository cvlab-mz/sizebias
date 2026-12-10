"""Generate the phantom cells: pooled readings of readers A and B and a simulated segmenter S on 24 phantom images.

A cell is one block of 24 images (seeds seed0 + 24 b ... seed0 + 24 b + 23) for one noise regime and one curvature c
of the segmenter's true bias, bias(w) = 0.3 + c ((w - 6) / 6)^2 px. Readings are taken at the core points of the
majority mask of A, B and S. Each cell is written to <cache>/curv/s<seed0>[_mA<mA>_mB<mB>]_c<c>_b<block>.npz with the
readings (W, A, B, S, op and their match flags) and the target curve on GRID. Existing cells are skipped.
Noise regime: the calibrated noise scales of readers A and B (configs/phantom/calibration.json), or mA, mB given.
The curvatures are -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, or the list in the environment variable SIZEBIAS_CURVS.
Usage: python sizebias/phantom/cells.py <seed0> [n_blocks] [mA mB]
  e.g. python sizebias/phantom/cells.py 2000 20 1.05 0.50
"""
import os, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from regime_grid import binned, GRID  # noqa: E402
from regime_grid import read_at, width_quantiles, calibration  # noqa: E402
from regime_grid import ann_params  # noqa: E402
from annotators import draw  # noqa: E402
from phantom import render  # noqa: E402
import paths  # noqa: E402

CURVS = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
if os.environ.get("SIZEBIAS_CURVS"):          # e.g. SIZEBIAS_CURVS="-1.0,0.5,1.5"
    CURVS = tuple(float(x) for x in os.environ["SIZEBIAS_CURVS"].split(","))
CACHE = paths.CACHE / "curv"


def target(px):
    okS = px["oS"] & px["oop"]
    tx, ty = binned((px["S"] - px["op"])[okS], px["W"][okS], 30)
    _, oy = binned((px["op"] - px["W"])[okS], px["W"][okS], 30)
    x = tx + oy
    o = np.argsort(x)
    return np.interp(GRID, x[o], ty[o])


def main():
    seed0 = int(sys.argv[1])
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    split = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else None
    tag = f"_mA{split[0]:.2f}_mB{split[1]:.2f}" if split else ""
    CACHE.mkdir(parents=True, exist_ok=True)
    wq = width_quantiles()
    cal = calibration()
    if split:
        cal = dict(cal, mA=split[0], mB=split[1])
    for c in CURVS:
        bias = (lambda cc: (lambda w: 0.3 + cc * ((w - 6.0) / 6.0) ** 2))(c)
        for b in range(nb):
            f = CACHE / f"s{seed0}{tag}_c{c:+.1f}_b{b}.npz"
            if f.exists():
                continue
            pool = []
            for s in range(seed0 + 24 * b, seed0 + 24 * (b + 1)):
                ph = render(s, wq=wq)
                rng = np.random.default_rng(s)
                A, Bm = draw(ph, ann_params(cal, "A"), rng), draw(ph, ann_params(cal, "B"), rng)
                S = draw(ph, dict(g=0.0, c=0.0, tau=0.15, sig=0.1, ell=20.0, p0=0.4, w50=1.9, bias_fn=bias), rng)
                r = read_at((A.astype(int) + Bm + S) >= 2, {"A": A, "B": Bm, "S": S}, ph)
                r["img"] = np.full(len(r["W"]), s - seed0 - 24 * b)
                pool.append(r)
            px = {k: np.concatenate([p[k] for p in pool]) for k in pool[0]}
            np.savez_compressed(f, target=target(px), **px)
            print(f"cached {f.name}: {len(px['W'])} points", flush=True)


if __name__ == "__main__":
    main()
