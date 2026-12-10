"""Rank segmenters on the four retinal datasets without ground truth (descriptive).

Segmenters (masks in data/masks/<set>/<segmenter>/<stem>_mask.png): the four networks dice1, dice2, cbdice1, cbdice2;
dice1 at input scale 0.75x and 1.33x (dice1_scale0.75, dice1_scale1.33); dice1's probability map thresholded at 0.3
and 0.7 instead of 0.5 (dice1_thr0.3, dice1_thr0.7); the Frangi filter (frangi; written by sizebias/retina/frangi.py).
Roles as fixed (A = the noisier observer, table7_retina.ANCHOR).
Rankers as in the phantom: common practice on A, on B, on the consensus (12 quantile bins), the instrumental estimator,
MEM2 nu = 30, the combination. Ranking quantity: mean |a_S| over the dataset's supported range of A (5th-95th
percentile of A over triple-read points), on A's scale. Image bootstrap B = 30 (seed 20261112): rank probabilities
per ranker. Readings cached in <cache>/ranking_retina/<set>_<segmenter>.npz.
Usage: python experiments/table7_retina_ranking.py [--sets ...] [--segs ...] [--boot 30] [--jobs 2] [--quick]
  --quick: STARE only, segmenters frangi and dice1, 2 resamples.
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import real_data as RD  # noqa: E402
import table7_retina as RB  # noqa: E402
import estimators as E  # noqa: E402
import paths  # noqa: E402

CACHE = paths.CACHE
SEGS = ("dice1", "dice2", "cbdice1", "cbdice2", "dice1_scale0.75", "dice1_scale1.33", "dice1_thr0.3", "dice1_thr0.7",
        "frangi")
RANKERS = ("cp_A", "cp_B", "cp_cons", "ti", "mem2_30", "gs_mem2_30")
SETS = ("stare", "chasedb1", "drive", "fovea")
NBOOT, SEED = 30, 20261112


def seg_path(name, seg, stem):
    return RD.mask_path(name, seg, stem)


def readings(a):
    name, seg = a
    out = CACHE / "ranking_retina" / f"{name}_{seg}.npz"
    if out.exists():
        z = np.load(out)
        return name, seg, {k: z[k] for k in z.files}
    items, obs = RD.load(name, False, ())                   # images and observers; the segmenter mask is read below
    a_, _ = RB.ANCHOR[name]
    rows = []
    for i, (stem, img, R1, R2, _) in enumerate(items):
        rA, rB = (R1, R2) if obs[0] == a_ else (R2, R1)
        S = np.array(Image.open(seg_path(name, seg, stem))) > 0
        r = RD.read(img, rA, rB, S)
        r["img"] = np.full(len(r["A"]), i)
        rows.append(r)
    px = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **px)
    return name, seg, px


def _cp(px, ref, grid):
    if ref == "cons":
        ok = px["oA"] & px["oB"] & px["oS"]
        x = 0.5 * (px["A"] + px["B"])[ok]
    else:
        ok = px["o" + ref] & px["oS"]
        x = px[ref][ok]
    d = px["S"][ok] - x
    q = np.quantile(x, np.linspace(0, 1, 13))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, 11)
    n = np.bincount(k, None, 12)
    xs, ys = np.bincount(k, x, 12) / n, np.bincount(k, d, 12) / n
    o = np.argsort(xs)
    return np.interp(grid, xs[o], ys[o])


def quantities(px):
    """Ranking quantity per ranker on the estimators' GRID (2-14 px)."""
    grid = E.GRID
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(px["A"][tri], [0.05, 0.95])
    sup = (grid >= lo) & (grid <= hi)
    p = dict(px, _stem=None)
    cur = {r: _cp(px, r[3:], grid) for r in ("cp_A", "cp_B", "cp_cons")}
    cur["ti"] = E.ti(p)
    cur["mem2_30"] = E.mem2_30(p)
    E._cached = lambda q, nm: cur[nm]                     # gs reads the model curve just fitted, not a file cache
    cur["gs_mem2_30"] = E.gs_mem2_30(p)
    return {r: float(np.mean(np.abs(cur[r][sup]))) for r in RANKERS}


def job(a):
    name, seg, b = a
    px = readings((name, seg))[2]
    if b >= 0:
        n = int(px["img"].max()) + 1
        idx = np.random.default_rng([SEED, b]).integers(0, n, n)
        parts = []
        for j, i in enumerate(idx):
            m = px["img"] == i
            parts.append({k: (np.full(m.sum(), j) if k == "img" else v[m]) for k, v in px.items()})
        px = {k: np.concatenate([q[k] for q in parts]) for k in px}
    return name, seg, b, quantities(px)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--segs", default=",".join(SEGS))
    ap.add_argument("--boot", type=int, default=NBOOT)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="STARE only, segmenters frangi and dice1, 2 resamples")
    a = ap.parse_args()
    if a.quick:
        a.sets, a.segs, a.boot = "stare", "frangi,dice1", 2
    sets, segs = a.sets.split(","), a.segs.split(",")
    for n in sets:
        RD.require(n)
        for s in segs:
            paths.require(RD.MASKS / n / s, n, f"masks of segmenter {s} (data/masks/{n}/{s}/<stem>_mask.png)"
                          + ("; write them with python sizebias/retina/frangi.py" if s == "frangi" else ""))
    with Pool(a.jobs) as p:
        p.map(readings, [(n, s) for n in sets for s in segs], chunksize=1)
        res = p.map(job, [(n, s, b) for n in sets for s in segs for b in range(-1, a.boot)], chunksize=1)
    out, lines = {"datasets": {}}, []
    for n in sets:
        pt = {s: q for n_, s, b, q in res if n_ == n and b < 0}
        bs = {s: [q for n_, s_, b, q in res if n_ == n and s_ == s and b >= 0] for s in segs}
        d = {"point": pt, "rank_probability": {}}
        for r in RANKERS:
            order = sorted(segs, key=lambda s: pt[s][r])
            ranks = np.array([[sorted(segs, key=lambda s: bs[s][k][r]).index(s) for s in segs] for k in range(a.boot)])
            d["rank_probability"][r] = {s: np.bincount(ranks[:, i], minlength=len(segs)).tolist() for i, s in enumerate(segs)}
            lines.append(f"{n:>8} {r:>10}: " + " < ".join(f"{s}({pt[s][r]:.2f}; top {np.mean(ranks[:, segs.index(s)] == 0):.2f})"
                                                        for s in order))
        oa = [sorted(segs, key=lambda s: pt[s]["cp_A"]).index(s) for s in segs]
        ob = [sorted(segs, key=lambda s: pt[s]["cp_B"]).index(s) for s in segs]
        from scipy.stats import kendalltau
        d["tau_cpA_vs_cpB"] = float(kendalltau(oa, ob).statistic)
        lines.append(f"{n:>8} Kendall tau, common-practice order on observer A vs on observer B: {d['tau_cpA_vs_cpB']:+.2f}")
        out["datasets"][n] = d
    stem = "ranking_retina" + ("_quick" if a.quick else "")
    paths.results_file(stem + ".json").write_text(json.dumps(out, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
