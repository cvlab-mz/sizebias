"""Phantom arm with segmenters computed from the rendered image.

Readers A and B are drawn exactly as in sizebias/phantom/cells.py (seeds 2000, blocks 0-9, the four realistic regimes); the
segmenter is computed from the rendered image instead of being drawn by the reader process:
  thr08, thr12  relative local contrast (background by grey closing, 31 px, of the smoothed green channel) above 0.08 or
                0.12 inside the field of view eroded by 15 px; objects of 50 px or fewer removed; holes filled
  frangi        retina/frangi.frangi_segmenter (CLAHE green channel, Frangi, Otsu)
Thresholds were fixed on development images (seeds 101, 102), which are not used in any reported cell.
Endpoints per segmenter and regime: supported-range RMSE against the own-sample target (A) and the pooled target
(Apop) of single-reader binning (cp_A, 12 bins), the instrument (ti), the model (mem2_30) and the combination
(gs_mem2_30); paired block-bootstrap intervals (10,000 draws, seed 0) of cp_A - ti, ti - gs and ti - mem2_30. No
criterion.
  cells    make the cells:  <cache>/imgseg/<seg>/s2000<tag>_c+0.0_b<b>.npz
  fit      ti, mem2_30, gs_mem2_30 per cell (cached in <cache>/imgseg/<seg>/est/)
  summary  results/computed_segmenters.{json,txt}
Usage: python experiments/tableS4_computed_segmenters.py <cells|fit|summary> [--jobs N] [--quick]
  --quick: regime 1.05/0.50, 2 blocks
"""
import argparse, hashlib, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import estimators as E  # noqa: E402
from regime_grid import GRID  # noqa: E402
from cells import target  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
import paths  # noqa: E402

SEED0, NB = 2000, 10
SEGS = ("thr08", "thr12", "frangi")
IMGSEG = SC.CACHE / "imgseg"
RT = {r: t for r, t in REGIMES.items() if r in REALISTIC}
ESTS = ("ti", "mem2_30", "gs_mem2_30")
QUICK = [False]


def seg_thr(ph, t):
    from scipy import ndimage as ndi
    from skimage import morphology
    fov = ndi.binary_erosion(ph["fov"], iterations=15)
    g = ndi.gaussian_filter(ph["img"][..., 1] / 255.0, 0.7)
    gf = np.where(ph["fov"], g, np.median(g[ph["fov"]]))
    bg = ndi.gaussian_filter(ndi.grey_closing(gf, size=(31, 31)), 3)
    rel = (bg - gf) / np.maximum(bg, 1e-3)
    m = morphology.remove_small_objects((rel > t) & fov, max_size=50)
    return ndi.binary_fill_holes(m)


def segmenters(ph):
    from frangi import frangi_segmenter
    return {"thr08": seg_thr(ph, 0.08), "thr12": seg_thr(ph, 0.12), "frangi": frangi_segmenter(ph["img"])}


def make_block(a):
    """Render the block's 24 images once; draw A and B as sizebias/phantom/cells.py; one cell per segmenter."""
    tag, b = a
    fs = {s: IMGSEG / s / f"s{SEED0}{tag}_c+0.0_b{b}.npz" for s in SEGS}
    if all(f.exists() for f in fs.values()):
        return tag, b
    from regime_grid import read_at, width_quantiles, calibration
    from regime_grid import ann_params
    from annotators import draw
    from phantom import render
    wq = width_quantiles()
    cal = calibration()
    mA, mB = (float(x) for x in tag.replace("_mA", "").split("_mB"))
    cal = dict(cal, mA=mA, mB=mB)
    pools = {s: [] for s in SEGS}
    for s in range(SEED0 + 24 * b, SEED0 + 24 * (b + 1)):
        ph = render(s, wq=wq)
        rng = np.random.default_rng(s)
        A, Bm = draw(ph, ann_params(cal, "A"), rng), draw(ph, ann_params(cal, "B"), rng)
        for name, S in segmenters(ph).items():
            r = read_at((A.astype(int) + Bm + S) >= 2, {"A": A, "B": Bm, "S": S}, ph)
            r["img"] = np.full(len(r["W"]), s - SEED0 - 24 * b)
            pools[name].append(r)
    for name, pool in pools.items():
        px = {k: np.concatenate([p[k] for p in pool]) for k in pool[0]}
        f = fs[name]
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.stem + ".part.npz")
        np.savez_compressed(tmp, target=target(px), **px)
        tmp.rename(f)
    return tag, b


def digest(f):
    z = np.load(f)
    h = hashlib.sha256()
    for k in sorted(z.files):
        h.update(k.encode())
        h.update(np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


def _fit(a):
    seg, f, est = a
    E.CACHE = IMGSEG / seg                      # estimator caches per segmenter (est/ under it)
    (E.CACHE / "est").mkdir(parents=True, exist_ok=True)
    out = E.CACHE / "est" / f"{f.stem}__{est}.npy"
    if out.exists():
        return
    px = SC.load(f)[0]
    px["_stem"] = f.stem
    np.save(out, np.asarray(getattr(E, est)(px), float))


def cp_A(px):
    ok = px["oA"] & px["oS"]
    q = np.quantile(px["A"][ok], np.linspace(0, 1, 13))
    k = np.clip(np.searchsorted(q, px["A"][ok], "right") - 1, 0, 11)
    n = np.bincount(k, None, 12)
    return np.interp(GRID, np.bincount(k, px["A"][ok], 12) / n, np.bincount(k, (px["S"] - px["A"])[ok], 12) / n)


def summary():
    rng = np.random.default_rng(0)
    idx = rng.integers(0, NB, (NBOOT, NB))
    res, lines = {"segmenters": {}}, []
    for seg in SEGS:
        res["segmenters"][seg] = {}
        for r, tag in RT.items():
            sc = {}
            for b in range(NB):
                f = IMGSEG / seg / f"s{SEED0}{tag}_c+0.0_b{b}.npz"
                px, tg, sup = SC.load(f, pop=True, same_seed=True)
                cur = {e: np.load(IMGSEG / seg / "est" / f"{f.stem}__{e}.npy") for e in ESTS}
                cur["cp_A"] = cp_A(px)
                for e, c in cur.items():
                    for t in ("A", "Apop"):
                        sc.setdefault((e, t), []).append(float(np.sqrt(np.mean((c - tg[t])[sup] ** 2))))
                sc.setdefault(("bias_range", "A"), []).append(float(np.ptp(tg["A"][sup])))
            e = {}
            for t in ("A", "Apop"):
                v = {k: np.array(sc[(k, t)]) for k in ("cp_A", "ti", "mem2_30", "gs_mem2_30")}
                e[t] = {k: float(x.mean()) for k, x in v.items()}
                for nm, (p, q) in {"cp_minus_ti": ("cp_A", "ti"), "ti_minus_gs": ("ti", "gs_mem2_30"),
                                   "ti_minus_mem": ("ti", "mem2_30")}.items():
                    d = v[p] - v[q]
                    e[t][nm] = {"mean": float(d.mean()), "ci95": interval(d, idx), "blocks_positive": int((d > 0).sum())}
            e["target_range_px"] = float(np.mean(sc[("bias_range", "A")]))
            res["segmenters"][seg][r] = e
            lines.append(f"{seg:7s} {r:>10}: " + "  ".join(
                f"{t}: cp {e[t]['cp_A']:.3f} ti {e[t]['ti']:.3f} mem {e[t]['mem2_30']:.3f} gs {e[t]['gs_mem2_30']:.3f}"
                f" | ti-gs {e[t]['ti_minus_gs']['mean']:+.3f} [{e[t]['ti_minus_gs']['ci95'][0]:+.3f}, "
                f"{e[t]['ti_minus_gs']['ci95'][1]:+.3f}]" for t in ("A", "Apop")) +
                f" | bias range {e['target_range_px']:.2f} px")
    txt = "\n".join(lines)
    print(txt)
    stem = "computed_segmenters_quick" if QUICK[0] else "computed_segmenters"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text(txt + "\n")


def main():
    global RT, NB
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cells", "fit", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, 2 blocks")
    a = ap.parse_args()
    if a.quick:
        QUICK[0] = True
        RT, NB = {"1.05/0.50": RT["1.05/0.50"]}, 2
    pending = [(tag, b) for tag in RT.values() for b in range(NB)]
    if a.cmd == "cells":
        with Pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(make_block, pending), 1):
                print(f"blocks {i}/{len(pending)}", flush=True)
    elif a.cmd == "fit":
        fl = [(s, IMGSEG / s / f"s{SEED0}{tag}_c+0.0_b{b}.npz") for s in SEGS for tag, b in pending]
        with Pool(a.jobs) as p:                       # mem2_30 first: gs_mem2_30 reads its cached curve
            p.map(_fit, [(s, f, e) for s, f in fl for e in ("ti", "mem2_30")], chunksize=1)
            p.map(_fit, [(s, f, "gs_mem2_30") for s, f in fl], chunksize=1)
        print("fit done", flush=True)
    else:
        summary()


if __name__ == "__main__":
    main()
