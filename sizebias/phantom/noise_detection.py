"""Recovery of each reader's noise and detection curves in the phantom.

Truth (the phantom knows W), within the sampled points (majority-mask sampling, so detection is conditional on the
point being sampled, as the model's pi_k are):
- noise SD of reader k: SD of (y_k - W) within quantile bins of W, over points where k matched (the SD removes the
  bin mean, so the bias is not counted as noise). A robust version (1.4826 MAD) is also kept.
- detection of reader k: fraction of sampled points with o_k, within the same bins of W.
Curves are placed at E[w_A | W] (mean A within the W bin), the model's latent scale with anchor A.
Estimators:
- model: MEM2 nu = 30 (anchor A); noise SD = s_k * sqrt(nu / (nu - 2)), detection pi_k, read at the bin locations.
- ti_grubbs: noise of k binned on another reader j (A for B and S; B for A), var_k = Var(y_k | bin) -
  Cov(y_k, y_l | bin) over triple-matched points (Grubbs 1948 moment estimator within instrument bins, the noise
  counterpart of the instrumental estimator). Bin location = mean A within the bin.
- const_grubbs: the same moment estimator over all triple-matched points, one constant SD (constant-noise models,
  e.g. NGSE).
- naive_rate: detection of k = fraction matched within bins of another reader j (A for B and S; B for A), among points
  where j matched.
Scored as RMSE against the truth over bins inside the supported range (5th to 95th percentile of w_A over
triple-matched points), per reader. Model states are cached in <cache>/est/<stem>__mem2_30_state.npz.
Usage: python sizebias/phantom/noise_detection.py "<cell glob>" [--jobs 7] [--out PATH]
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
from mem_model import MEM2  # noqa: E402

CACHE = SC.CACHE
NU = 30.0
KS = ("A", "B", "S")
OTHER = {"A": ("B", "S"), "B": ("A", "S"), "S": ("A", "B")}   # (binning reader j, third reader l)
NB = 30


def state(f):
    out = CACHE / "est" / f"{f.stem}__mem2_30_state.npz"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    px, _, _ = SC.load(f)
    m = MEM2(nu=NU).fit({k: px[k] for k in KS}, {k: px["o" + k] for k in KS}, "A")
    np.savez(out, g=m.g, f=m.f, **{f"a_{k}": m.a[k] for k in KS}, **{f"s_{k}": m.s[k] for k in KS},
             **{f"pi_{k}": m.pi[k] for k in KS})
    return out


def qbins(x, nb=NB):
    e = np.quantile(x, np.linspace(0, 1, nb + 1))
    return np.clip(np.searchsorted(e, x, side="right") - 1, 0, nb - 1)


def mad_sd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def truth(px):
    W, A, oA = px["W"], px["A"], px["oA"]
    kb = qbins(W)
    x = np.array([A[(kb == i) & oA].mean() for i in range(NB)])
    out = {"x": x}
    for k in KS:
        ok = px["o" + k]
        e = px[k] - W
        out[f"sd_{k}"] = np.array([e[(kb == i) & ok].std() for i in range(NB)])
        out[f"rsd_{k}"] = np.array([mad_sd(e[(kb == i) & ok]) for i in range(NB)])
        out[f"det_{k}"] = np.array([ok[kb == i].mean() for i in range(NB)])
    return out


def interp(xq, x, y):
    o = np.argsort(x)
    return np.interp(xq, x[o], y[o])


def baselines(px, xq):
    tri = px["oA"] & px["oB"] & px["oS"]
    out = {}
    for k in KS:
        j, l = OTHER[k]
        yk, yj, yl = px[k][tri], px[j][tri], px[l][tri]
        c = np.cov(yk - yj, yk - yl)[0, 1]
        out[f"const_grubbs_{k}"] = np.full(len(xq), np.sqrt(max(c, 0.0)))
        kb = qbins(yj)
        loc = np.array([px["A"][tri][kb == i].mean() for i in range(NB)])
        v = np.array([np.var(yk[kb == i]) - np.cov(yk[kb == i], yl[kb == i])[0, 1] for i in range(NB)])
        out[f"ti_grubbs_{k}"] = interp(xq, loc, np.sqrt(np.maximum(v, 0.0)))
        mj = px["o" + j]
        kb = qbins(px[j][mj])
        ok = px["o" + k][mj]
        A_ = px["A"][mj]
        oA_ = px["oA"][mj]
        loc = np.array([A_[(kb == i) & oA_].mean() for i in range(NB)])
        out[f"naive_rate_{k}"] = interp(xq, loc, np.array([ok[kb == i].mean() for i in range(NB)]))
    return out


def score(f):
    px, _, _ = SC.load(f)
    z = np.load(state(f))
    tr = truth(px)
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(px["A"][tri], [0.05, 0.95])
    sup = (tr["x"] >= lo) & (tr["x"] <= hi)
    bl = baselines(px, tr["x"])
    rm = lambda d: float(np.sqrt(np.mean(d[sup] ** 2)))
    res = {"n_sup_bins": int(sup.sum())}
    for k in KS:
        mod_sd = interp(tr["x"], z["g"], z[f"s_{k}"]) * np.sqrt(NU / (NU - 2))
        mod_pi = interp(tr["x"], z["g"], z[f"pi_{k}"])
        for tgt in ("sd", "rsd"):
            t = tr[f"{tgt}_{k}"]
            res[f"noise_{tgt}_{k}"] = {"model": rm(mod_sd - t), "ti_grubbs": rm(bl[f"ti_grubbs_{k}"] - t),
                                       "const_grubbs": rm(bl[f"const_grubbs_{k}"] - t),
                                       "truth_mean": float(t[sup].mean())}
        t = tr[f"det_{k}"]
        res[f"det_{k}"] = {"model": rm(mod_pi - t), "naive_rate": rm(bl[f"naive_rate_{k}"] - t),
                           "truth_mean": float(t[sup].mean())}
    return f.name, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glob")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = sorted((CACHE / "curv").glob(a.glob + ".npz"))
    with Pool(a.jobs) as pool:
        pool.map(state, files)
        res = dict(pool.map(score, files))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{len(files)} cells matching {a.glob}; mean RMSE over cells (truth mean in brackets)")
    for key in [f"noise_sd_{k}" for k in KS] + [f"noise_rsd_{k}" for k in KS] + [f"det_{k}" for k in KS]:
        ests = [e for e in res[files[0].name][key] if e != "truth_mean"]
        tm = np.mean([r[key]["truth_mean"] for r in res.values()])
        print(f"  {key:>12} [{tm:.3f}]: " + "  ".join(
            f"{e} {np.mean([r[key][e] for r in res.values()]):.3f}" for e in ests))


if __name__ == "__main__":
    main()
