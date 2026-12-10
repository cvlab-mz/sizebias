"""Ablation of the model's components and two method-comparison comparators in the phantom.

Seeds 2000, blocks 0-9 x curvatures -1.0, +0.5, +1.5 x 5 regimes. Arms: the full model (MEM2 nu = 30) and the model
without detection curves, with constant noise, with a linear bias, with near-Gaussian errors (nu = 1e6); the
linear-bias models of the Taffe type on complete cases (nu = 1e6 and nu = 30) and Deming regression with Grubbs
variances. Each arm is fitted once per cell and its state cached (<cache>/est/<stem>__abl_<arm>.npz). Endpoints:
supported-range RMSE of the segmenter bias curve (targets A, Apop) and, for the model arms, the reader-averaged noise
(robust truth) and detection curve RMSE (sizebias/phantom/noise_detection.py definitions). Paired block bootstrap (10,000
draws, seed 0). A component matters for the bias when the lower bound of (ablated - full) is above 0 in at least 3 of
the 4 realistic regimes.
Input: the cells of sizebias/phantom/cells.py (seeds 2000, at least 10 blocks, curvatures -1.0, +0.5, +1.5, five regimes).
Usage: python experiments/table3_ablation.py [--blocks 10] [--jobs 7] [--curvs ...] [--out PATH] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import noise_detection as CR  # noqa: E402
from mem_model import MEM2  # noqa: E402
from regime_grid import GRID  # noqa: E402
from score_cells import on_grid  # noqa: E402
from table1_phantom_accuracy import REGIMES, REALISTIC, NBOOT, interval  # noqa: E402
import paths  # noqa: E402

CURVS = (-1.0, 0.5, 1.5)
MODEL_ARMS = ("full", "no_det", "homo", "linear", "gauss", "taffe_type", "taffe_robust")
ARMS = MODEL_ARMS + ("deming",)
ABLATED = {"detection": "no_det", "heteroscedasticity": "homo", "nonlinearity": "linear", "t errors": "gauss"}
REF = "gs_mem2_30"


class MEM2X(MEM2):
    """MEM2 with components switched off: det=False (constant detection), het=False (constant noise SD),
    linear=True (bias linear in the latent width)."""

    def __init__(self, det=True, het=True, linear=False, **kw):
        super().__init__(**kw)
        self.det, self.het, self.linear = det, het, linear

    @property
    def Bg(self):
        return self._Bg

    @Bg.setter
    def Bg(self, v):
        self._Bg = np.c_[np.ones_like(self.g), self.g] if self.linear else v

    def _fit_sd(self, P, res, ok, lg):
        if self.het:
            return super()._fit_sd(P, res, ok, lg)
        v = (P * res ** 2).sum() / max(P.sum(), 1e-9)
        return np.full(len(lg), np.sqrt(max(v, 1e-4)))

    def _fit_logit(self, n_hit, n, lg, steps=20):
        if self.det:
            return super()._fit_logit(n_hit, n, lg, steps)
        return np.full(len(lg), np.clip(n_hit.sum() / max(n.sum(), 1e-9), 1e-6, 1 - 1e-6))


def make(arm):
    return {"full": lambda: MEM2(nu=30.0), "no_det": lambda: MEM2X(nu=30.0, det=False),
            "homo": lambda: MEM2X(nu=30.0, het=False), "linear": lambda: MEM2X(nu=30.0, linear=True),
            "gauss": lambda: MEM2X(nu=1e6), "taffe_type": lambda: MEM2X(nu=1e6, linear=True),
            "taffe_robust": lambda: MEM2X(nu=30.0, linear=True)}[arm]()


def state(f, arm):
    out = SC.CACHE / "est" / (f"{f.stem}__mem2_30_state.npz" if arm == "full" else f"{f.stem}__abl_{arm}.npz")
    if out.exists():
        return np.load(out)
    px, _, _ = SC.load(f)
    if arm in ("taffe_type", "taffe_robust"):
        tri = px["oA"] & px["oB"] & px["oS"]
        Y = {k: px[k][tri] for k in "ABS"}
        O = {k: np.ones(tri.sum(), bool) for k in "ABS"}
    else:
        Y, O = {k: px[k] for k in "ABS"}, {k: px["o" + k] for k in "ABS"}
    m = make(arm).fit(Y, O, "A")
    np.savez(out, g=m.g, f=m.f, **{f"a_{k}": m.a[k] for k in "ABS"}, **{f"s_{k}": m.s[k] for k in "ABS"},
             **{f"pi_{k}": m.pi[k] for k in "ABS"}, iters=m.iters)
    return np.load(out)


def deming(px):
    tri = px["oA"] & px["oB"] & px["oS"]
    A, B, S = px["A"][tri], px["B"][tri], px["S"][tri]
    vS = max(np.cov(S - A, S - B)[0, 1], 1e-4)          # constant Grubbs variances
    vA = max(np.cov(A - S, A - B)[0, 1], 1e-4)
    lam = vS / vA
    sxx, syy, sxy = np.var(A), np.var(S), np.cov(A, S)[0, 1]
    beta = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy ** 2)) / (2 * sxy)
    alpha = S.mean() - beta * A.mean()
    return (beta - 1) * GRID + alpha


def fit_job(args):
    f, arm = args
    if arm != "deming":
        state(f, arm)
    return f, arm


def score(f):
    px, tg, sup = SC.load(f, pop=True, same_seed=True)
    tr = CR.truth(px)
    tri = px["oA"] & px["oB"] & px["oS"]
    lo, hi = np.quantile(px["A"][tri], [0.05, 0.95])
    csup = (tr["x"] >= lo) & (tr["x"] <= hi)
    rm = lambda d, s: float(np.sqrt(np.mean(d[s] ** 2)))
    out = {}
    for arm in ARMS:
        if arm == "deming":
            cur = deming(px)
        else:
            z = state(f, arm)
            cur = on_grid(z["g"], z["a_S"])
        r = {t: rm(cur - tg[t], sup) for t in ("A", "Apop")}
        if arm in MODEL_ARMS and "iters" in z.files:
            r["iters"] = int(z["iters"])
        if arm in MODEL_ARMS and arm not in ("taffe_type", "taffe_robust"):
            nz, dt = [], []
            k30 = np.sqrt(30 / 28) if arm != "gauss" else 1.0
            for k in CR.KS:
                nz.append(rm(CR.interp(tr["x"], z["g"], z[f"s_{k}"]) * k30 - tr[f"rsd_{k}"], csup))
                dt.append(rm(CR.interp(tr["x"], z["g"], z[f"pi_{k}"]) - tr[f"det_{k}"], csup))
            r["noise"], r["det"] = float(np.mean(nz)), float(np.mean(dt))
        out[arm] = r
    gs = np.load(SC.CACHE / "est" / f"{f.stem}__{REF}.npy")
    out[REF] = {t: rm(gs - tg[t], sup) for t in ("A", "Apop")}
    return f.name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--curvs", type=float, nargs="+", default=list(CURVS), help="subset of curvatures (tests only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    curvs, regimes = tuple(a.curvs), REGIMES
    if a.quick:
        curvs, regimes, a.blocks = (0.5,), {"1.05/0.50": REGIMES["1.05/0.50"]}, 2
    a.out = a.out or paths.results_file("ablation_quick.json" if a.quick else "ablation.json")
    files = {(r, c, b): SC.CACHE / "curv" / f"s{a.seed}{tag}_c{c:+.1f}_b{b}.npz"
             for r, tag in regimes.items() for c in curvs for b in range(a.blocks)}
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        sys.exit(f"{len(missing)} cells missing in {SC.CACHE / 'curv'}, e.g. {missing[:3]}; make them with sizebias/phantom/cells.py")
    fl = sorted(set(files.values()))
    with Pool(a.jobs) as pool:
        pool.map(SC.job, [(f, REF) for f in fl])
        pool.map(fit_job, [(f, arm) for arm in MODEL_ARMS for f in fl])
        sc = dict(pool.map(score, fl))

    rng = np.random.default_rng(0)
    idx = rng.integers(0, a.blocks, (NBOOT, a.blocks))
    blk = lambda r, arm, key: np.array([np.nanmean([sc[files[(r, c, b)].name][arm].get(key, np.nan) for c in curvs])
                                        for b in range(a.blocks)])   # nanmean: 'iters' may be absent
    res = {"seed0": a.seed, "blocks": a.blocks, "curvatures": list(curvs),
           "nboot": NBOOT, "regimes": {}}
    lines = []
    for r in regimes:
        rr = {"mean": {arm: {k: float(blk(r, arm, k).mean()) for k in sc[files[(r, curvs[0], 0)].name][arm]}
                       for arm in ARMS + (REF,)}, "ablation": {}, "comparators": {}}
        for comp, arm in ABLATED.items():
            rr["ablation"][comp] = {}
            for key in ("A", "Apop", "noise", "det"):
                if key in ("noise", "det") and key not in sc[files[(r, curvs[0], 0)].name][arm]:
                    continue
                d = blk(r, arm, key) - blk(r, "full", key)
                rr["ablation"][comp][key] = {"diff": float(d.mean()), "ci95": interval(d, idx),
                                             "rel": float(d.mean() / blk(r, "full", key).mean())}
            e = rr["ablation"][comp]
            lines.append(f"{r:>10} -{comp:>18} ({arm}): " + "  ".join(
                f"{k} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] ({100 * v['rel']:+.0f}%)"
                for k, v in e.items()))
        for arm in ("taffe_type", "taffe_robust", "deming", "full"):
            rr["comparators"][arm] = {}
            for t in ("A", "Apop"):
                d = blk(r, arm, t) - blk(r, REF, t)
                rr["comparators"][arm][t] = {"gain_of_gs": float(d.mean()), "ci95": interval(d, idx),
                                             "rel": float(d.mean() / blk(r, arm, t).mean())}
            lines.append(f"{r:>10} gs vs {arm:>10}: " + "  ".join(
                f"{t} {v['gain_of_gs']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] ({100 * v['rel']:+.0f}%)"
                for t, v in rr["comparators"][arm].items()) +
                f"   RMSE A: {arm} {rr['mean'][arm]['A']:.3f}, gs {rr['mean'][REF]['A']:.3f}")
        res["regimes"][r] = rr
    realistic = [r for r in REALISTIC if r in regimes]
    for comp in ABLATED:
        n = sum(res["regimes"][r]["ablation"][comp]["A"]["ci95"][0] > 0 for r in realistic)
        res.setdefault("rule", {})[comp] = {"realistic_regimes_met": int(n), "matters_for_bias": bool(n >= 3)}
        lines.append(f"rule {comp}: lower bound > 0 in {n} of {len(realistic)} realistic regimes -> matters for bias: {n >= 3}")
    for comp, key in (("heteroscedasticity", "noise"), ("detection", "det")):
        n = sum(res["regimes"][r]["ablation"][comp][key]["ci95"][0] > 0 for r in realistic)
        res["rule"][comp][f"matters_for_{key}"] = bool(n >= 3)
        lines.append(f"secondary {comp} for {key} curves: lower bound > 0 in {n} of {len(realistic)} -> {n >= 3}")
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"seeds {a.seed}, {a.blocks} blocks x {len(curvs)} curvatures; RMSE px; diff = ablated - full")
    print("\n".join(lines))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
