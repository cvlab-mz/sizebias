"""Calibrate the simulated readers of the phantom to the two-observer statistics of CHASE_DB1 (first pass).

Targets (data_prep/chase_targets.py): the inter-observer curves binned on the reference, the other and the mean width
(6 bins), the SD of the differences and the matched fraction, both directions. The phantom's width range is set to
resemble CHASE_DB1 (log-uniform 1.5 to 20 px). Fitted by Nelder-Mead on a fixed set of phantom images and seeds.
Parameters: tau_abs, tau_rel (per-vessel offset SD = tau_abs + tau_rel * w), sig (along-vessel wobble SD), c_B (B's
absolute convention), and the two miss levels p0_A, p0_B (miss midpoint w50 = 2.5 px for both).
Output: results/calibration_pass1.json. The second pass (sizebias/phantom/calibrate_scales.py) sets the noise scales of A and B.
Usage: python data_prep/chase_targets.py chasedb1; python sizebias/phantom/calibrate.py [n_images] [max_evals]
"""
import json, pathlib, sys

import numpy as np
from scipy.optimize import minimize

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import width as gw  # noqa: E402
from annotators import draw  # noqa: E402
from phantom import render  # noqa: E402
import paths  # noqa: E402

EDGES = (2.0, 3.0, 4.0, 6.0, 8.0)
TARGET = {}                       # filled by load_target() from results/chasedb1_observers.json
DIRS = ("ref=1stHO,other=2ndHO", "ref=2ndHO,other=1stHO")
NAMES = ("<=2", "2-3", "3-4", "4-6", "6-8", ">8")


def load_target():
    f = paths.require(paths.RESULTS / "chasedb1_observers.json", "chasedb1",
                      "CHASE_DB1 observer statistics (run python data_prep/chase_targets.py chasedb1 first)")
    TARGET.update(json.loads(f.read_text()))


def target_vector():
    v = []
    for dkey in DIRS:
        t = TARGET[dkey]
        for b in ("binned_on_ref", "binned_on_oth", "binned_on_mean"):
            v += [t[b][nm]["mean"] for nm in NAMES]
    return np.array(v)


def prm_of(x):
    tau_abs, tau_rel, sig, c_b, p0a, p0b = x
    base = dict(g=0.0, ell=20.0, w50=2.5, sig=abs(sig))
    A = dict(base, c=0.0, tau=None, tau_abs=abs(tau_abs), tau_rel=abs(tau_rel), p0=float(np.clip(p0a, 0, 1)))
    Bp = dict(base, c=c_b, tau=None, tau_abs=abs(tau_abs), tau_rel=abs(tau_rel), p0=float(np.clip(p0b, 0, 1)))
    return A, Bp


def sim_stats(x, phs, seed=7):
    A_p, B_p = prm_of(x)
    rng = np.random.default_rng(seed)
    masks = [(draw(ph, A_p, rng), draw(ph, B_p, rng)) for ph in phs]
    v, sds, mf = [], [], []
    for flip in (False, True):
        R, O, M = [], [], []
        for ph, (A, Bm) in zip(phs, masks):
            Rm, Om = (Bm, A) if flip else (A, Bm)
            r = gw.measure_pair(Rm, Om, ph["img"])
            ok = r["matched"]
            R.append(r["wL"][ok]); O.append(r["wP"][ok]); M.append(ok)
        wr, wo = np.concatenate(R), np.concatenate(O)
        d = wo - wr
        for x_ in (wr, wo, 0.5 * (wr + wo)):
            k = np.searchsorted(EDGES, x_, side="right")
            v += list(np.bincount(k, d, 6) / np.maximum(np.bincount(k, None, 6), 1))
        sds.append(d.std()); mf.append(np.concatenate(M).mean())
    return np.array(v), np.array(sds), np.array(mf)


def loss(x, phs, tv, log):
    v, sd, mf = sim_stats(x, phs)
    t_mf = np.array([TARGET[k]["matched_fraction"] for k in DIRS])
    L = np.mean((v - tv) ** 2) + (np.mean(sd) - 2.07) ** 2 + 4 * np.mean((mf - t_mf) ** 2)
    log.append({"x": [float(a) for a in x], "loss": float(L), "sd": sd.tolist(), "matched": mf.tolist()})
    print(f"  loss {L:.3f}  x {np.round(x, 3)}  sd {np.round(sd, 2)}  matched {np.round(mf, 3)}", flush=True)
    return L


def main(n, maxev):
    load_target()
    phs = [render(s, wmin=1.5, wmax=20) for s in range(101, 101 + n)]
    tv = target_vector()
    log = []
    x0 = np.array([0.6, 0.08, 0.4, 0.0, 0.3, 0.6])
    res = minimize(loss, x0, args=(phs, tv, log), method="Nelder-Mead",
                   options={"maxfev": maxev, "xatol": 0.02, "fatol": 0.005, "initial_simplex": None})
    v, sd, mf = sim_stats(res.x, phs)
    out = {"x": res.x.tolist(), "loss": float(res.fun), "params": dict(zip(
        ["tau_abs", "tau_rel", "sig", "c_B", "p0_A", "p0_B"], res.x.tolist())), "sd": sd.tolist(),
        "matched": mf.tolist(), "sim_curves": v.tolist(), "target_curves": tv.tolist(), "log": log}
    paths.results_file("calibration_pass1.json").write_text(json.dumps(out, indent=1))
    print("best", np.round(res.x, 3), "loss", round(res.fun, 3))
    for i, dkey in enumerate(DIRS):
        for j, b in enumerate(("ref", "other", "mean")):
            s = slice(18 * i + 6 * j, 18 * i + 6 * j + 6)
            print(f"  {dkey:>22} on {b:>5}: sim " + " ".join(f"{a:+.2f}" for a in v[s]) +
                  " | CHASE " + " ".join(f"{a:+.2f}" for a in tv[s]))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 60)
