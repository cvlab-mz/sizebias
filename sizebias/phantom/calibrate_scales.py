"""Calibrate the phantom readers, second pass: separate noise scales for reader A (CHASE_DB1 1stHO) and B (2ndHO).

Base noise from the first pass (results/calibration_pass1.json: tau_abs, tau_rel, sig). A's noise is scaled by mA
and B's by mB over a grid, keeping c_B and the miss levels of the first pass. Same loss as sizebias/phantom/calibrate.py. The
phantom vessel widths are drawn from the CHASE_DB1 core-pixel width quantiles (configs/phantom/width_quantiles.json).
Output: results/calibration.json ("params" is the content of configs/phantom/calibration.json).
Usage: python sizebias/phantom/calibrate_scales.py
"""
import json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import calibrate as cb  # noqa: E402
from phantom import render  # noqa: E402
from regime_grid import width_quantiles  # noqa: E402
import paths  # noqa: E402


def sim(mA, mB, base, phs):
    A_p = dict(g=0.0, ell=20.0, w50=2.5, c=0.0, tau=None, p0=base["p0_A"],
               tau_abs=base["tau_abs"] * mA, tau_rel=base["tau_rel"] * mA, sig=base["sig"] * mA)
    B_p = dict(g=0.0, ell=20.0, w50=2.5, c=base["c_B"], tau=None, p0=base["p0_B"],
               tau_abs=base["tau_abs"] * mB, tau_rel=base["tau_rel"] * mB, sig=base["sig"] * mB)
    rng = np.random.default_rng(7)
    masks = [(cb.draw(ph, A_p, rng), cb.draw(ph, B_p, rng)) for ph in phs]
    v, sds, mf = [], [], []
    for flip in (False, True):
        R, O, M = [], [], []
        for ph, (A, Bm) in zip(phs, masks):
            Rm, Om = (Bm, A) if flip else (A, Bm)
            r = cb.gw.measure_pair(Rm, Om, ph["img"])
            ok = r["matched"]
            R.append(r["wL"][ok]); O.append(r["wP"][ok]); M.append(ok)
        wr, wo = np.concatenate(R), np.concatenate(O)
        d = wo - wr
        for x_ in (wr, wo, 0.5 * (wr + wo)):
            k = np.searchsorted(cb.EDGES, x_, side="right")
            v += list(np.bincount(k, d, 6) / np.maximum(np.bincount(k, None, 6), 1))
        sds.append(d.std()); mf.append(np.concatenate(M).mean())
    return np.array(v), np.array(sds), np.array(mf)


def main():
    cb.load_target()
    first = paths.require(paths.RESULTS / "calibration_pass1.json", "chasedb1",
                          "First calibration pass (run python sizebias/phantom/calibrate.py first)")
    base = {k: (abs(v) if k != "c_B" else v) for k, v in json.loads(first.read_text())["params"].items()}
    wq = width_quantiles()
    phs = [render(s, wq=wq) for s in range(101, 109)]
    tv = cb.target_vector()
    t_mf = np.array([cb.TARGET[k]["matched_fraction"] for k in cb.DIRS])
    rows = []
    for mA in (0.8, 1.1, 1.4, 1.7, 2.0):
        for mB in (0.1, 0.25, 0.4, 0.6):
            v, sd, mf = sim(mA, mB, base, phs)
            L = float(np.mean((v - tv) ** 2) + (np.mean(sd) - 2.07) ** 2 + 4 * np.mean((mf - t_mf) ** 2))
            rows.append({"mA": mA, "mB": mB, "loss": L, "sd": sd.tolist(), "matched": mf.tolist(), "curves": v.tolist()})
            print(f"  mA {mA:.1f} mB {mB:.1f}: loss {L:.3f} sd {np.round(sd, 2)} matched {np.round(mf, 3)}", flush=True)
    best = min(rows, key=lambda r: r["loss"])
    out = {"base": base, "grid": rows, "best": best,
           "params": dict(base, mA=best["mA"], mB=best["mB"])}
    paths.results_file("calibration.json").write_text(json.dumps(out, indent=1))
    v = np.array(best["curves"])
    print("best", best["mA"], best["mB"], round(best["loss"], 3))
    for i, dkey in enumerate(cb.DIRS):
        for j, b in enumerate(("ref", "other", "mean")):
            s = slice(18 * i + 6 * j, 18 * i + 6 * j + 6)
            print(f"  {dkey:>22} on {b:>5}: sim " + " ".join(f"{a:+.2f}" for a in v[s]) +
                  " | CHASE " + " ".join(f"{a:+.2f}" for a in tv[s]))


if __name__ == "__main__":
    main()
