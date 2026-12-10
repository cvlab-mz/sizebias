"""Sensitivity of the LIDC-IDRI point estimates to the tuning choices, on the primary sample.

One factor at a time from the defaults (nu 4, spline df 6, 15 instrument bins, 12 common-practice bins), plus an EM
convergence check (iteration cap 300 against 600).
Outputs, per variant: robust reader-average bias at 6, 8, 10, 15 mm; consensus-mask curve minus that model; RMSE of the
instrument against the nu = 30 model on R1's scale over the supported range.
Usage: python experiments/tableS6_lidc_tuning.py [--crops DIR] [--jobs 4] [--quick]
  --quick: the default and the nu = 30 variant only.
Output: <results>/lidc_tuning.{json,txt}
"""
import argparse
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table8_lidc as L  # noqa: E402
from lidc_read import load, CROPS  # noqa: E402
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

VARIANTS = [("default", {}),
            ("nu8", {"nu": 8.0}), ("nu30", {"nu": 30.0}),
            ("df5", {"df": 5}), ("df8", {"df": 8}),
            ("ti10", {"nb_ti": 10}), ("ti20", {"nb_ti": 20}),
            ("cp8", {"nb_cp": 8}), ("cp16", {"nb_cp": 16}),
            ("iters600", {"iters": 600})]
_G = {}


def _fit(px, anchor, nu, df, iters):
    Y = {k: np.where(px["o" + k], px[k], np.nan) for k in L.INST}
    O = {k: px["o" + k].astype(bool) for k in L.INST}
    return MEM2(nu=nu, df=df, grid=L.GRID_MM.copy()).fit(Y, O, anchor, iters=iters)


def variant(item):
    name, v = item
    px, sup = _G["px"], _G["sup"]
    nu, df, iters = v.get("nu", 4.0), v.get("df", 6), v.get("iters", 300)
    L.NB_TI, L.NB_CP = v.get("nb_ti", 15), v.get("nb_cp", 12)
    m = _fit(px, "R1", nu, df, iters)
    m30 = _fit(px, "R1", 30.0, df, iters)
    ra = L.ra_curve(m)
    cps = L.cp_curves(px)
    xb, yb, _, _ = L.ti(px, "R1", "R2")
    c_ti, c_m = L._on(xb, yb), L.anchor_curve(m30)
    w = L._in(sup) & np.isfinite(c_ti) & np.isfinite(c_m)
    return name, {"bias_ra_at": L._at(ra, sup), "cpC50_minus_model_at": L._at(cps["cp_C50"] - ra, sup),
                  "ti_vs_nu30_rmse": float(np.sqrt(np.mean((c_ti - c_m)[w] ** 2)))}


def _init(px, sup):
    _G.update(px=px, sup=sup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default=str(CROPS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="the default and the nu = 30 variant only")
    a = ap.parse_args()
    variants = [v for v in VARIANTS if v[0] in ("default", "nu30")] if a.quick else VARIANTS
    px, info = load(a.crops)
    sup = L.support(px)
    with Pool(a.jobs, initializer=_init, initargs=(px, sup)) as p:
        res = dict(p.map(variant, variants))
    lines = [f"LIDC-IDRI tuning sensitivity, primary sample {info}; supported range {sup[0]:.2f}-{sup[1]:.2f} mm",
             "variant | robust bias at 6/8/10/15 mm | consensus minus model at 6/8/10/15 mm | ti vs nu30 RMSE"]
    f = lambda v: " ".join("  --  " if x is None else f"{x:+.3f}" for x in v[1:5])
    for name, _ in variants:
        r = res[name]
        lines.append(f"{name:9s} | {f(r['bias_ra_at'])} | {f(r['cpC50_minus_model_at'])} | {r['ti_vs_nu30_rmse']:.3f}")
    txt = "\n".join(lines)
    print(txt)
    stem = "lidc_tuning" + ("_quick" if a.quick else "")
    paths.results_file(stem + ".json").write_text(json.dumps({"info": info, "supported": sup, "sizes": L.SIZES,
                                                              "variants": res}, indent=1))
    paths.results_file(stem + ".txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
