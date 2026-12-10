"""Shared pieces of the phantom experiments.

- GRID: the evaluation grid of bias curves, 2 to 14 px in 50 points.
- binned(d, x, nq): bin means of x and d in nq quantile bins of x.
- rmse(xs, ys, tx, ty): RMSE between two curves interpolated on GRID.
- SEGMENTERS, segmenter(ph, shape, rng): threshold segmenters with a known width bias.
- read_at(C, masks, ph): width readings of each mask, and of the exact reference mask, at the core points of the
  sampling mask C along C's normals.
- ann_params(cal, which): simulated reader parameters of reader A or B from the calibration.
- width_quantiles(), calibration(): the phantom parameters in phantom/params/.
"""
import json
import pathlib
import sys

import numpy as np
from scipy import ndimage as ndi

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import width as gw  # noqa: E402

RES = ROOT / "configs" / "phantom"
GRID = np.linspace(2, 14, 50)
SEGMENTERS = {   # threshold level on the blurred coverage as a function of true width: sets the segmenter's bias
    "network-like": lambda W: 0.5 - 0.25 * np.exp(-W / 2.5) + 0.04 * (W > 6),
    "flat-narrow": lambda W: 0.62 + 0 * W,
    "steep": lambda W: 0.25 + 0.30 * (1 - np.exp(-W / 5)),
}


def width_quantiles():
    """Quantiles of the vessel width distribution the phantom draws from (CHASE_DB1 core pixels)."""
    return json.loads((RES / "width_quantiles.json").read_text())["quantiles"]


def calibration():
    """Calibrated reader parameters (base noise, noise scales mA and mB, offsets and miss levels)."""
    return json.loads((RES / "calibration.json").read_text())["params"]


def segmenter(ph, shape, rng):
    W = np.nan_to_num(ph["wtrue"], nan=8.0)
    c = ndi.gaussian_filter(ph["cov"], 0.8)
    jit = ndi.gaussian_filter(rng.normal(0, 1, c.shape), 4)
    jit *= 0.06 / jit.std()
    m = (c >= SEGMENTERS[shape](W) + jit) & ph["fov"]
    thin = [v["id"] for v in ph["vessels"] if np.median(v["w"]) < 1.9 and rng.uniform() < 0.4]
    return m & ~np.isin(ph["vid"], thin) if thin else m


def binned(d, x, nq=15):
    q = np.quantile(x, np.linspace(0, 1, nq + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nq - 1)
    n = np.bincount(k, None, nq)
    return np.bincount(k, x, nq) / n, np.bincount(k, d, nq) / n


def rmse(xs, ys, tx, ty):
    o = np.argsort(xs)
    return float(np.sqrt(np.mean((np.interp(GRID, xs[o], ys[o]) - np.interp(GRID, tx, ty)) ** 2)))


def read_at(C, masks, ph):
    """Width readings of each mask, and of the exact reference, at the core points of C along C's normals."""
    cy, cx, sk, eL = gw.core_pixels(C, ph["img"])
    out = {"W": ph["wtrue"][cy, cx], "cy": cy.astype(float), "cx": cx.astype(float)}
    for k, M in dict(masks, op=ph["ref"]).items():
        _, wk, mk = gw.profile_widths(C, M, cy, cx, eL, sk)
        out[k], out["o" + k] = np.where(mk, wk, np.nan), mk
    ok = np.isfinite(out["W"]) & out["oop"]
    return {k: v[ok] for k, v in out.items()}


def ann_params(cal, which, **extra):
    m = cal["mA"] if which == "A" else cal["mB"]
    p = dict(c=0.0 if which == "A" else cal["c_B"], p0=cal["p0_A"] if which == "A" else cal["p0_B"], g=0.0, ell=20.0,
             w50=2.5, tau=None, tau_abs=cal["tau_abs"] * m, tau_rel=cal["tau_rel"] * m, sig=cal["sig"] * m)
    p.update(extra)
    return p
