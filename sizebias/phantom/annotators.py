"""Simulated readers (and, with bias_fn, a simulated segmenter) for the phantom: each redraws every vessel from its
true centreline with a perturbed width profile, w_ann(s) = w(s) * (1 + g) + c + u_v + eta_v(s), then rasterises it like the reference (SS x
supersampling, coverage >= 0.5). Here g is a relative convention, c an absolute convention, u_v ~ N(0, tau^2) a
per-vessel offset (tau fixed, or tau_abs + tau_rel * median vessel width), and eta_v(s) a smooth along-vessel
wobble with SD sig and correlation length ell (px). Each vessel is
skipped with probability miss(w) = p0 / (1 + exp((median w - w50) / 0.3)).
Optional keys: tail_df (Student-t offsets), shared (vessel id -> offset added for every instrument), bias_fn
(width-dependent bias, used to simulate a segmenter by redrawing).
"""
import pathlib
import sys

import numpy as np
from scipy import ndimage as ndi

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from phantom import SS  # noqa: E402


def draw(ph, prm, rng):
    H = ph["H"]
    occ = np.zeros((H * SS, H * SS), bool)
    for v in ph["vessels"]:
        pts, w = v["pts"], v["w"]
        if rng.uniform() < prm["p0"] / (1 + np.exp((np.median(w) - prm["w50"]) / 0.3)):
            continue
        n = len(pts)
        eta = ndi.gaussian_filter1d(rng.normal(0, 1, n), prm["ell"] * 4)      # 4 samples per px along the line
        eta *= prm["sig"] / max(eta.std(), 1e-9)
        tau = prm["tau"] if prm.get("tau") is not None else prm["tau_abs"] + prm["tau_rel"] * np.median(w)
        df = prm.get("tail_df")                     # stress test: Student-t per-vessel offsets, scaled to SD tau
        u = tau * (rng.standard_t(df) * np.sqrt((df - 2) / df) if df else rng.normal())
        u += prm.get("shared", {}).get(v["id"], 0.0)   # stress test: offset shared by every instrument on this vessel
        bias = prm["bias_fn"](w) if prm.get("bias_fn") else 0.0   # width-dependent bias (simulated segmenter)
        wa = np.maximum(w * (1 + prm["g"]) + prm["c"] + bias + u + eta, 0.3)
        pad = wa.max() / 2 + 3
        y_lo, y_hi = int(max(pts[:, 0].min() - pad, 0)), int(min(pts[:, 0].max() + pad + 1, H))
        x_lo, x_hi = int(max(pts[:, 1].min() - pad, 0)), int(min(pts[:, 1].max() + pad + 1, H))
        h, wd = (y_hi - y_lo) * SS, (x_hi - x_lo) * SS
        cl = np.zeros((h, wd), bool)
        iy = np.clip(((pts[:, 0] - y_lo) * SS).astype(int), 0, h - 1)
        ix = np.clip(((pts[:, 1] - x_lo) * SS).astype(int), 0, wd - 1)
        cl[iy, ix] = True
        hw = np.zeros((h, wd))
        hw[iy, ix] = wa * SS / 2
        d, (ny, nx) = ndi.distance_transform_edt(~cl, return_indices=True)
        occ[y_lo * SS:y_hi * SS, x_lo * SS:x_hi * SS] |= d <= hw[ny, nx]
    return (occ.reshape(H, SS, H, SS).mean((1, 3)) >= 0.5) & ph["fov"]
