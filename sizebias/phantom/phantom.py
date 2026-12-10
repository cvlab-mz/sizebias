"""Vessel phantom with known widths (CPU).

Each image holds N vessels (straight, arc or cubic Bezier) with a linear width taper, inside a disc field of view.
Rendering is done at SS x the output resolution and block-averaged, so `cov` is each pixel's area coverage and
`ref = cov >= 0.5` is the reference mask. `vessels` holds each centreline and its width profile, so simulated
readers can redraw the vessels (`annotators.py`).
`wtrue` gives, at every pixel, the true width of the nearest centreline point
(from the vessel nearest to that pixel), used to read the truth at core pixels.
The image is fundus-like: radial illumination, smooth texture, vessel darkening proportional to the Gaussian-blurred
coverage, with contrast rising with width, and noise.
"""
import numpy as np
from scipy import ndimage as ndi

SS = 4


def _bezier(p, n):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p[0] + 3 * ((1 - t) ** 2) * t * p[1] + 3 * (1 - t) * (t ** 2) * p[2] + (t ** 3) * p[3]


def _centreline(rng, H, R, cy, cx):
    """One vessel centreline as dense points (y, x) at output resolution, roughly 0.25 px apart."""
    L = rng.uniform(150, 0.9 * R)
    kind = rng.choice(["line", "arc", "bezier"], p=[0.25, 0.25, 0.5])
    a = rng.uniform(0, 2 * np.pi)
    r0 = R * np.sqrt(rng.uniform(0, 0.8))
    y0, x0 = cy + r0 * np.sin(a), cx + r0 * np.cos(a)
    th = rng.uniform(0, 2 * np.pi)
    n = int(L * 4)
    if kind == "line":
        s = np.linspace(0, L, n)
        pts = np.stack([y0 + s * np.sin(th), x0 + s * np.cos(th)], 1)
    elif kind == "arc":
        rc = rng.uniform(100, 600)
        sweep = L / rc * rng.choice([-1, 1])
        phi = th + np.linspace(0, sweep, n)
        yc, xc = y0 - rc * np.cos(th), x0 + rc * np.sin(th)
        pts = np.stack([yc + rc * np.cos(phi), xc - rc * np.sin(phi)], 1)
    else:
        d = np.array([np.sin(th), np.cos(th)])
        nrm = np.array([d[1], -d[0]])
        ctrl = np.array([[y0, x0]]) + np.outer([0, L / 3, 2 * L / 3, L], d) + np.outer(rng.uniform(-L / 4, L / 4, 4), nrm)
        pts = _bezier(ctrl, n)
    return pts


def render(seed, H=768, nves=30, wmin=1.0, wmax=16.0, psf=0.9, noise=0.012, wq=None):
    """wq: optional width quantiles (101 values); vessel start widths are then drawn from that distribution
    instead of log-uniform on [wmin, wmax]."""
    rng = np.random.default_rng(seed)
    cy = cx = H / 2
    R = 0.47 * H
    Hs = H * SS
    occ = np.zeros((Hs, Hs), bool)
    dist_all = np.full((H, H), np.inf)
    wtrue = np.full((H, H), np.nan)
    vid = np.full((H, H), -1)
    yy, xx = np.mgrid[0:H, 0:H]
    contrast_img = np.zeros((H, H))
    vessels = []
    for v in range(nves):
        pts = _centreline(rng, H, R, cy, cx)
        inside = (pts[:, 0] - cy) ** 2 + (pts[:, 1] - cx) ** 2 < (R - 5) ** 2
        pts = pts[inside]
        if len(pts) < 200:
            continue
        if wq is None:
            w0 = np.exp(rng.uniform(np.log(wmin), np.log(wmax)))
        else:
            w0 = max(float(np.interp(rng.uniform(), np.linspace(0, 1, len(wq)), wq)), 1.0)
        w1 = w0 * rng.uniform(0.7, 1.0)
        w = np.linspace(w0, w1, len(pts))
        vessels.append({"id": v, "pts": pts, "w": w})
        # high-resolution rasterisation in the vessel's bounding box
        pad = w.max() / 2 + 3
        y_lo, y_hi = int(max(pts[:, 0].min() - pad, 0)), int(min(pts[:, 0].max() + pad + 1, H))
        x_lo, x_hi = int(max(pts[:, 1].min() - pad, 0)), int(min(pts[:, 1].max() + pad + 1, H))
        h, wd = (y_hi - y_lo) * SS, (x_hi - x_lo) * SS
        cl = np.zeros((h, wd), bool)
        iy = np.clip(((pts[:, 0] - y_lo) * SS).astype(int), 0, h - 1)
        ix = np.clip(((pts[:, 1] - x_lo) * SS).astype(int), 0, wd - 1)
        cl[iy, ix] = True
        hw = np.zeros((h, wd))
        hw[iy, ix] = w * SS / 2
        d, (ny, nx) = ndi.distance_transform_edt(~cl, return_indices=True)
        occ_v = d <= hw[ny, nx]
        occ[y_lo * SS:y_hi * SS, x_lo * SS:x_hi * SS] |= occ_v
        # output-resolution nearest-centreline width, for reading the truth
        ys, xs = (np.arange(y_hi - y_lo) + 0.5) * SS - 0.5, (np.arange(x_hi - x_lo) + 0.5) * SS - 0.5   # patch-relative
        sub_d = d[np.clip(ys.astype(int), 0, h - 1)][:, np.clip(xs.astype(int), 0, wd - 1)] / SS
        sub_w = (2 * hw[ny, nx] / SS)[np.clip(ys.astype(int), 0, h - 1)][:, np.clip(xs.astype(int), 0, wd - 1)]
        blk = (slice(y_lo, y_hi), slice(x_lo, x_hi))
        closer = sub_d < dist_all[blk]
        dist_all[blk] = np.where(closer, sub_d, dist_all[blk])
        wtrue[blk] = np.where(closer, sub_w, wtrue[blk])
        vid[blk] = np.where(closer, v, vid[blk])
        c = 0.10 + 0.22 * (1 - np.exp(-w0 / 6))        # contrast rises with width
        cov_v = occ_v.reshape(h // SS, SS, wd // SS, SS).mean((1, 3))
        contrast_img[blk] = np.maximum(contrast_img[blk], c * cov_v)
    cov = occ.reshape(H, SS, H, SS).mean((1, 3))
    fov = (yy - cy) ** 2 + (xx - cx) ** 2 < R ** 2
    illum = 0.55 + 0.25 * (1 - ((yy - cy) ** 2 + (xx - cx) ** 2) / R ** 2)
    tex = ndi.gaussian_filter(rng.normal(0, 1, (H, H)), 12) * 0.6
    g = illum * (1 + 0.04 * tex) - ndi.gaussian_filter(contrast_img, psf) * illum
    g = g + rng.normal(0, noise, (H, H))
    g = np.where(fov, g, 0.0)
    img = np.stack([np.clip(1.6 * g, 0, 1), np.clip(g, 0, 1), np.clip(0.45 * g, 0, 1)], -1)
    return {"img": (img * 255).astype(np.uint8), "cov": cov, "ref": cov >= 0.5, "wtrue": wtrue,
            "vid": vid, "fov": fov, "vessels": vessels, "H": H}
