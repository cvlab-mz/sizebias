"""Width reading of a mask at the core centreline pixels of a reference mask.

Core pixels: centreline pixels of the reference mask L (skimage skeletonize) away from skeleton junctions
(crossing number >= 3; radius 2 max(EDT_L(c), EDT_L(j)) + 2), away from endpoints (radius 2 EDT_L(c) + 2) and inside
the field of view of the fundus image eroded by 10 px. A pixel whose reference run reaches either end of its profile
has no w_L and leaves the core. Core pixels depend only on L and the image.

Width: along the normal to the skeleton of L at c (principal axis of skeleton pixels in a 7 x 7 window), both masks
are sampled bilinearly over +-(3 EDT_L(c) + 6) px, with a step of at most 0.25 px, and thresholded at 0.5.
  w_L  length of the reference run through c
  w_P  length of the other mask's run through c, or else of the run nearest to c among those overlapping the
       reference run widened by 1 px; none, or a run reaching the end of the profile: unmatched
Secondary, descriptive: d = 2 x EDT, the other mask read at its nearest skeleton pixel.

The phantom and the retinal analyses call core_pixels and profile_widths with the sampling mask as L, and read
every mask along the same normals.
Usage: python sizebias/width/width.py --label LABEL.png --pred MASK.png --image IMAGE.png [--out widths.npz]
"""
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

FOV_THR, FOV_ERODE = 30, 10                   # field of view: summed RGB above 30, eroded by 10 px
HALF, WIN = 120, 3                            # at least 2 HALF + 1 profile samples; tangent window half-size (7 x 7)
MAX_STEP = 0.25                               # px, largest profile sample step


def crossing_number(sk):
    """Number of 0->1 transitions around the 8-neighbourhood of each skeleton pixel (cyclic order)."""
    p = np.pad(sk, 1).astype(np.int8)
    nb = [p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2], p[1:-1, 0:-2], p[0:-2, 0:-2]]
    cn = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(np.int8) for i in range(8))
    return np.where(sk, cn, 0)


def fov_mask(img):
    """Largest connected bright region of the fundus image, holes filled, eroded by FOV_ERODE px (border = outside)."""
    f = img.astype(np.int32).sum(-1) > FOV_THR
    lab, n = ndi.label(f)
    if n == 0:
        return np.zeros(f.shape, bool)
    f = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    f = ndi.binary_fill_holes(f)
    return ndi.distance_transform_edt(np.pad(f, 1))[1:-1, 1:-1] > FOV_ERODE


def core_pixels(L, img):
    """Core label-centreline pixels (rows, cols) and the label EDT."""
    sk = skeletonize(L)
    eL = ndi.distance_transform_edt(L)
    cn = crossing_number(sk)
    cy, cx = np.nonzero(sk)
    keep = np.ones(len(cy), bool)
    jy, jx = np.nonzero(cn >= 3)
    if len(jy):
        zone = np.zeros(L.shape, bool)              # disks of radius 2 EDT_L(j) + 2 around each junction
        for y, x in zip(jy, jx):
            rj = 2 * eL[y, x] + 2
            r = int(np.ceil(rj))
            y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, L.shape[0]), max(x - r, 0), min(x + r + 1, L.shape[1])
            yy, xx = np.ogrid[y0:y1, x0:x1]
            zone[y0:y1, x0:x1] |= (yy - y) ** 2 + (xx - x) ** 2 <= rj * rj
        dj = ndi.distance_transform_edt(cn < 3)     # distance to the nearest junction pixel
        keep &= ~zone[cy, cx] & (dj[cy, cx] > 2 * eL[cy, cx] + 2)
    end = (cn == 1) | (sk & (cn == 0))
    if end.any():
        de = ndi.distance_transform_edt(~end)
        keep &= de[cy, cx] > 2 * eL[cy, cx] + 2
    keep &= fov_mask(img)[cy, cx]
    return cy[keep], cx[keep], sk, eL


def normals(sk, cy, cx):
    """Unit normal (ny, nx) to the skeleton at each pixel: principal axis of skeleton pixels in the 7 x 7 window."""
    d = np.arange(-WIN, WIN + 1, dtype=float)
    DY, DX = np.meshgrid(d, d, indexing="ij")
    s = sk.astype(float)
    m = {k: ndi.correlate(s, K, mode="constant")[cy, cx]
         for k, K in (("n", np.ones_like(DX)), ("x", DX), ("y", DY), ("xx", DX * DX), ("yy", DY * DY), ("xy", DX * DY))}
    mx, my = m["x"] / m["n"], m["y"] / m["n"]
    cxx, cyy, cxy = m["xx"] / m["n"] - mx ** 2, m["yy"] / m["n"] - my ** 2, m["xy"] / m["n"] - mx * my
    th = 0.5 * np.arctan2(2 * cxy, cxx - cyy)        # tangent angle from the x axis
    return np.cos(th), -np.sin(th)                    # normal (ny, nx) = (cos th, -sin th)


def runs_at(v, pick_center, lo=None, hi=None):
    """Run length along each profile row of v (2 half + 1 samples >= 0.5), with linear interpolation of the 0.5
    crossings. The run through the centre sample if it is foreground; otherwise, if pick_center is False, the
    foreground run nearest the centre among samples in [lo, hi] (sample units).
    Returns (length in samples, found, truncated, left and right crossing positions)."""
    K = v.shape[1]
    half = K // 2
    fg = v >= 0.5
    idx = np.full(len(v), half)
    found = fg[:, half].copy()
    if not pick_center:
        k = np.arange(K)
        cand = fg & (k >= lo[:, None]) & (k <= hi[:, None])
        dist = np.where(cand, np.abs(k - half), K + 1)
        alt = dist.argmin(1)
        use = ~found & cand.any(1)
        idx = np.where(use, alt, idx)
        found = found | use
    start = fg & ~np.concatenate([np.zeros((len(v), 1), bool), fg[:, :-1]], 1)
    rid = np.cumsum(start, 1) * fg
    want = rid[np.arange(len(v)), idx]
    mask = (rid == want[:, None]) & found[:, None]
    left = mask.argmax(1)
    right = K - 1 - mask[:, ::-1].argmax(1)
    trunc = found & ((left == 0) | (right == K - 1))
    r = np.arange(len(v))
    lm = np.clip(left - 1, 0, K - 1)
    rp = np.clip(right + 1, 0, K - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        lpos = np.where(left > 0, lm + (0.5 - v[r, lm]) / (v[r, left] - v[r, lm]), left)
        rpos = np.where(right < K - 1, right + (v[r, right] - 0.5) / (v[r, right] - v[r, rp]), right)
    return np.where(found, rpos - lpos, np.nan), found, trunc, lpos, rpos


def profile_widths(L, P, cy, cx, eL, sk, budget=2_400_000):
    """w_L, w_P (nan if unmatched) and matched flags at the core pixels. The profile spans
    +-(3 EDT_L(c) + 6) px with a sample step of at most MAX_STEP px: pixels are grouped by half-length
    HALF x 2^k samples, so the step stays sub-pixel for the widest vessels too."""
    ny, nx = normals(sk, cy, cx)
    S = 3 * eL[cy, cx] + 6
    level = np.maximum(0, np.ceil(np.log2(np.maximum(S / MAX_STEP / HALF, 1e-9)))).astype(int)
    Lf, Pf = L.astype(np.float64), P.astype(np.float64)
    wL = np.full(len(cy), np.nan)
    wP = np.full(len(cy), np.nan)
    ok = np.zeros(len(cy), bool)
    for lv in np.unique(level):
        half = HALF * 2 ** lv
        t = np.arange(-half, half + 1) / half
        ids = np.nonzero(level == lv)[0]
        chunk = max(500, budget // (2 * half + 1))
        for a in range(0, len(ids), chunk):
            sl = ids[a:a + chunk]
            off = S[sl, None] * t[None]
            Y = cy[sl, None] + off * ny[sl, None]
            X = cx[sl, None] + off * nx[sl, None]
            vL = ndi.map_coordinates(Lf, [Y.ravel(), X.ravel()], order=1, mode="constant", cval=0).reshape(Y.shape)
            vP = ndi.map_coordinates(Pf, [Y.ravel(), X.ravel()], order=1, mode="constant", cval=0).reshape(Y.shape)
            step = S[sl] / half
            nL, fL, tL, lL, rL = runs_at(vL, True)
            lo, hi = np.floor(lL - 1 / step), np.ceil(rL + 1 / step)          # label run widened by 1 px each side
            nP, fP, tP, _, _ = runs_at(vP, False, lo, hi)
            good = fL & ~tL
            wL[sl] = np.where(good, nL * step, np.nan)
            m = good & fP & ~tP
            wP[sl] = np.where(m, nP * step, np.nan)
            ok[sl] = m
    return wL, wP, ok


def edt_widths(L, P, cy, cx, eL):
    """Secondary measure at the core pixels: 2 x EDT at c and at the nearest prediction-skeleton pixel."""
    dL = 2.0 * eL[cy, cx]
    dP = np.full(dL.shape, np.nan)
    m = np.zeros(dL.shape, bool)
    skP = skeletonize(P)
    if skP.any() and len(cy):
        eP = ndi.distance_transform_edt(P)
        dist, (iy, ix) = ndi.distance_transform_edt(~skP, return_indices=True)
        m = dist[cy, cx] <= eL[cy, cx] + 1.0
        dP[m] = 2.0 * eP[iy[cy, cx][m], ix[cy, cx][m]]
    return dL, dP, m


def overlap(L, P):
    skL, skP = skeletonize(L), skeletonize(P)
    s = L.sum() + P.sum()
    dice = 2.0 * (L & P).sum() / s if s else 1.0
    tprec = (skP & L).sum() / skP.sum() if skP.any() else np.nan
    tsens = (skL & P).sum() / skL.sum() if skL.any() else np.nan
    cl = 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) > 0 else 0.0
    return {"dice": float(dice), "tprec": float(tprec), "tsens": float(tsens), "cldice": float(cl)}


def measure_pair(label, pred, img):
    L, P = label.astype(bool), pred.astype(bool)
    cy, cx, sk, eL = core_pixels(L, img)
    wL, wP, m = profile_widths(L, P, cy, cx, eL, sk)
    dL, dP, me = edt_widths(L, P, cy, cx, eL)
    return {"wL": wL, "wP": wP, "matched": m, "dL": dL, "dP": dP, "matched_edt": me,
            "n_skel": int(sk.sum()), **overlap(L, P)}


def read_label(f):
    a = np.array(Image.open(f))
    if a.ndim == 3:
        assert (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all(), f
        a = a[..., 0]
    return a > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="reference mask (PNG, nonzero = vessel)")
    ap.add_argument("--pred", required=True, help="mask to read (PNG, nonzero = vessel)")
    ap.add_argument("--image", required=True, help="fundus image (RGB), for the field of view")
    ap.add_argument("--out", help="optional .npz with the per-pixel readings")
    a = ap.parse_args()
    lab, pr = read_label(a.label), read_label(a.pred)
    img = np.array(Image.open(a.image).convert("RGB"))
    r = measure_pair(lab, pr, img)
    ok = r["matched"]
    print(f"{len(r['wL'])} core pixels, matched {ok.mean():.3f}, Dice {r['dice']:.3f}, "
          f"mean w_L {np.nanmean(r['wL']):.2f} px, mean w_P - w_L {np.mean((r['wP'] - r['wL'])[ok]):+.2f} px")
    if a.out:
        np.savez_compressed(a.out, **{k: r[k] for k in ("wL", "wP", "matched", "dL", "dP", "matched_edt")})


if __name__ == "__main__":
    main()
