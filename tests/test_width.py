"""Synthetic checks of the width reader (sizebias/width/width.py): profile widths on odd, even, oblique and wide bars, the
2 x EDT parity flaw the profile reading avoids, matching rules, junction, endpoint and field-of-view exclusion.
Usage: python tests/test_width.py   (or python -m pytest tests/)
"""
import pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import width as G

H, W = 120, 400
IMG = np.full((H, W, 3), 120, np.uint8)            # all field of view (FOV erosion still drops a 10 px border)


def hbar(rows, width, h=H, w=W):
    m = np.zeros((h, w), bool)
    for r in rows:
        m[r - width // 2: r - width // 2 + width] = True
    return m


def oblique(width, angle_deg, h=200, w=200):
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.deg2rad(angle_deg)
    d = np.abs((yy - h / 2) * np.cos(a) - (xx - w / 2) * np.sin(a))   # distance to a line through the centre
    return d <= width / 2


def widths(L, P, img=IMG):
    cy, cx, sk, eL = G.core_pixels(L, img)
    wL, wP, m = G.profile_widths(L, P, cy, cx, eL, sk)
    return cy, cx, wL, wP, m


def test_width_reading():
    # straight bars, every width 1-9: w_L reads the true width, odd or even
    for w in range(1, 10):
        _, _, wL, wP, m = widths(hbar([60], w), hbar([60], w))
        assert len(wL) > 100 and m.all() and np.allclose(wL, w, atol=1e-6) and np.allclose(wP, w, atol=1e-6), (w, wL[:3])
    # one pixel wider than the label: +1 at every width, including 1 -> 2 and 2 -> 3, where 2 x EDT reads 0 and +2
    for w in range(1, 8):
        _, _, wL, wP, m = widths(hbar([60], w), hbar([60], w + 1))
        assert m.all() and np.allclose(wP - wL, 1.0, atol=1e-6), (w, (wP - wL)[:3])
    L1, L2, L3 = hbar([60], 1), hbar([60], 2), hbar([60], 3)
    cy, cx, _, eL = G.core_pixels(L1, IMG)
    dL, dP, _ = G.edt_widths(L1, L2, cy, cx, eL)
    assert np.allclose(dP - dL, 0.0)                    # the flaw: 1 -> 2 px reads 0 with 2 x EDT
    cy, cx, _, eL = G.core_pixels(L2, IMG)
    dL, dP, _ = G.edt_widths(L2, L3, cy, cx, eL)
    assert np.allclose(dP - dL, 2.0)                    # and 2 -> 3 px reads +2
    # one pixel narrower on each side, and a one-pixel shift
    _, _, wL, wP, m = widths(hbar([60], 7), hbar([60], 5))
    assert m.all() and np.allclose(wP - wL, -2.0, atol=1e-6)
    _, _, wL, wP, m = widths(hbar([60], 5), hbar([61], 5))
    assert m.all() and np.allclose(wP, wL, atol=1e-6)
    # oblique bars: within 0.5 px of the raster's own width (pixel area per unit length inside a central disk,
    # which differs from the nominal width on a slant), and the same reading for label and prediction
    yy, xx = np.mgrid[0:200, 0:200]
    disk = (yy - 100) ** 2 + (xx - 100) ** 2 <= 60 ** 2
    for ang in (20, 45, 70):
        for w in (3, 6, 9):
            L = oblique(w, ang)
            area_w = (L & disk).sum() / 120.0
            _, _, wL, wP, m = widths(L, L, img=np.full(L.shape + (3,), 120, np.uint8))
            assert len(wL) > 50 and m.all() and abs(np.median(wL) - area_w) <= 0.5 and np.allclose(wL, wP), (ang, w, area_w, np.median(wL))
    # wide vessels: the sample step stays sub-pixel, so straight bars read exactly up to 90 px
    for w in (20, 33, 46, 60, 75, 90):
        Lw = hbar([150], w, h=300, w=500)
        _, _, wL, wP, m = widths(Lw, Lw, img=np.full((300, 500, 3), 120, np.uint8))
        assert len(wL) > 50 and np.allclose(wL, w, atol=1e-6) and m.all(), (w, np.median(wL))
        _, _, wL, wP, m = widths(Lw, hbar([150], w + 1, h=300, w=500), img=np.full((300, 500, 3), 120, np.uint8))
        assert np.allclose(wP - wL, 1.0, atol=1e-6), (w, np.median(wP - wL))
    yy2, xx2 = np.mgrid[0:400, 0:400]
    disk2 = (yy2 - 200) ** 2 + (xx2 - 200) ** 2 <= 120 ** 2
    for ang in (30, 45):
        Lo = oblique(40, ang, h=400, w=400)
        _, _, wL, wP, m = widths(Lo, Lo, img=np.full((400, 400, 3), 120, np.uint8))
        assert len(wL) > 20 and abs(np.median(wL) - (Lo & disk2).sum() / 240.0) <= 0.5, (ang, np.median(wL))
    # missed vessel: unmatched, never matched to a vessel 20 px away
    _, _, wL, wP, m = widths(hbar([40, 80], 3), hbar([80], 3))
    cy, _, _, _, _ = widths(hbar([40, 80], 3), hbar([80], 3))
    assert (~m[cy < 60]).all() and m[cy > 60].all() and np.isnan(wP[~m]).all()
    # a prediction reaching beyond the label by more than 1 px on one side still matches through the centre
    _, _, wL, wP, m = widths(hbar([60], 3), hbar([62], 7))
    assert m.all() and np.allclose(wP, 7, atol=1e-6)
    # prediction next to but not overlapping the widened label run: unmatched
    P = np.zeros((H, W), bool)
    P[64:67] = True                                  # label rows 59-61, widened run 58-62; P starts at 64
    _, _, wL, wP, m = widths(hbar([60], 3), P)
    assert not m.any()
    # a prediction blob wider than the profile: truncated, so unmatched
    big = np.zeros((H, W), bool)
    big[10:110] = True
    _, _, wL, wP, m = widths(hbar([60], 3), big)
    assert not m.any()
    # a reference run that reaches the profile end has no w_L: a skeleton drawn across the bar turns the
    # normal along it, so the reference covers the whole profile; the pixel is unmatched and leaves the core
    L = hbar([60], 3)
    sk = np.zeros((H, W), bool)
    sk[50:71, 200] = True
    wL, wP, m = G.profile_widths(L, L, np.array([60]), np.array([200]), G.ndi.distance_transform_edt(L), sk)
    assert np.isnan(wL).all() and np.isnan(wP).all() and not m.any()
    # junction and endpoint exclusion: a T junction and the bar ends
    T = hbar([60], 3) | (np.arange(W)[None] >= 0) & (np.arange(H)[:, None] < 60) & (np.abs(np.arange(W)[None] - 200) <= 1)
    cy, cx, sk, eL = G.core_pixels(T, IMG)
    cn = G.crossing_number(sk)
    jy, jx = np.nonzero(cn >= 3)
    assert len(jy) >= 1
    d = np.sqrt((cy[:, None] - jy[None]) ** 2 + (cx[:, None] - jx[None]) ** 2).min(1)
    assert (d > 2 * eL[cy, cx] + 2).all() and len(cy) > 100
    E = np.zeros((H, W), bool)
    E[59:62, 100:300] = True                         # free ends at x = 100 and 299, far from the border
    cy, cx, _, _ = G.core_pixels(E, IMG)
    assert cx.min() >= 100 + 4 and cx.max() <= 299 - 4
    # staircase skeletons on slanted lines have no junctions and exactly two endpoints
    for ang in (30, 45, 60):
        sk = G.skeletonize(oblique(1.5, ang))
        cn = G.crossing_number(sk)
        assert not (cn[sk] >= 3).any() and (cn[sk] == 1).sum() == 2, (ang, np.unique(cn[sk], return_counts=True))
    # FOV: a dark half of the image is outside, and the 10 px band inside its edge is dropped
    img = IMG.copy()
    img[:, :200] = 0
    cy, cx, _, _ = G.core_pixels(hbar([60], 3), img)
    assert cx.min() > 200 + G.FOV_ERODE - 1 and cx.max() < W - G.FOV_ERODE


if __name__ == "__main__":
    test_width_reading()
    print("width reader: all checks passed")
