"""Per-nodule readings of LIDC-IDRI from the crops written by data_prep/lidc_export.py export (default folder data/lidc/crops).

One .npz per nodule cluster: each reader's mask, the 50% consensus mask and the cross-fitted segmenter mask in a
common padded box, with the voxel spacing (row, col, slice; mm).

Readings:
- volume-equivalent diameter d = (6 V / pi)^(1/3), V = voxel count x voxel volume (mm^3);
- readers R1..R4 are exchangeable slots: the cluster's annotations are placed in a random permutation of the four
  slots, drawn per cluster from a generator seeded (SEED, scan number, cluster index), so the draw does not depend on
  file order; a slot without an annotation is "not detected" (reader did not mark a nodule >= 3 mm there);
- segmenter S: the 26-connected components of its mask that overlap the union of the readers' masks; d from their
  total volume; not detected if there is none; "truncated" if any of them touches a face of the box.
Output: px dict for MEM2.fit (keys R1..R4, S, oR1..oR4, oS) plus C50 (consensus-mask diameter), RM (mean of the
marked readers), n_ann, img (patient index, the bootstrap unit), half, trunc.

Usage:
  python sizebias/lidc/lidc_read.py check                    # unit checks, synthetic data only
  python sizebias/lidc/lidc_read.py counts [--crops DIR]     # cluster counts, no sizes
"""
import argparse, pathlib, sys

import numpy as np
from scipy import ndimage

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import paths  # noqa: E402

CROPS = paths.DATA / "lidc" / "crops"
SEED = 20261118
SLOTS = ("R1", "R2", "R3", "R4")
EXCLUDE = {"LIDC-IDRI-0085", "LIDC-IDRI-0146", "LIDC-IDRI-0418", "LIDC-IDRI-0572", "LIDC-IDRI-0979"}
GRID_MM = np.arange(0.5, 45.01, 0.25)
CONN = np.ones((3, 3, 3), bool)


def ved(mask, spacing):
    """Volume-equivalent diameter (mm) of a boolean mask; nan if empty."""
    v = float(mask.sum()) * float(np.prod(spacing))
    return (6.0 * v / np.pi) ** (1 / 3) if v > 0 else np.nan


def seg_reading(seg, readers):
    """Segmenter components overlapping the union of the readers' masks: (diameter mask, detected, truncated)."""
    lab, n = ndimage.label(seg, CONN)
    union = np.any(readers, 0)
    ids = np.unique(lab[union & (lab > 0)])
    if len(ids) == 0:
        return np.zeros_like(seg, bool), False, False
    m = np.isin(lab, ids)
    faces = (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any() or m[:, :, 0].any() or m[:, :, -1].any())
    return m, True, bool(faces)


def slot_perm(scan, k):
    return np.random.default_rng([SEED, int(scan.split("_")[1]), int(k)]).permutation(4)


def read_cluster(z):
    sp, R = z["spacing"], z["readers"]
    n = R.shape[0]
    d = [ved(R[i], sp) for i in range(n)]
    m, det, tr = seg_reading(z["seg"], R)
    return {"n_ann": n, "d_readers": d, "C50": ved(z["consensus"], sp), "S": ved(m, sp) if det else np.nan,
            "oS": det, "trunc": tr}


def shared_components(files):
    """Clusters whose segmenter reading (components overlapping their own readers) also overlaps the readers' masks of
    another cluster of the same scan (one predicted component bridging two nodules). Uses the crop boxes in scan
    coordinates (bbox). Returns the set of file stems."""
    by_scan, out = {}, set()
    for f in files:
        z = np.load(f)
        m, det, _ = seg_reading(z["seg"], z["readers"])
        by_scan.setdefault(str(z["scan"]), []).append((f.stem, z["bbox"], np.any(z["readers"], 0), m if det else None))
    for items in by_scan.values():
        for a, ba, _, ma in items:
            if ma is None:
                continue
            for b, bb, ub, _ in items:
                if a == b:
                    continue
                lo, hi = np.maximum(ba[:, 0], bb[:, 0]), np.minimum(ba[:, 1], bb[:, 1])
                if np.any(hi <= lo):
                    continue
                ra = tuple(slice(l - o, h - o) for l, h, o in zip(lo, hi, ba[:, 0]))
                rb = tuple(slice(l - o, h - o) for l, h, o in zip(lo, hi, bb[:, 0]))
                if (ma[ra] & ub[rb]).any():
                    out.add(a)
                    break
    return out


def require_crops(crops):
    """The crop folder, or a clear stop when it is missing or empty."""
    crops = pathlib.Path(crops)
    if not crops.is_dir() or not any(crops.glob("LIDC_*_n*.npz")):
        sys.exit(f"LIDC-IDRI nodule crops not found at {crops}.\n"
                 f"Download LIDC-IDRI from {paths.SOURCES['lidc']}, configure pylidc, segment it and write the crops "
                 f"with data_prep/lidc_export.py (see README.md), or pass --crops DIR.")
    return crops


def load(crops=CROPS, min_readers=2, truncated="missing", shared="missing"):
    """Readings of all clusters with min_readers <= n_ann <= 4. truncated / shared: 'missing' (primary: S not detected)
    or 'keep' (sensitivity: the reading is used). shared = the segmenter component also overlaps another cluster's
    readers. Returns (px, info)."""
    files = sorted(require_crops(crops).glob("LIDC_*_n*.npz"))
    sh = shared_components([f for f in files if str(np.load(f)["patient"]) not in EXCLUDE])
    rows, info = [], {"files": len(files), "over4": 0, "below_min": 0, "excluded_scan": 0, "shared_all": len(sh)}
    for f in files:
        z = np.load(f)
        pat, scan, k = str(z["patient"]), str(z["scan"]), int(f.stem.split("_n")[1])
        if pat in EXCLUDE:
            info["excluded_scan"] += 1
            continue
        n = int(z["n_ann"])
        if n > 4:
            info["over4"] += 1
            continue
        if n < min_readers:
            info["below_min"] += 1
            continue
        r = read_cluster(z)
        perm = slot_perm(scan, k)
        y = np.full(4, np.nan)
        y[perm[:n]] = r["d_readers"]
        shr = f.stem in sh
        oS = r["oS"] and not (r["trunc"] and truncated == "missing") and not (shr and shared == "missing")
        rows.append({**{s: y[i] for i, s in enumerate(SLOTS)}, **{"o" + s: bool(np.isfinite(y[i])) for i, s in enumerate(SLOTS)},
                     "S": r["S"] if oS else np.nan, "oS": oS, "C50": r["C50"], "RM": float(np.nanmean(r["d_readers"])),
                     "n_ann": n, "patient": pat, "half": str(z["half"]), "trunc": r["trunc"], "shared": shr})
    pats = sorted({r["patient"] for r in rows})
    px = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "patient"} if rows else {}
    if rows:
        px["img"] = np.searchsorted(pats, [r["patient"] for r in rows])
    info.update(clusters=len(rows), patients=len(pats))
    return px, info


# ---------------------------------------------------------------------------------------------- unit checks
def _sphere(d, spacing, rng, shape=(80, 80, 60)):
    c = (np.array(shape) / 2 + rng.uniform(-0.5, 0.5, 3)) * spacing
    ii = [(np.arange(n) + 0.5) * s for n, s in zip(shape, spacing)]
    X, Y, Z = np.meshgrid(*ii, indexing="ij")
    return (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 <= (d / 2) ** 2


def _check_shared():
    import tempfile
    vol = np.zeros((60, 60, 20), bool)
    seg = vol.copy()
    seg[10:26, 18:22, 8:12] = True                       # one component spanning nodules A and B (inside each other's box;
                                                         # a longer bridge touches the box face and reads as truncated)
    seg[50:54, 50:54, 8:12] = True                       # nodule C, its own component
    nod = {"A": (slice(10, 16), slice(17, 23), slice(8, 12)), "B": (slice(20, 26), slice(17, 23), slice(8, 12)),
           "C": (slice(50, 54), slice(50, 54), slice(8, 12))}
    with tempfile.TemporaryDirectory() as d:
        for k, (name, sl) in enumerate(nod.items()):
            r = vol.copy(); r[sl] = True
            box = tuple(slice(max(s.start - p, 0), min(s.stop + p, n)) for s, p, n in zip(sl, (10, 10, 5), vol.shape))
            np.savez(f"{d}/LIDC_0001_n{k:02d}.npz", readers=r[box][None], consensus=r[box], seg=seg[box],
                     spacing=np.ones(3), n_ann=1, half="half1", patient="LIDC-IDRI-0001", scan="LIDC_0001",
                     bbox=np.array([[b.start, b.stop] for b in box]))
        got = shared_components(sorted(pathlib.Path(d).glob("*.npz")))
    return got == {"LIDC_0001_n00", "LIDC_0001_n01"}


def check():
    rng = np.random.default_rng(0)
    ok = True
    print("1. sphere: volume-equivalent diameter from the mean voxel volume over 200 random centre offsets")
    for sp in ((0.7, 0.7, 1.25), (0.7, 0.7, 2.5), (0.9, 0.9, 1.0)):
        for d in (4.0, 6.0, 10.0, 20.0, 30.0):
            vols = [float(_sphere(d, sp, rng).sum()) * np.prod(sp) for _ in range(200)]
            dm = (6 * np.mean(vols) / np.pi) ** (1 / 3)
            dmax = max(abs((6 * v / np.pi) ** (1 / 3) - d) for v in vols)
            good = abs(dm - d) <= 0.1
            ok &= good
            print(f"   spacing {sp} d {d:4.1f}: mean-volume diameter {dm:6.3f} (err {dm - d:+.3f}) "
                  f"{'OK' if good else 'FAIL'}; largest single-sphere error {dmax:.3f} mm")
    sp = np.array((0.7, 0.7, 1.25))
    a = _sphere(10.0, sp, rng)
    print("2. ved on a single sphere equals the formula on its voxel count:",
          np.isclose(ved(a, sp), (6 * a.sum() * sp.prod() / np.pi) ** (1 / 3)))
    ok &= bool(np.isclose(ved(a, sp), (6 * a.sum() * sp.prod() / np.pi) ** (1 / 3)))
    R = a[None]
    seg = a.copy()
    seg[2:6, 2:6, 2:6] = True                                             # distractor away from the nodule
    m, det, tr = seg_reading(seg, R)
    c1 = det and not tr and m.sum() == a.sum()
    print("3. segmenter: distractor component ignored, nodule kept, not truncated:", c1)
    m, det, tr = seg_reading(np.zeros_like(a), R)
    c2 = (not det) and m.sum() == 0
    print("4. empty segmenter mask -> not detected:", c2)
    seg = a.copy()
    seg[:, 40, 30] = True                                                 # leak to the box faces
    m, det, tr = seg_reading(seg, R)
    c3 = det and tr
    print("5. component touching a face -> truncated:", c3)
    seg = np.zeros_like(a)                                                # two cubes well inside the sphere, 3 voxels apart
    seg[36:39, 36:39, 29:31] = True
    seg[42:45, 42:45, 29:31] = True
    lab = ndimage.label(seg, CONN)[1]
    m, det, tr = seg_reading(seg, R)
    c4 = det and lab == 2 and m.sum() == seg.sum()
    print("6. two fragments inside the nodule are summed:", c4)
    p1, p2 = slot_perm("LIDC_0001", 0), slot_perm("LIDC_0001", 0)
    c5 = np.array_equal(p1, p2) and sorted(p1) == [0, 1, 2, 3]
    print("7. slot permutation reproducible and a permutation of 4:", c5)
    perms = np.array([slot_perm(f"LIDC_{i:04d}", 0)[0] for i in range(1, 1019)])
    share = np.bincount(perms, minlength=4) / len(perms)
    c6 = bool(np.all(np.abs(share - 0.25) < 0.05))
    print("8. first-annotation slot balanced over 1018 scans:", np.round(share, 3), c6)
    c7 = _check_shared()
    print("9. one segmenter component over two clusters' readers -> both flagged shared, a separate one not:", c7)
    ok &= c1 and c2 and c3 and c4 and c5 and c6 and c7
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
    return ok


def counts(crops):
    files = sorted(require_crops(crops).glob("LIDC_*_n*.npz"))
    n = np.array([int(np.load(f)["n_ann"]) for f in files])
    pats = {str(np.load(f)["patient"]) for f in files}
    print(f"{len(files)} clusters, {len(pats)} patients; by readers marking: "
          + ", ".join(f"{k}: {int((n == k).sum())}" for k in range(1, n.max() + 1)))
    print(f"excluded scans present (should be 0): {len(pats & EXCLUDE)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    c = sub.add_parser("counts")
    c.add_argument("--crops", default=str(CROPS))
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    counts(a.crops)


if __name__ == "__main__":
    main()
