"""Helpers for the QIBA CT-1C readings (data_prep/ct1c_readings.py).

- series_to_nifti: one DICOM CT series -> NIfTI in the LIDC convention of data_prep/lidc_export.py (_write) and pylidc 0.2.3
  (to_volume): HU = stored x RescaleSlope + RescaleIntercept as int16; slices sorted by ImagePositionPatient z ascending;
  duplicate z keeps the lower InstanceNumber; SimpleITK spacing (column, row, slice), identity direction, origin 0.
  Refuses (returns the reason) a series with mixed or non-axial orientation, mixed in-plane geometry, or slice gaps that
  differ from the median by more than 1% and 0.01 mm. Writes <case>_0000.nii.gz and <case>.geom.json (z positions,
  first-slice position, spacing, orientation) used to place SEG frames and tabulated centres.
- Array convention: (slice, row, column) = SimpleITK GetArrayFromImage order; spacing tuples in the same order.
- ved, seg_reading and CONN come unchanged from sizebias/lidc/lidc_read.py (the LIDC reading rules).
- verify_pred: checks that every converted image has a readable segmenter prediction of the same size.
Input ranges: CT series of 20-2000 slices, 512x512 or similar; values int16 after rescale.
Usage: python sizebias/ct1c/ct1c_common.py verify-pred IN_DIR OUT_DIR
"""
import json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from lidc_read import ved, seg_reading, CONN  # noqa: E402  (LIDC rules, unchanged)

__all__ = ["ved", "seg_reading", "CONN", "series_to_nifti", "read_nifti", "box_around", "reading", "sha256", "verify_pred"]

AXIAL = np.array([1, 0, 0, 0, 1, 0], float)


def _f(v):
    return [float(x) for x in v]


def series_to_nifti(files, out_dir, case, geom_dir):
    """files: paths of one CT series. Writes out_dir/<case>_0000.nii.gz (only nnU-Net inputs in out_dir) and
    geom_dir/<case>.geom.json. Returns (geom dict, None) or (None, reason). Skips the work if both outputs exist."""
    import pydicom
    import SimpleITK as sitk
    out_dir, geom_dir = pathlib.Path(out_dir), pathlib.Path(geom_dir)
    fi, fg = out_dir / f"{case}_0000.nii.gz", geom_dir / f"{case}.geom.json"
    if fi.exists() and fg.exists():
        return json.loads(fg.read_text()), None
    ds = [pydicom.dcmread(str(f)) for f in files]
    ds = [d for d in ds if getattr(d, "Modality", "CT") == "CT" and "PixelData" in d]
    if len(ds) < 2:
        return None, f"only {len(ds)} CT images"
    if len({str(d.SeriesInstanceUID) for d in ds}) != 1:
        return None, "more than one SeriesInstanceUID"
    iop = np.array([_f(d.ImageOrientationPatient) for d in ds])
    if np.abs(iop - iop[0]).max() > 1e-4:
        return None, "mixed ImageOrientationPatient"
    if np.abs(np.abs(iop[0]) - AXIAL).max() > 1e-3:
        return None, f"not axial: {iop[0].round(4).tolist()}"
    geo = {(int(d.Rows), int(d.Columns), *[round(float(x), 6) for x in d.PixelSpacing]) for d in ds}
    if len(geo) != 1:
        return None, "mixed rows/columns/pixel spacing"
    zs = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    inum = np.array([int(getattr(d, "InstanceNumber", 0) or 0) for d in ds])
    keep = {}
    for i in np.lexsort((inum, zs)):                      # by z, then InstanceNumber: first seen per z is the lower number
        keep.setdefault(round(zs[i], 4), i)
    idx = [keep[z] for z in sorted(keep)]
    ds, zs = [ds[i] for i in idx], zs[idx]
    gaps = np.diff(zs)
    dz = float(np.median(gaps))
    bad = np.abs(gaps - dz) > max(0.01, 0.01 * dz)
    if dz <= 0 or bad.any():
        return None, f"non-uniform slice spacing: median {dz:.4f}, {int(bad.sum())} gaps off"
    vol = np.stack([d.pixel_array.astype(np.float64) * float(getattr(d, "RescaleSlope", 1))
                    + float(getattr(d, "RescaleIntercept", 0)) for d in ds])
    vol = np.clip(np.round(vol), -32768, 32767).astype(np.int16)
    ps = _f(ds[0].PixelSpacing)                            # (row spacing, column spacing)
    (out_dir / ".tmp").mkdir(parents=True, exist_ok=True)
    geom_dir.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(vol)                      # (slice, row, column) -> x = column, y = row, z = slice
    img.SetSpacing((ps[1], ps[0], dz))
    tmp = out_dir / ".tmp" / fi.name                       # written aside, then moved: a crash leaves no partial input
    sitk.WriteImage(img, str(tmp), useCompression=True)
    tmp.replace(fi)
    geom = {"case": case, "series_uid": str(ds[0].SeriesInstanceUID), "study_uid": str(ds[0].StudyInstanceUID),
            "shape": list(vol.shape), "spacing": [dz, ps[0], ps[1]], "z": zs.tolist(),
            "ipp0": _f(ds[0].ImagePositionPatient), "iop": iop[0].tolist(),
            "sop_uids": [str(d.SOPInstanceUID) for d in ds], "instance_numbers": [int(getattr(d, "InstanceNumber", 0) or 0) for d in ds],
            "description": str(getattr(ds[0], "SeriesDescription", "")), "n_files": len(files), "n_slices": len(ds)}
    fg.write_text(json.dumps(geom))
    return geom, None


def read_nifti(f):
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(str(f)))   # (slice, row, column)


def box_around(lo, hi, pad, shape):
    """Slices for the box [lo, hi] (inclusive voxel indices per axis) padded by pad voxels, clipped to shape."""
    return tuple(slice(max(int(a) - p, 0), min(int(b) + 1 + p, n)) for a, b, p, n in zip(lo, hi, pad, shape))


def reading(seg_box, ref_box, other_refs=()):
    """LIDC rule on a box: (mask, detected, truncated, shared). other_refs: reference masks of other objects (same box)."""
    m, det, tr = seg_reading(seg_box, ref_box[None])
    shared = bool(det and any((m & o).any() for o in other_refs))
    return m, det, tr, shared


def sha256(f):
    import hashlib
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_pred(in_dir, out_dir):
    """Every <case>_0000.nii.gz in in_dir has a readable <case>.nii.gz in out_dir with the same size. Unreadable or
    wrong-size outputs are deleted (so nnUNetv2_predict --continue_prediction redoes them). Returns the number missing."""
    import SimpleITK as sitk
    cases = sorted(f.name[:-len("_0000.nii.gz")] for f in pathlib.Path(in_dir).glob("*_0000.nii.gz"))
    bad = 0
    for c in cases:
        o = pathlib.Path(out_dir) / f"{c}.nii.gz"
        try:
            ri = sitk.ImageFileReader(); ri.SetFileName(str(pathlib.Path(in_dir) / f"{c}_0000.nii.gz")); ri.ReadImageInformation()
            a = sitk.GetArrayFromImage(sitk.ReadImage(str(o)))
            if tuple(a.shape) != tuple(reversed(ri.GetSize())):
                raise ValueError(f"size {a.shape}")
        except Exception as e:                              # noqa: BLE001
            bad += 1
            print(f"prediction {c}: {'missing' if not o.exists() else 'unreadable or wrong size, deleted'} ({str(e)[:60]})")
            if o.exists():
                o.unlink()
    print(f"predictions complete {len(cases) - bad} of {len(cases)} in {out_dir}")
    return bad


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "verify-pred":
        sys.exit(1 if verify_pred(sys.argv[2], sys.argv[3]) else 0)
    print("usage: python sizebias/ct1c/ct1c_common.py verify-pred IN_DIR OUT_DIR")
    sys.exit(2)
