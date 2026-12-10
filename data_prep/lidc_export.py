"""LIDC-IDRI to nnU-Net with 2-fold patient cross-fitting, then per-nodule crops for the size analysis.

  download --dicom DIR [--limit N]  the CT series of pylidc's database from TCIA (public REST API), one zip per
                                    series, unpacked to DIR/<patient>/<series>/; resumable; file count checked
  split    --out FILE               patients from pylidc's database split in two halves (seed 20261117)
  convert  --splits FILE --raw DIR  CT volumes and 50%-consensus nodule labels as nnU-Net Dataset103_LIDC; writes
                                    dataset.json and splits_final.json (fold 0: train half 1, fold 1: train half 2)
  links    --splits FILE --raw DIR --out DIR   per-half folders of links to the images, for prediction
  export   --splits FILE --pred0 DIR --pred1 DIR --out DIR --raw DIR
           per nodule cluster of each scan: every reader's mask, the 50% consensus and the cross-fitted segmenter
           mask in a common padded box and the voxel spacing (no CT); one .npz per cluster. Half 2 scans take the
           fold-0 prediction (model trained on half 1), half 1 scans the fold-1 prediction.
           Needs no DICOM (shape from the NIfTI image; consensus masks from pylidc's database). Before writing
           anything, every scan's NIfTI depth is checked against pylidc's slice count; scans in EXCLUDE are skipped
           (their downloaded slice count does not match pylidc's); any other mismatch stops.
The segmenter itself (nnU-Net v2, trained on each half) is not part of this repository.
Requires pylidc configured to the DICOM folder (~/.pylidcrc). pylidc predates numpy 2, hence the alias shim below.
No size is computed here; sizebias/lidc/lidc_read.py reads the sizes from the exported crops.
Usage: python data_prep/lidc_export.py <cmd> [...]
"""
import argparse, configparser, json, pathlib

import numpy as np

for _a, _t in (("int", int), ("float", float), ("bool", bool)):   # pylidc uses np.int/np.float/np.bool (removed in numpy 1.24)
    if not hasattr(np, _a):
        setattr(np, _a, _t)
if not hasattr(configparser, "SafeConfigParser"):         # and SafeConfigParser (removed in Python 3.12)
    configparser.SafeConfigParser = configparser.ConfigParser
try:
    import pylidc as pl  # noqa: E402
    from pylidc.utils import consensus  # noqa: E402
except ImportError:                                       # pylidc is needed only for the LIDC-IDRI steps
    pl = consensus = None

SEED = 20261117
DS = "Dataset103_LIDC"
PAD = [(10, 10), (10, 10), (5, 5)]                         # voxels: rows, cols, slices
EXCLUDE = {"LIDC-IDRI-0085", "LIDC-IDRI-0146", "LIDC-IDRI-0418", "LIDC-IDRI-0572", "LIDC-IDRI-0979"}


API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


def download(dicom, limit=None):
    import io, time, urllib.request, zipfile
    root = pathlib.Path(dicom)
    scans = pl.query(pl.Scan).all()[: limit or None]
    done = bad = 0
    for s in scans:
        d = root / s.patient_id / s.series_instance_uid
        if d.exists() and len(list(d.glob("*.dcm"))) > 0 and (d / ".complete").exists():
            done += 1
            continue
        for attempt in range(5):
            try:
                with urllib.request.urlopen(f"{API}/getImage?SeriesInstanceUID={s.series_instance_uid}", timeout=600) as r:
                    data = r.read()
                z = zipfile.ZipFile(io.BytesIO(data))
                d.mkdir(parents=True, exist_ok=True)
                for n in z.namelist():                       # flat members only; nothing outside d is written
                    if n.endswith(".dcm") and "/" not in n.strip("/"):
                        (d / n).write_bytes(z.read(n))
                break
            except Exception as e:
                print(f"retry {attempt + 1} {s.patient_id}: {e}", flush=True)
                time.sleep(30)
        else:
            bad += 1
            continue
        nd = len(list(d.glob("*.dcm")))
        expect = len(s.sorted_dicom_file_names.split(","))
        if nd == expect:
            (d / ".complete").write_text(str(nd))
            done += 1
        else:
            bad += 1
            print(f"COUNT MISMATCH {s.patient_id} {s.series_instance_uid}: {nd} files, expected {expect}", flush=True)
        if done % 50 == 0:
            print(f"downloaded {done}/{len(scans)}", flush=True)
    print(f"series complete {done}, failed {bad}, of {len(scans)}")


def _require_db():
    """Stop with a clear message when pylidc has no LIDC-IDRI scans (database or DICOM path not configured)."""
    try:
        n = pl.query(pl.Scan).count()
    except Exception as e:                                  # missing database or configuration
        n, err = 0, e
    else:
        err = None
    if n == 0:
        raise SystemExit("LIDC-IDRI not available to pylidc" + (f" ({err})" if err else "") + ".\n"
                         "Download LIDC-IDRI from https://www.cancerimagingarchive.net/collection/lidc-idri/ "
                         "(or with: python data_prep/lidc_export.py download --dicom DIR) and set path = DIR in ~/.pylidcrc.")


def case_id(scan):
    return f"LIDC_{scan.id:04d}"                          # pylidc scan id: unique per scan (some patients have two)


def split(out):
    pats = sorted({s.patient_id for s in pl.query(pl.Scan).all()})
    perm = np.random.default_rng(SEED).permutation(len(pats))
    h1 = sorted(pats[i] for i in perm[: len(pats) // 2])
    h2 = sorted(pats[i] for i in perm[len(pats) // 2:])
    pathlib.Path(out).write_text(json.dumps({"seed": SEED, "half1": h1, "half2": h2}, indent=1))
    print(f"{len(pats)} patients: half1 {len(h1)}, half2 {len(h2)}")


def _scans(splits, half=None, limit=None):
    sp = json.loads(pathlib.Path(splits).read_text())
    keep = set(sp["half1"] + sp["half2"]) if half is None else set(sp[half])
    sc = [s for s in pl.query(pl.Scan).all() if s.patient_id in keep]
    sc = [s for s in sc if limit is None or s.patient_id in limit]
    return sc, sp


def _write(arr, spacing, f):
    import SimpleITK as sitk
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr.transpose(2, 0, 1)))   # pylidc (row, col, slice) -> (z, y, x)
    img.SetSpacing((float(spacing[1]), float(spacing[0]), float(spacing[2])))
    sitk.WriteImage(img, str(f), useCompression=True)


def _read(f):
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(str(f))).transpose(1, 2, 0)


def _depth(f):
    import SimpleITK as sitk
    r = sitk.ImageFileReader(); r.SetFileName(str(f)); r.ReadImageInformation()
    return r.GetSize()[2]                                  # header only; (x, y, z) -> slices


def _spacing(s):
    return (s.pixel_spacing, s.pixel_spacing, s.slice_spacing)


def convert(splits, raw, limit=None):
    raw = pathlib.Path(raw) / DS
    (raw / "imagesTr").mkdir(parents=True, exist_ok=True)
    (raw / "labelsTr").mkdir(parents=True, exist_ok=True)
    scans, sp = _scans(splits, limit=limit)
    folds = [{"train": [], "val": []}, {"train": [], "val": []}]
    n = 0
    for s in scans:
        cid = case_id(s)
        fi, fl = raw / "imagesTr" / f"{cid}_0000.nii.gz", raw / "labelsTr" / f"{cid}.nii.gz"
        h = "half1" if s.patient_id in sp["half1"] else "half2"
        folds[0]["train" if h == "half1" else "val"].append(cid)
        folds[1]["train" if h == "half2" else "val"].append(cid)
        n += 1
        if fi.exists() and fl.exists():
            continue
        vol = s.to_volume(verbose=False).astype(np.int16)
        lab = np.zeros(vol.shape, np.uint8)
        for cl in s.cluster_annotations(verbose=False):
            cm, cb, _ = consensus(cl, clevel=0.5)
            lab[cb] |= cm.astype(np.uint8)
        _write(vol, _spacing(s), fi)
        _write(lab, _spacing(s), fl)
        print(f"{cid} {s.patient_id} {vol.shape} label voxels {int(lab.sum())}", flush=True)
    (raw / "dataset.json").write_text(json.dumps({"channel_names": {"0": "CT"}, "labels": {"background": 0, "nodule": 1},
                                                  "numTraining": n, "file_ending": ".nii.gz"}, indent=1))
    (raw / "splits_final.json").write_text(json.dumps(folds, indent=1))
    print(f"{n} cases; fold 0 train {len(folds[0]['train'])} / val {len(folds[0]['val'])}")


def links(splits, raw, out):
    raw = pathlib.Path(raw) / DS / "imagesTr"
    for h in ("half1", "half2"):
        scans, _ = _scans(splits, h)
        d = pathlib.Path(out) / h
        d.mkdir(parents=True, exist_ok=True)
        for s in scans:
            t = d / f"{case_id(s)}_0000.nii.gz"
            if not t.exists():
                t.symlink_to(raw / t.name)
        print(f"{h}: {len(list(d.iterdir()))} images linked in {d}")


def export(splits, pred0, pred1, out, raw, limit=None):
    out, img = pathlib.Path(out), pathlib.Path(raw) / DS / "imagesTr"
    scans, _ = _scans(splits, None, limit)
    bad = []
    for s in scans:
        d, e = _depth(img / f"{case_id(s)}_0000.nii.gz"), len(s.sorted_dicom_file_names.split(","))
        if d != e:
            print(f"SLICE MISMATCH {case_id(s)} {s.patient_id}: volume {d}, expected {e}"
                  + (" (excluded)" if s.patient_id in EXCLUDE else ""), flush=True)
            if s.patient_id not in EXCLUDE:
                bad.append(case_id(s))
    if bad:
        raise SystemExit(f"STOP: {len(bad)} scans outside EXCLUDE have a slice mismatch: {' '.join(bad)}")
    print(f"slice check passed for {len(scans)} scans", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for h, pred in (("half2", pathlib.Path(pred0)), ("half1", pathlib.Path(pred1))):
        scans, _ = _scans(splits, h, limit)
        for s in scans:
            if s.patient_id in EXCLUDE:
                print(f"{case_id(s)} {h}: excluded", flush=True)
                continue
            seg = _read(pred / f"{case_id(s)}.nii.gz").astype(bool)
            shp = _read(img / f"{case_id(s)}_0000.nii.gz").shape
            assert seg.shape == shp, (case_id(s), seg.shape, shp)
            for k, cl in enumerate(s.cluster_annotations(verbose=False)):
                cm, cb, masks = consensus(cl, clevel=0.5, pad=PAD, ret_masks=True)
                np.savez_compressed(out / f"{case_id(s)}_n{k:02d}.npz", readers=np.stack(masks).astype(bool),
                                    consensus=cm.astype(bool), seg=seg[cb],
                                    spacing=np.array(_spacing(s), float), n_ann=len(cl), half=h,
                                    patient=s.patient_id, scan=case_id(s),
                                    bbox=np.array([[b.start, b.stop] for b in cb]))
                n += 1
            print(f"{case_id(s)} {h}: {k + 1} clusters", flush=True)
    print(f"exported {n} nodule clusters to {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("download"); w.add_argument("--dicom", required=True); w.add_argument("--limit", type=int, default=None)
    a = sub.add_parser("split"); a.add_argument("--out", required=True)
    b = sub.add_parser("convert"); b.add_argument("--splits", required=True); b.add_argument("--raw", required=True)
    b.add_argument("--limit", default=None, help="comma-separated patient ids (test runs)")
    c = sub.add_parser("links"); c.add_argument("--splits", required=True); c.add_argument("--raw", required=True)
    c.add_argument("--out", required=True)
    d = sub.add_parser("export"); d.add_argument("--splits", required=True); d.add_argument("--pred0", required=True)
    d.add_argument("--pred1", required=True); d.add_argument("--out", required=True); d.add_argument("--raw", required=True)
    d.add_argument("--limit", default=None)
    x = ap.parse_args()
    if pl is None:
        raise SystemExit("pylidc is not installed (pip install pylidc==0.2.3); it is needed for the LIDC-IDRI export.")
    _require_db()
    lim = set(x.limit.split(",")) if isinstance(getattr(x, "limit", None), str) else None
    if x.cmd == "download":
        download(x.dicom, x.limit)
    elif x.cmd == "split":
        split(x.out)
    elif x.cmd == "convert":
        convert(x.splits, x.raw, lim)
    elif x.cmd == "links":
        links(x.splits, x.raw, x.out)
    else:
        export(x.splits, x.pred0, x.pred1, x.out, x.raw, lim)


if __name__ == "__main__":
    main()
