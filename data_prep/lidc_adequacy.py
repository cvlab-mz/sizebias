"""Per-nodule adequacy of the LIDC-IDRI segmenter (size-blind).

For each scan with a prediction: the 26-connected components of the 50% consensus label are the reference nodules.
For each nodule, in its bounding box padded by 10 voxels in-plane and 5 slices (the export box):
  detected  = some predicted component overlaps the nodule;
  dice      = Dice between the nodule and the predicted components that overlap it (the analysis's reading rule);
  leak      = one of those predicted components touches a face of the box (the analysis calls this truncated).
Per scan: predicted components that overlap no nodule (false-positive components; the analysis ignores them).
Only aggregate rates are printed: no volume, diameter or size of any nodule is computed or written.

Usage:
  python data_prep/lidc_adequacy.py --pred <fold_x/validation> --labels <nnUNet_raw>/Dataset103_LIDC/labelsTr --out <json>
  python data_prep/lidc_adequacy.py check        # synthetic self-test
"""
import argparse, json, pathlib, sys

import numpy as np
from scipy import ndimage

CONN = np.ones((3, 3, 3), bool)
PAD = (5, 10, 10)            # SimpleITK array order: slice, row, col
RULE = {"min_detected": 0.50, "min_median_dice": 0.50, "max_leak": 0.20}


def nodules(label, pred):
    lab, n = ndimage.label(label > 0, CONN)
    plab, pn = ndimage.label(pred > 0, CONN)
    objs = ndimage.find_objects(lab)
    rows, hit_pred = [], set()
    for k, sl in enumerate(objs, 1):
        box = tuple(slice(max(s.start - p, 0), min(s.stop + p, d)) for s, p, d in zip(sl, PAD, label.shape))
        ref = lab[box] == k
        ids = np.unique(plab[box][ref])
        ids = ids[ids > 0]
        if len(ids) == 0:
            rows.append({"detected": False, "dice": 0.0, "leak": False})
            continue
        hit_pred.update(int(i) for i in ids)
        seg = np.isin(plab[box], ids)
        dice = 2.0 * float((seg & ref).sum()) / float(seg.sum() + ref.sum())
        leak = any(seg.take(j, axis=a).any() for a in range(3) for j in (0, -1))
        rows.append({"detected": True, "dice": dice, "leak": bool(leak)})
    return rows, pn - len(hit_pred)


def summarise(rows, fp):
    det = [r for r in rows if r["detected"]]
    d = np.array([r["dice"] for r in det]) if det else np.array([np.nan])
    s = {"nodules": len(rows), "detected_rate": len(det) / max(len(rows), 1),
         "dice_median_detected": float(np.median(d)), "dice_q25": float(np.percentile(d, 25)),
         "dice_q75": float(np.percentile(d, 75)), "dice_median_all": float(np.median([r["dice"] for r in rows])) if rows else np.nan,
         "leak_rate_detected": float(np.mean([r["leak"] for r in det])) if det else np.nan,
         "fp_components_per_scan_mean": float(np.mean(fp)), "fp_components_per_scan_median": float(np.median(fp)),
         "scans": len(fp)}
    s["stop_reasons"] = [m for m, bad in (
        (f"detected {s['detected_rate']:.3f} < {RULE['min_detected']}", s["detected_rate"] < RULE["min_detected"]),
        (f"median Dice {s['dice_median_detected']:.3f} < {RULE['min_median_dice']}", not s["dice_median_detected"] >= RULE["min_median_dice"]),
        (f"leak {s['leak_rate_detected']:.3f} > {RULE['max_leak']}", not s["leak_rate_detected"] <= RULE["max_leak"])) if bad]
    return s


def run(pred_dir, labels_dir, out):
    for d, what in ((pred_dir, "segmenter predictions (LIDC_<id>.nii.gz)"), (labels_dir, "nnU-Net labels (labelsTr)")):
        if not pathlib.Path(d).is_dir():
            raise SystemExit(f"{what} not found at {d}. Make them with data_prep/lidc_export.py convert and the nnU-Net segmenter.")
    import SimpleITK as sitk
    preds = sorted(pathlib.Path(pred_dir).glob("LIDC_*.nii.gz"))
    rows, fp, no_label = [], [], 0
    for i, p in enumerate(preds):
        lp = pathlib.Path(labels_dir) / p.name
        if not lp.exists():
            no_label += 1
            continue
        a, b = sitk.GetArrayFromImage(sitk.ReadImage(str(lp))), sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
        if a.shape != b.shape:
            raise SystemExit(f"STOP: shape mismatch {p.name} label {a.shape} pred {b.shape}")
        r, f = nodules(a, b)
        rows += r
        fp.append(f)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(preds)} scans", flush=True)
    s = summarise(rows, fp)
    s.update(pred_dir=str(pred_dir), prediction_files=len(preds), missing_label=no_label, rule=RULE)
    pathlib.Path(out).write_text(json.dumps(s, indent=1))
    print(f"scans {s['scans']}, nodules {s['nodules']}; detected {s['detected_rate']:.3f}; "
          f"per-nodule Dice median {s['dice_median_detected']:.3f} (IQR {s['dice_q25']:.3f}-{s['dice_q75']:.3f}) on detected, "
          f"{s['dice_median_all']:.3f} counting misses as 0; leak {s['leak_rate_detected']:.3f}; "
          f"false-positive components per scan mean {s['fp_components_per_scan_mean']:.1f} median {s['fp_components_per_scan_median']:.0f}")
    print("ADEQUACY RULE: " + ("PASSED" if not s["stop_reasons"] else "STOP: " + "; ".join(s["stop_reasons"])))
    return 0 if not s["stop_reasons"] else 1


def check():
    z, y, x = np.ogrid[:40, :80, :80]
    ball = lambda c, r: (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= r * r
    label = ball((20, 20, 20), 5) | ball((20, 60, 60), 4) | ball((10, 60, 20), 3)
    pred = ball((20, 20, 20), 5) | ball((20, 61, 60), 4) | ball((30, 40, 40), 2)   # exact, shifted, missed, one FP
    pred[20, 20, 20:80] = True                                                       # nodule 1's mask leaks to the box face
    r, fp = nodules(label, pred)
    ok = [q["detected"] for q in r] == [False, True, True]                         # labels numbered in slice order
    det = [q for q in r if q["detected"]]
    ok &= fp == 1 and sum(q["leak"] for q in det) == 1 and all(0.5 < q["dice"] <= 1 for q in det)
    print("nodules:", r, "fp components:", fp)
    s = summarise(r, [fp])
    print("summary:", {k: s[k] for k in ("detected_rate", "dice_median_detected", "leak_rate_detected", "stop_reasons")})
    ok &= abs(s["detected_rate"] - 2 / 3) < 1e-9 and s["leak_rate_detected"] == 0.5 and len(s["stop_reasons"]) == 1
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sys.exit(0 if check() else 1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import importlib.util
    if importlib.util.find_spec("SimpleITK") is None:
        sys.exit("Missing package SimpleITK: pip install -r requirements-lidc-ct1c.txt")
    sys.exit(run(a.pred, a.labels, a.out))
