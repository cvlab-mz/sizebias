"""Detection of the LIDC-IDRI segmenter by the number of readers who marked the nodule.

Inputs: the crops (lidc_read.load with the primary rules: a reading truncated by the box or shared with another nodule
counts as not detected); optionally the two result files of data_prep/lidc_adequacy.py (one per fold; false-positive
components per scan: predicted components that touch no 50% consensus mask of the scan).
Output: <results>/lidc_detection.{json,txt}: the share of nodules with a segmenter reading, by reader count.
Checks: the two-to-four-reader count equals the number of nodules of the primary analysis (<results>/lidc_primary.json,
experiments/table8_lidc.py), and the detected count equals that of experiments/table9_lidc_bands.py when its result
exists; a recount over the crop files with lidc_read.read_cluster (any overlap with the readers' union) agrees up to
the readings set aside as shared or truncated.
Usage: python experiments/text_lidc_detection.py [--crops DIR] [--adequacy FOLD0.json FOLD1.json] [--jobs N] [--quick]
  --quick: the same counts (no resampling is involved), checked against lidc_primary_quick.json
           (python experiments/table8_lidc.py run --quick). --jobs is accepted for a uniform interface; the script runs serially.
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import lidc_read as L  # noqa: E402
import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default=str(L.CROPS))
    ap.add_argument("--adequacy", nargs=2, default=None, metavar=("FOLD0", "FOLD1"), help="result files of data_prep/lidc_adequacy.py, one per fold")
    ap.add_argument("--jobs", type=int, default=1, help="accepted for a uniform interface; the script runs serially")
    ap.add_argument("--quick", action="store_true", help="same counts, checked against the quick result of table8_lidc.py")
    a = ap.parse_args()
    tag = "_quick" if a.quick else ""
    px, info = L.load(a.crops, min_readers=1)
    fx = paths.RESULTS / f"lidc_primary{tag}.json"
    if not fx.exists():
        sys.exit(f"{fx} not found. Run first: python experiments/table8_lidc.py run --sample primary " + ("--quick" if tag else "--boot 2000 --slim"))
    X = json.loads(fx.read_text())
    res = {"by_readers": {}, "info": info}
    for n in (1, 2, 3, 4):
        m = px["n_ann"] == n
        res["by_readers"][n] = {"nodules": int(m.sum()), "detected": int(px["oS"][m].sum()), "share": float(px["oS"][m].mean())}
    for nm, m in (("ge3", px["n_ann"] >= 3), ("two_to_four", px["n_ann"] >= 2)):
        res[nm] = {"nodules": int(m.sum()), "detected": int(px["oS"][m].sum()), "share": float(px["oS"][m].mean())}
    ok = res["two_to_four"]["nodules"] == X["info"]["clusters"]
    fb = paths.RESULTS / f"lidc_bands{tag}.json"
    bands_checked = fb.exists()
    if bands_checked:
        ok &= res["two_to_four"]["detected"] == json.loads(fb.read_text())["samples"]["primary"]["near_threshold"]["detected"]
    rec = {3: [0, 0], 4: [0, 0]}                       # recount by a second path
    for f in sorted(pathlib.Path(a.crops).glob("LIDC_*_n*.npz")):
        z = np.load(f)
        if str(z["patient"]) in L.EXCLUDE:
            continue
        r = L.read_cluster(z)
        if r["n_ann"] in rec:
            rec[r["n_ann"]][0] += 1
            rec[r["n_ann"]][1] += int(r["oS"])
    res["recount_any_overlap"] = {n: {"nodules": v[0], "detected": v[1]} for n, v in rec.items()}
    d = sum(rec[n][1] - res["by_readers"][n]["detected"] for n in (3, 4))
    ok &= all(rec[n][0] == res["by_readers"][n]["nodules"] for n in (3, 4)) and 0 <= d <= info["shared_all"] + int(np.sum(px["trunc"]))
    lines = ["detected share by number of readers: " + "; ".join(f"{n}: {100 * e['share']:.1f}% of {e['nodules']}" for n, e in res["by_readers"].items()),
             f"three or four readers: {100 * res['ge3']['share']:.1f}% of {res['ge3']['nodules']}; two to four: {res['two_to_four']['detected']} of {res['two_to_four']['nodules']}"]
    if a.adequacy:
        for f in a.adequacy:
            if not pathlib.Path(f).exists():
                sys.exit(f"{f} not found. Write it with: python data_prep/lidc_adequacy.py --pred <fold_x/validation> --labels <labelsTr> --out {f}")
        fp = [json.loads(pathlib.Path(f).read_text()) for f in a.adequacy]
        res["fp_components_per_scan"] = {"median": [x["fp_components_per_scan_median"] for x in fp], "mean": [x["fp_components_per_scan_mean"] for x in fp],
                                         "scans": [x["scans"] for x in fp]}
        lines.append(f"false-positive components per scan, median {res['fp_components_per_scan']['median']}, mean {[round(x, 1) for x in res['fp_components_per_scan']['mean']]}")
    else:
        lines.append("false-positive components per scan: not reported (pass --adequacy with the two result files of data_prep/lidc_adequacy.py)")
    lines.append(f"CHECK {'OK' if ok else 'FAIL'}: nodule count equals the primary analysis" + ("; detected count equals table9_lidc_bands.py" if bands_checked else "")
                 + f"; recount by read_cluster differs by {d} readings (shared or truncated)")
    paths.results_file(f"lidc_detection{tag}.json").write_text(json.dumps(res, indent=1))
    paths.results_file(f"lidc_detection{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
