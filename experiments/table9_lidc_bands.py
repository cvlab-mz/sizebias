"""Paired band-agreement comparison in LIDC-IDRI, from the B = 2,000 patient-bootstrap draws of experiments/table8_lidc.py.

Per sample: paired differences of the agreement with the readers' band (model-corrected minus consensus-corrected,
minus uncorrected, minus reader-mean-corrected; percentage points), the band-change shares, and the share of draws in
which the combination puts all its weight on the model (lambda = 0). Percentile 2.5/97.5, as table8_lidc.summary.
Checks: (1) each unpaired agreement interval equals the one printed in the run's .txt summary;
(2) every paired interval is recomputed from sorted order statistics.
Inputs: <results>/lidc_<sample>.json and .txt for the samples primary, sens, ge3, eq3, eq4
(python experiments/table8_lidc.py run --sample <sample> --boot 2000 --slim).
Usage: python experiments/table9_lidc_bands.py [--quick]
  --quick: primary sample only, from lidc_primary_quick.json (check 1 needs at least 10 draws and is then skipped).
Output: <results>/lidc_band_paired.{json,txt}
"""
import argparse
import json
import pathlib
import re
import sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import paths  # noqa: E402

SAMPLES = ("primary", "sens", "ge3", "eq3", "eq4")
PAIRS = {"model_minus_consensus": ("agree_RM_model", "agree_RM_cp_C50"), "model_minus_uncorrected": ("agree_RM_model", "agree_RM_rawS"),
         "model_minus_readermean": ("agree_RM_model", "agree_RM_cp_RM")}


def pct2(v, q):
    """Percentile by order statistics with linear interpolation (second computation)."""
    s = np.sort(np.asarray(v, float))
    h = (len(s) - 1) * q / 100.0
    i = int(np.floor(h))
    return float(s[i] + (h - i) * (s[min(i + 1, len(s) - 1)] - s[i]))


def iv(v):
    lo, hi = (float(x) for x in np.percentile(v, [2.5, 97.5]))
    if abs(lo - pct2(v, 2.5)) > 1e-12 or abs(hi - pct2(v, 97.5)) > 1e-12:
        sys.exit("CHECK FAIL: percentile by two computations")
    return [lo, hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="primary sample only, from the quick lidc_run result")
    a = ap.parse_args()
    tag = "_quick" if a.quick else ""
    res, lines = {"samples": {}}, []
    for s in (("primary",) if a.quick else SAMPLES):
        f = paths.RESULTS / f"lidc_{s}{tag}.json"
        if not f.exists():
            sys.exit(f"{f} not found. Run first: python experiments/table8_lidc.py run --sample {s} "
                     + ("--quick" if a.quick else "--boot 2000 --slim"))
        D = json.loads(f.read_text())
        txt = f.with_suffix(".txt").read_text()
        P, dr = D["point"]["clinical"], D["draws"]
        col = lambda k: np.array([d["clinical"][k] for d in dr], float)
        e = {"nodules": D["info"]["clusters"], "patients": D["info"]["patients"], "draws": len(dr), "n_four": P["n_four"]}
        for k in ("agree_RM_model", "agree_RM_cp_C50", "agree_RM_rawS", "agree_RM_cp_RM", "model_vs_cp_C50", "model_vs_cp_RM"):
            if P[k] is None:                       # a sample without four-reader nodules has no agreement with the readers' band
                e[k] = None
                continue
            lo, hi = iv(col(k))
            m = re.search(rf"{k}: ([\d.]+) \(95% CI ([\d.]+) to ([\d.]+)\)", txt)       # check 1: the run's summary
            if len(dr) >= 10 and (not m or (f"{P[k]:.3f}", f"{lo:.3f}", f"{hi:.3f}") != m.groups()):
                sys.exit(f"CHECK FAIL {s} {k}: {P[k]:.3f} [{lo:.3f}, {hi:.3f}] vs summary {m.groups() if m else None}")
            e[k] = {"est": P[k], "ci95": [lo, hi]}
        for nm, (u, w) in PAIRS.items():
            e[nm] = None if P[u] is None else {"est_points": 100 * (P[u] - P[w]), "ci95_points": [100 * x for x in iv(col(u) - col(w))]}
        lam = np.array([d["gs_lambda"] for d in dr], float)
        e["lambda"] = {"est": D["point"]["gs_lambda"], "share_draws_zero": float(np.mean(lam == 0)), "median_draws": float(np.median(lam))}
        res["samples"][s] = e
        lines.append(f"{s:>8} ({e['nodules']} nodules, {e['n_four']} four-reader): " + "; ".join(
            f"{nm} {e[nm]['est_points']:+.1f} [{e[nm]['ci95_points'][0]:+.1f}, {e[nm]['ci95_points'][1]:+.1f}]" for nm in PAIRS if e[nm]) +
            f"; band change vs consensus {100 * e['model_vs_cp_C50']['est']:.1f}% [{100 * e['model_vs_cp_C50']['ci95'][0]:.1f}, "
            f"{100 * e['model_vs_cp_C50']['ci95'][1]:.1f}], vs reader mean {100 * e['model_vs_cp_RM']['est']:.1f}% "
            f"[{100 * e['model_vs_cp_RM']['ci95'][0]:.1f}, {100 * e['model_vs_cp_RM']['ci95'][1]:.1f}]; lambda {e['lambda']['est']:.3f}, "
            f"= 0 in {100 * e['lambda']['share_draws_zero']:.1f}% of draws")
    lines.append("CHECK OK: unpaired intervals equal the run summaries; percentiles agree by two computations")
    paths.results_file(f"lidc_band_paired{tag}.json").write_text(json.dumps(res, indent=1))
    paths.results_file(f"lidc_band_paired{tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
