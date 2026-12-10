"""Can the consistency checks used on real data detect the two most damaging violations?

On the robustness cells (seeds 2000, blocks 0-9, curvatures -1.0, +0.5, +1.5, the four realistic regimes) we compute,
as the anchor step of experiments/table5_robustness.py:
  swap_gap          role-swap gap: RMSE between the average-scale curves (MEM2 nu = 4) fitted with A and with B as anchor
  ti_model_gap_A/B  RMSE between the instrumental estimator and MEM2 nu = 30 with A (or B) as anchor
for the unperturbed cells (base), the biased-anchor cells (AB: anchor reads 1.10 w + 0.3 px) and the shared-error
cells (SR50: 0.5 px offset shared by the two readers). Per block: mean over curvatures. A check detects a violation in
a regime if the paired change (condition minus base) has a 95% block-bootstrap interval above zero (10,000 draws,
seed 0).
  cells    make base, AB and SR50 cells:  <cache>/robustness/{base_checks,AB,SR50}/
  anchor   the three gaps per cell (cached as <cache>/est/anchor_<kind>_checks_<stem>.json)
  summary  results/consistency_checks.{json,txt}
Usage: python experiments/table6_consistency_checks.py <cells|anchor|summary> [--jobs N] [--quick]
  --quick: regime 1.05/0.50, curvature +0.5, 2 blocks
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table5_robustness as B  # noqa: E402
import paths  # noqa: E402

KINDS = {"base": "base_checks", "AB": "AB", "SR50": "SR50"}
CHECKS = ("swap_gap", "ti_model_gap_A", "ti_model_gap_B")


def _cell(a):
    kind, tag, c, b = a
    return B.make_cell("base" if kind == "base" else kind, tag, c, b, B.ROB / KINDS[kind])


def _pending():
    return [(k, tag, c, b) for k in KINDS for tag in B.RT.values() for c in B.CURVS for b in range(B.NB)]


def _anchor(a):
    kind, tag, c, b = a
    f = B.ROB / KINDS[kind] / f"s{B.SEED0}{tag}_c{c:+.1f}_b{b}.npz"
    return B._anchor_job((kind + "_checks", f))


def summary():
    rng = np.random.default_rng(0)
    idx = rng.integers(0, B.NB, (B.NBOOT, B.NB))
    res, lines = {"regimes": {}}, []
    for r, tag in B.RT.items():
        per = {}
        for kind in KINDS:
            for b in range(B.NB):
                v = [json.loads((B.SC.CACHE / "est" /
                                 f"anchor_{kind}_checks_s{B.SEED0}{tag}_c{c:+.1f}_b{b}.json").read_text())
                     for c in B.CURVS]
                for k in CHECKS:
                    per.setdefault((kind, k), []).append(float(np.mean([x[k] for x in v])))
        e = {}
        for kind in ("AB", "SR50"):
            for k in CHECKS:
                base, cond = np.array(per[("base", k)]), np.array(per[(kind, k)])
                d = cond - base
                ci = B.interval(d, idx)
                e[f"{kind}_{k}"] = {"base": float(base.mean()), "condition": float(cond.mean()),
                                    "change": float(d.mean()), "ci95": ci, "detects": bool(ci[0] > 0)}
        res["regimes"][r] = e
        lines.append(f"{r:>10}: " + "  ".join(
            f"{k} {v['base']:.3f}->{v['condition']:.3f} ({v['change']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
            f"{' DETECTS' if v['detects'] else ''})" for k, v in e.items()))
    txt = "\n".join(lines)
    print(txt)
    stem = "consistency_checks_quick" if B.QUICK[0] else "consistency_checks"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cells", "anchor", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature +0.5, 2 blocks")
    a = ap.parse_args()
    if a.quick:
        B.set_quick()
    if a.cmd == "cells":
        with Pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(_cell, _pending()), 1):
                if i % 20 == 0:
                    print(f"cells {i}/{len(_pending())}", flush=True)
    elif a.cmd == "anchor":
        with Pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(_anchor, _pending(), chunksize=1), 1):
                if i % 20 == 0:
                    print(f"anchor {i}/{len(_pending())}", flush=True)
    else:
        summary()


if __name__ == "__main__":
    main()
