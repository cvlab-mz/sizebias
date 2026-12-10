"""Redrawn segmenters with non-quadratic true bias curves in the phantom. Descriptive, no rule.

True bias at true width w (px):
  sigmoid     0.3 + 1.0 tanh((w - 6)/2)
  kinked      0.3 + 0.25 max(0, w - 6) - 0.15 max(0, 6 - w)
  asymmetric  0.3 + 1.5 max(0, u)^2, u = (w - 6)/6
Cells: the two dataset-matched regimes (1.05/0.50, 0.93/0.66), seeds 2000, blocks 0-9, 24 images per cell; readers A
and B drawn as in the paper experiment (same seeds and streams), the segmenter redrawn with each shape; majority-mask
sampling. Cells in <cache>/shapes/<shape>/.
Estimators and scores as experiments/tableS4_further_segmenters.py (binned on A, instrumental, MEM2 nu = 30, combination, the
two mean-based comparators on A's scale; binned on the two-reader mean and nu = 30 on the reader-average scale; nu = 4
on both scales against the Student-t location truth), RMSE over the supported range, targets own sample ("own") and
population ("pop"). Paired block bootstrap, 10,000 draws, seed 0.
Checks: the generator with the quadratic bias reproduces a paper-experiment cell of sizebias/phantom/cells.py exactly; the
smallest slope of w + bias(w) over 1-16 px is positive for every shape (the reading increases with the true width).
  check    the two checks        cells / fit / summary -> results/bias_shapes.{json,txt}
--quick: regime 1.05/0.50, blocks 0-1 (the check uses the curvature -1.0 cell of block 0).
Usage: python experiments/tableS4_bias_shapes.py <cmd> [--jobs N] [--quick]
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import score_cells as SC  # noqa: E402
import paths  # noqa: E402
from table1_phantom_accuracy import NBOOT  # noqa: E402
import tableS4_further_segmenters as FS  # noqa: E402
import tableS3_oracle_sampling as OS  # noqa: E402

SEED0, NB = 2000, 10
SHAPES_DIR = SC.CACHE / "shapes"
RT = {"1.05/0.50": "_mA1.05_mB0.50", "0.93/0.66": "_mA0.93_mB0.66"}
CHECK = ["0.93/0.66", 0.5]
QUICK = [False]
SHAPES = {"sigmoid": lambda w: 0.3 + 1.0 * np.tanh((w - 6.0) / 2.0),
          "kinked": lambda w: 0.3 + 0.25 * np.maximum(0.0, w - 6.0) - 0.15 * np.maximum(0.0, 6.0 - w),
          "asymmetric": lambda w: 0.3 + 1.5 * np.maximum(0.0, (w - 6.0) / 6.0) ** 2}
DIFFS = {"cp_minus_ti": ("cp_A", "ti"), "ti_minus_gs": ("ti", "gs"), "ti_minus_mem": ("ti", "mem30_A"),
         "cpmean_minus_modelavg": ("cp_mean", "mem30_avg"), "ba_minus_ti": ("ba", "ti"), "mb_minus_ti": ("mb", "ti")}


def set_quick():
    """Smallest setting: one regime, two blocks."""
    global RT, NB
    RT = {"1.05/0.50": "_mA1.05_mB0.50"}
    NB = 2
    CHECK[:] = ["1.05/0.50", -1.0]
    QUICK[0] = True


def _pool(jobs):
    """Worker pool; spawned workers do not inherit the --quick setting, so each repeats it."""
    return Pool(jobs, initializer=set_quick if QUICK[0] else None)


def cell(shape, tag, b):
    return SHAPES_DIR / shape / f"s{SEED0}{tag}_c+0.0_b{b}.npz"


def _gen(a):
    shape, tag, b = a
    return OS.gen_cell(cell(shape, tag, b), tag, b, "maj", {}, SHAPES[shape])


def _fit(a):
    shape, tag, b = a
    FS.fit_cell((cell(shape, tag, b), SHAPES_DIR / shape))


def _score(a):
    shape, tag, b = a
    return a, FS.score_cell(cell(shape, tag, b), SHAPES_DIR / shape)


def min_slope():
    w = np.linspace(1, 16, 15001)
    return {s: float(np.min(np.diff(w + f(w)) / np.diff(w))) for s, f in SHAPES.items()}


def check():
    ok = True
    for s, v in min_slope().items():
        ok &= v > 0
        print(f"CHECK {'OK' if v > 0 else 'FAIL'}: {s}: smallest slope of w + bias(w) over 1-16 px {v:.3f}")
    tag, c = RT[CHECK[0]], CHECK[1]
    ref = OS.cell("maj_base", tag, c, 0)
    if not ref.exists():
        sys.exit(f"paper-experiment cell {ref} missing; make it with sizebias/phantom/cells.py")
    g = OS.gen_cell(OS.ORACLE / "check" / f"base_{OS.name(tag, c, 0)}", tag, 0, "maj", {}, OS.quad(c))
    d = OS._same(ref, g)
    ok &= d == 0
    print(f"CHECK {'OK' if d == 0 else 'FAIL'}: generator with the quadratic bias against the cached paper-experiment cell, max |diff| {d:.2e}")
    return ok


def summary(jobs):
    pending = [(s, tag, b) for s in SHAPES for tag in RT.values() for b in range(NB)]
    with _pool(jobs) as p:
        R = dict(p.imap_unordered(_score, pending, chunksize=1))
    idx = np.random.default_rng(0).integers(0, NB, (NBOOT, NB))
    lc = max(R[a][("truth_code_check", "own")] for a in pending)
    res = {"targets": "own: own-sample truth, pop: population truth; each width bin placed at the mean of the reference reading",
           "min_slope": min_slope(), "truth_code_check_max": lc, "shapes": {}}
    lines = [f"CHECK {'OK' if lc <= 1e-12 else 'FAIL'}: mean truth on A's scale equals the score_cells targets in all {len(pending)} cells (max |diff| {lc:.2e})"]
    for s in SHAPES:
        res["shapes"][s] = {}
        for r, tag in RT.items():
            sc = [R[(s, tag, b)] for b in range(NB)]
            e = FS.block_table(sc, idx, DIFFS)
            e["target_range_px"] = float(np.mean([x[("bias_range", "own")] for x in sc]))
            e["em"] = {"iters30_max": float(max(x[("iters30", "own")] for x in sc)), "iters4_max": float(max(x[("iters4", "own")] for x in sc))}
            res["shapes"][s][r] = e
            for t in ("own", "pop"):
                o = e[t]
                f3 = lambda k: f"{o[k]['mean']:+.3f} [{o[k]['ci95'][0]:+.3f}, {o[k]['ci95'][1]:+.3f}]"
                lines.append(f"{s:>10} {r:>10} {t:>10}: cp_A {o['cp_A']:.3f} ti {o['ti']:.3f} mem30 {o['mem30_A']:.3f} gs {o['gs']:.3f} | cp_A-ti {f3('cp_minus_ti')} "
                             f"ti-gs {f3('ti_minus_gs')} | avg: cp_mean {o['cp_mean']:.3f} mem30 {o['mem30_avg']:.3f} diff {f3('cpmean_minus_modelavg')}"
                             + (f" | nu4 vs robust: A {o['mem4_A_vs_rob']:.3f} avg {o['mem4_avg_vs_rob']:.3f}" if t == "own" else ""))
    txt = "\n".join(lines)
    print(txt)
    stem = "bias_shapes_quick" if QUICK[0] else "bias_shapes"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text(txt + "\n")
    return lc <= 1e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cells", "fit", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, blocks 0-1")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    pending = [(s, tag, b) for s in SHAPES for tag in RT.values() for b in range(NB)]
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "cells":
        if not check():
            sys.exit("HARD STOP: check failed")
    job = {"cells": _gen, "fit": _fit}.get(a.cmd)
    if job:
        with _pool(a.jobs) as p:
            for i, _ in enumerate(p.imap_unordered(job, pending, chunksize=1), 1):
                if i % 10 == 0:
                    print(f"{a.cmd} {i}/{len(pending)}", flush=True)
        print(f"{a.cmd} done", flush=True)
    else:
        ok = summary(a.jobs)
        print("summary done", flush=True)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
