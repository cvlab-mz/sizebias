"""Role-swap gap of the model over each retinal dataset's supported consensus range (descriptive).

For each dataset and segmenter run, MEM2 (nu = 4) is fitted with each observer as anchor; the gap is the RMSE between
the two anchors' curves on the observers' average scale, over 2-12 px and over the supported range (5th to 95th
percentile of the two-observer mean over triple-read locations, from 2 px).
Inputs: the readings of experiments/table7_retina.py (<cache>/retina/<set>_<run>.npz; made from the masks when missing).
Usage: python experiments/table7_retina_support.py [--sets stare,chasedb1,drive] [--runs dice1,cbdice1] [--jobs 6] [--quick]
  --quick: STARE, run dice1 only.
"""
import argparse
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from real_data import G  # noqa: E402
from mem_model import MEM2  # noqa: E402
import table7_retina as RB  # noqa: E402
import paths  # noqa: E402


def job(a):
    name, run = a
    px = RB.readings(name, run)
    t = px["oA"] & px["oB"] & px["oS"]; c = (px["A"][t] + px["B"][t]) / 2
    lo, hi = np.percentile(c, [5, 95])
    Y = {k: px[k] for k in "ABS"}; O = {k: px["o" + k] for k in "ABS"}
    cur = {}
    for anc, oth in (("A", "B"), ("B", "A")):
        m = MEM2().fit(Y, O, anc)
        x = m.g + m.a[oth] / 2
        cur[anc] = np.interp(G, x, m.a["S"] - m.a[oth] / 2, left=np.nan, right=np.nan)
    d = cur["A"] - cur["B"]
    full = float(np.sqrt(np.nanmean(d ** 2)))
    s = (G >= max(2, lo)) & (G <= hi)
    sup = float(np.sqrt(np.nanmean(d[s] ** 2)))
    return name, run, dict(range=[float(max(2, lo)), float(hi)], gap_2_12=full, gap_supported=sup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="stare,chasedb1,drive")
    ap.add_argument("--runs", default="dice1,cbdice1")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="STARE, run dice1 only")
    a = ap.parse_args()
    if a.quick:
        a.sets, a.runs = "stare", "dice1"
    pending = [(n, r) for n in a.sets.split(",") for r in a.runs.split(",")]
    for n, r in pending:                     # build missing readings serially (and stop early on missing data)
        RB.readings(n, r)
    with Pool(a.jobs) as p:
        out = p.map(job, pending)
    for n, r, v in out:
        print(n, r, {k: (np.round(x, 2).tolist() if isinstance(x, list) else round(x, 3)) for k, x in v.items()})
    f = paths.results_file("retina_support" + ("_quick" if a.quick else "") + ".json")
    f.write_text(json.dumps({f"{n}_{r}": v for n, r, v in out}, indent=1))
    print(f"written {f}")


if __name__ == "__main__":
    main()
