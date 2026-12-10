"""Retinal datasets: two observers plus a segmenter, common practice against the measurement-error model.

For each dataset and each segmenter run (masks in data/masks/<set>/<run>/<stem>_mask.png; the runs of the article are
two networks trained with soft Dice + cross-entropy, dice1 and dice2, and two with cbDice, cbdice1 and cbdice2),
sampling is neutral: the core points and normals of the majority mask of the two observers and the segmenter, with
every reading optional.
- Common practice: d = w_S - w_R binned on w_R, for R = each observer; d = w_S - consensus binned on the consensus.
- Model: MEM2 fitted with each observer as anchor; the consensus curve b_S(x) = a_S - a_other / 2 at
  x = W' + a_other / 2; the reported curve uses the noisier observer as anchor (larger mean fitted noise SD, 2 to 10
  px); the role-swap gap is the RMSE between the two anchors' curves.
- Intervals: 95% percentile image bootstrap (images resampled with replacement), for every curve.
- Loss comparison: (Dice runs mean) minus (cbDice runs mean) of the consensus curves, with the bootstrap.
With --standin, the Frangi segmenter (sizebias/retina/frangi.py) replaces the networks (a test of the code without masks).
Usage: python sizebias/retina/real_data.py [--standin] [--boot 100] [--runs dice1,cbdice1] [--sets stare,chasedb1] [--quick]
  --quick: STARE only, the Frangi stand-in, no bootstrap.
"""
import argparse, json, pathlib, sys

import numpy as np
from PIL import Image

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import width as gw  # noqa: E402
from observers import DATASETS, gray, require  # noqa: E402
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

RUNS = ("dice1", "dice2", "cbdice1", "cbdice2")
G = np.linspace(2, 12, 41)
G_FOVEA = np.linspace(2, 24, 89)     # FOVEA: wider vessels in px, 0.25 px step as G; run with --sets fovea alone
MASKS = paths.DATA / "masks"


def mask_path(name, run, stem):
    """Segmenter mask of one image: data/masks/<set>/<run>/<stem>_mask.png (nonzero = vessel)."""
    return MASKS / name / run / f"{stem}_mask.png"


def load(name, standin, runs=RUNS):
    require(name)
    if not standin:
        for r in runs:
            paths.require(MASKS / name / r, name, f"segmenter masks of run {r} (data/masks/{name}/{r}/<stem>_mask.png)")
    ds = DATASETS[name]
    d = ds["dir"]
    o1, o2 = ds["obs"]
    items = []
    for stem in sorted(f.stem for f in d.glob(ds["glob"])):
        img = np.array(Image.open(ds["img"](d, stem)).convert("RGB"))
        A, B = gray(ds["obs"][o1](d, stem)), gray(ds["obs"][o2](d, stem))
        S = {}
        if standin:
            from frangi import frangi_segmenter
            fr = frangi_segmenter(img)                  # one stand-in mask, shared by all runs
        for r in runs:
            if standin:
                S[r] = fr
            else:
                S[r] = np.array(Image.open(mask_path(name, r, stem))) > 0
        items.append((stem, img, A, B, S))
    return items, (o1, o2)


def read(img, A, B, S):
    C = (A.astype(int) + B + S) >= 2
    cy, cx, sk, eL = gw.core_pixels(C, img)
    out = {}
    for k, M in (("A", A), ("B", B), ("S", S)):
        _, wk, mk = gw.profile_widths(C, M, cy, cx, eL, sk)
        out[k], out["o" + k] = np.where(mk, wk, np.nan), mk
    return out


def binned_curve(d, x, nq=12):
    q = np.quantile(x, np.linspace(0, 1, nq + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nq - 1)
    n = np.bincount(k, None, nq)
    xs, ys = np.bincount(k, x, nq) / n, np.bincount(k, d, nq) / n
    o = np.argsort(xs)
    return np.interp(G, xs[o], ys[o], left=np.nan, right=np.nan)


def model_curves(px):
    Y = {k: px[k] for k in ("A", "B", "S")}
    O = {k: px["o" + k] for k in ("A", "B", "S")}
    cur, noise = {}, {}
    for anc, oth in (("A", "B"), ("B", "A")):
        m = MEM2().fit(Y, O, anc)
        x = m.g + m.a[oth] / 2
        cur[anc] = np.interp(G, x, m.a["S"] - m.a[oth] / 2, left=np.nan, right=np.nan)
        sel = (m.g >= 2) & (m.g <= 10)
        noise[anc] = (float(m.s["A"][sel].mean()), float(m.s["B"][sel].mean()))
    nA, nB = noise["A"]
    anchor = "A" if nA >= nB else "B"            # anchor on the noisier rater
    return cur[anchor], anchor, float(np.sqrt(np.nanmean((cur["A"] - cur["B"]) ** 2))), noise["A"]


def estimates(rows):
    px = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    both = px["oA"] & px["oB"] & px["oS"]
    cons = 0.5 * (px["A"] + px["B"])
    out = {"common practice, on rater A": binned_curve((px["S"] - px["A"])[px["oA"] & px["oS"]],
                                                       px["A"][px["oA"] & px["oS"]]),
           "common practice, on rater B": binned_curve((px["S"] - px["B"])[px["oB"] & px["oS"]],
                                                       px["B"][px["oB"] & px["oS"]]),
           "two-rater common practice, on consensus": binned_curve((px["S"] - cons)[both], cons[both])}
    mc, anchor, gap, noise = model_curves(px)
    out["model (consensus)"] = mc
    return out, {"anchor": anchor, "role_swap_gap": gap, "noise_sd_A_B": noise, "points": int(len(px["A"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standin", action="store_true")
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--runs", default=",".join(RUNS), help="comma-separated subset of the segmenter runs")
    ap.add_argument("--sets", default="stare,chasedb1", help="datasets; FOVEA alone: --sets fovea (own grid)")
    ap.add_argument("--quick", action="store_true", help="STARE only, Frangi stand-in, no bootstrap")
    a = ap.parse_args()
    if a.quick:
        a.sets, a.standin, a.boot = "stare", True, 0
    global G
    if "fovea" in a.sets.split(","):
        assert a.sets == "fovea", "run FOVEA alone (own grid)"
        G = G_FOVEA
    runs = tuple(a.runs.split(","))
    rng = np.random.default_rng(20261112)
    report = {"standin": a.standin, "grid_px": G.tolist(), "datasets": {}}
    sets = tuple(a.sets.split(","))
    for name in sets:
        items, obs = load(name, a.standin, runs)
        n = len(items)
        per = {r: [read(img, A, B, S[r]) for _, img, A, B, S in items] for r in runs}
        boots = [rng.integers(0, n, n) for _ in range(a.boot)]
        res = {"raters": obs, "runs": {}}
        for r in runs:
            est, info = estimates(per[r])
            bs = {k: [] for k in est}
            for idx in boots:
                e, _ = estimates([per[r][i] for i in idx])
                for k in e:
                    bs[k].append(e[k])
            nanv = np.full(len(G), np.nan)
            res["runs"][r] = {"info": info, "curves": {k: {"est": est[k].tolist(),
                              "lo": (np.nanpercentile(bs[k], 2.5, 0) if bs[k] else nanv).tolist(),
                              "hi": (np.nanpercentile(bs[k], 97.5, 0) if bs[k] else nanv).tolist()}
                              for k in est}, "boot": {k: (np.array(v) if v else np.full((1, len(G)), np.nan)).tolist()
                                                      for k, v in bs.items()}}
            print(f"{name} {r}: anchor {info['anchor']}, role-swap gap {info['role_swap_gap']:.2f} px, "
                  f"noise SD A/B {np.round(info['noise_sd_A_B'], 2)}, points {info['points']}", flush=True)
            for k in est:
                c = res["runs"][r]["curves"][k]
                print(f"   {k:>42}: " + " ".join(f"{G[i]:.0f}:{c['est'][i]:+.2f}" for i in range(0, len(G), 8)))
        # loss comparison: Dice runs minus cbDice runs (only when all four runs are present)
        for k in (res["runs"]["dice1"]["curves"] if set(RUNS) <= set(runs) else []):
            ea = (np.array(res["runs"]["dice1"]["curves"][k]["est"]) + np.array(res["runs"]["dice2"]["curves"][k]["est"])) / 2
            eb = (np.array(res["runs"]["cbdice1"]["curves"][k]["est"]) + np.array(res["runs"]["cbdice2"]["curves"][k]["est"])) / 2
            ba = (np.array(res["runs"]["dice1"]["boot"][k]) + np.array(res["runs"]["dice2"]["boot"][k])) / 2
            bb = (np.array(res["runs"]["cbdice1"]["boot"][k]) + np.array(res["runs"]["cbdice2"]["boot"][k])) / 2
            diff, lo, hi = ea - eb, np.nanpercentile(ba - bb, 2.5, 0), np.nanpercentile(ba - bb, 97.5, 0)
            res.setdefault("loss_difference_dice_minus_cbdice", {})[k] = {"est": diff.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
            print(f"  Dice - cbDice {k:>42}: " + " ".join(
                f"{G[i]:.0f}:{diff[i]:+.2f}[{lo[i]:+.2f},{hi[i]:+.2f}]" for i in range(0, len(G), 8)))
        for r in runs:
            del res["runs"][r]["boot"]
        report["datasets"][name] = res
    tag = ("_standin" if a.standin else "") + (f"_boot{a.boot}" if a.boot else "_point") + \
        ("" if runs == RUNS else "_" + "-".join(runs)) + \
        ("" if sets == ("stare", "chasedb1") else "_" + "-".join(sets)) + ("_quick" if a.quick else "")
    out = paths.results_file(f"real_data{tag}.json")
    out.write_text(json.dumps(report, indent=1))
    print(f"written {out}")


if __name__ == "__main__":
    main()
