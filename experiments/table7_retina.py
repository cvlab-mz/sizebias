"""Image bootstrap of the retinal curves of one segmenter run (--run, default dice1) on the four datasets, checkpointed per draw.

Readings: neutral sampling as sizebias/retina/real_data.py, with A = the noisier observer of ANCHOR and B = the other; cached in
<cache>/retina/<set>_<run>.npz by readings().
Per draw (images resampled with replacement; draw b uses default_rng([20261124, b]); draw -1 is the point estimate):
- common practice: S - A binned on A, S - B binned on B, S - mean binned on the two-reader mean (12 quantile bins);
- the model (MEM2, nu = 4) fitted with each observer as anchor: the curve on the observers' average scale (as
  real_data.model_curves), the curve on the anchor's own scale (m.a["S"] at m.g), the fitted inter-reader bias curve
  (m.a[other]) and the mean fitted noise of each observer;
- the reported model curve uses the noisier observer as anchor, by the fitted noise, as real_data.py.

  run      --sets stare,chasedb1,drive,fovea --boot 1000 --jobs N   (resumes: existing draw files are skipped)
  summary  percentile intervals, the difference curves (common practice minus model) on the average scale and on the
           matched (observer's own) scale with intervals, and the largest gaps over the supported range
Outputs: draws in <cache>/retina_boot/<set>/draw_<b>.npz; summary <results>/real_boot_<set>.json
Usage: python experiments/table7_retina.py run|summary [--sets ...] [--boot 1000] [--jobs 4] [--run dice1] [--quick]
  --quick: STARE only, point estimate and 2 draws (summary of the 2 draws).
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

CACHE = paths.CACHE
RAW, DRAWS = CACHE / "retina", CACHE / "retina_boot"
G_STD, G_FOVEA = np.linspace(2, 12, 41), np.linspace(2, 24, 89)
ANCHOR = {"stare": ("vk", "ah"), "chasedb1": ("2ndHO", "1stHO"), "drive": ("1st", "2nd"), "fovea": ("ve1", "ve2")}  # (A = noisier observer, B)
RUN = ["dice1"]          # segmenter run whose masks are read (data/masks/<set>/<run>/)
SEED = 20261124
_G = {}


def grid(name):
    return G_FOVEA if name == "fovea" else G_STD


def binned_curve(d, x, G, nq=12):
    q = np.quantile(x, np.linspace(0, 1, nq + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nq - 1)
    n = np.bincount(k, None, nq)
    xs, ys = np.bincount(k, x, nq) / n, np.bincount(k, d, nq) / n
    o = np.argsort(xs)
    return np.interp(G, xs[o], ys[o], left=np.nan, right=np.nan)


def curves(px, G):
    oA, oB, oS = px["oA"], px["oB"], px["oS"]
    both = oA & oB & oS
    mean = 0.5 * (px["A"] + px["B"])
    out = {"cp_A": binned_curve((px["S"] - px["A"])[oA & oS], px["A"][oA & oS], G),
           "cp_B": binned_curve((px["S"] - px["B"])[oB & oS], px["B"][oB & oS], G),
           "cp_mean": binned_curve((px["S"] - mean)[both], mean[both], G)}
    Y = {k: px[k] for k in "ABS"}
    O = {k: px["o" + k] for k in "ABS"}
    noise = {}
    for anc, oth in (("A", "B"), ("B", "A")):
        m = MEM2().fit(Y, O, anc)
        out[f"avg_{anc}"] = np.interp(G, m.g + m.a[oth] / 2, m.a["S"] - m.a[oth] / 2, left=np.nan, right=np.nan)
        out[f"own_{anc}"] = np.interp(G, m.g, m.a["S"], left=np.nan, right=np.nan)
        out[f"inter_{anc}"] = np.interp(G, m.g, m.a[oth], left=np.nan, right=np.nan)
        sel = (m.g >= 2) & (m.g <= 10)
        noise[anc] = (float(m.s["A"][sel].mean()), float(m.s["B"][sel].mean()))
    nA, nB = noise["A"]
    rep = "A" if nA >= nB else "B"                 # anchor on the noisier observer, as real_data.model_curves
    out["model"] = out[f"avg_{rep}"]
    out["anchor_is_A"] = np.array(rep == "A")
    out["role_swap_gap"] = np.array(np.sqrt(np.nanmean((out["avg_A"] - out["avg_B"]) ** 2)))
    out["noise_A_B"] = np.array(noise["A"])
    return out


def readings(name, run):
    """Per-image readings of one segmenter run, A = the noisier observer (cached in <cache>/retina/)."""
    out = RAW / f"{name}_{run}.npz"
    if out.exists():
        z = np.load(out)
        return {k: z[k] for k in z.files}
    from real_data import load as load_items, read
    items, obs = load_items(name, False, (run,))
    a, b = ANCHOR[name]
    rows = []
    for i, (stem, img, R1, R2, S) in enumerate(items):
        rA, rB = (R1, R2) if obs[0] == a else (R2, R1)
        r = read(img, rA, rB, S[run])
        r["img"] = np.full(len(r["A"]), i)
        rows.append(r)
    px = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **px)
    return px


def load(name):
    return readings(name, RUN[0])


def _dir(name):
    return DRAWS / (name if RUN[0] == "dice1" else f"{name}_{RUN[0]}")


def resample(px, b):
    if b < 0:
        return px
    imgs = np.unique(px["img"])
    pick = np.random.default_rng([SEED, b]).choice(imgs, len(imgs))
    rows = {i: np.flatnonzero(px["img"] == i) for i in imgs}
    idx = np.concatenate([rows[i] for i in pick])
    return {k: v[idx] for k, v in px.items()}


def _draw(b):
    name = _G["name"]
    f = _dir(name) / f"draw_{b:05d}.npz"
    if f.exists():
        return b
    out = curves(resample(_G["px"], b), grid(name))
    tmp = f.with_name(f.stem + ".part.npz")
    np.savez_compressed(tmp, **out)
    tmp.rename(f)
    return b


def _init(name, px, run):
    _G.update(name=name, px=px)
    RUN[0] = run


def run(sets, boot, jobs):
    for name in sets:
        px = load(name)
        (_dir(name)).mkdir(parents=True, exist_ok=True)
        pending = [b for b in range(-1, boot) if not (_dir(name) / f"draw_{b:05d}.npz").exists()]
        print(f"{name}: {len(np.unique(px['img']))} images, {len(px['A'])} points; {len(pending)} draws to do", flush=True)
        with Pool(jobs, initializer=_init, initargs=(name, px, RUN[0])) as p:
            for i, b in enumerate(p.imap_unordered(_draw, pending, chunksize=1), 1):
                if i % 25 == 0 or i == len(pending):
                    print(f"  {name}: {i}/{len(pending)} draws", flush=True)


def _support(px):
    t = px["oA"] & px["oB"] & px["oS"]
    return tuple(float(v) for v in np.percentile(0.5 * (px["A"][t] + px["B"][t]), [5, 95]))


def summary(sets, boot, tag=""):
    for name in sets:
        G = grid(name)
        px = load(name)
        lo, hi = _support(px)
        sup = (G >= lo) & (G <= hi)
        files = [_dir(name) / f"draw_{b:05d}.npz" for b in range(boot)]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            print(f"{name}: {len(missing)} draws missing, e.g. {missing[:3]}; summary not written")
            continue
        pt = dict(np.load(_dir(name) / "draw_-0001.npz"))
        dr = [dict(np.load(f)) for f in files]
        diffs = {"avg_cp_A": ("cp_A", "model"), "avg_cp_B": ("cp_B", "model"), "avg_cp_mean": ("cp_mean", "model"),
                 "own_cp_A": ("cp_A", "own_A"), "own_cp_B": ("cp_B", "own_B")}
        res = {"set": name, "raters_A_B": ANCHOR[name], "boot": boot, "seed": SEED, "grid_px": G.tolist(),
               "supported_px": [lo, hi], "curves": {}, "differences": {}, "scalars": {}}
        for k in ("cp_A", "cp_B", "cp_mean", "model", "avg_A", "avg_B", "own_A", "own_B", "inter_A", "inter_B"):
            v = np.array([d[k] for d in dr])
            res["curves"][k] = {"est": pt[k].tolist(), "lo": np.nanpercentile(v, 2.5, 0).tolist(),
                                "hi": np.nanpercentile(v, 97.5, 0).tolist()}
        for k, (a, b) in diffs.items():
            est = pt[a] - pt[b]
            v = np.array([d[a] - d[b] for d in dr])
            lo_, hi_ = np.nanpercentile(v, 2.5, 0), np.nanpercentile(v, 97.5, 0)
            dis = sup & ((lo_ > 0) | (hi_ < 0))
            i = int(np.nanargmax(np.where(sup, np.abs(est), -np.inf)))
            res["differences"][k] = {"est": est.tolist(), "lo": lo_.tolist(), "hi": hi_.tolist(),
                                     "largest_abs_gap_supported": float(abs(est[i])), "at_px": float(G[i]),
                                     "interval_at_largest": [float(lo_[i]), float(hi_[i])],
                                     "widths_disjoint_supported": G[dis].tolist()}
        for k in ("role_swap_gap",):
            v = np.array([float(d[k]) for d in dr])
            res["scalars"][k] = {"est": float(pt[k]), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
        res["scalars"]["anchor_is_A_share"] = float(np.mean([bool(d["anchor_is_A"]) for d in dr]))
        out = paths.results_file(f"real_boot_{name}{tag}.json")
        out.write_text(json.dumps(res, indent=1))
        print(f"{name}: role-swap gap {res['scalars']['role_swap_gap']}")
        for k, d in res["differences"].items():
            print(f"  {k:12s} largest |gap| {d['largest_abs_gap_supported']:.2f} px at {d['at_px']:.1f} px "
                  f"[{d['interval_at_largest'][0]:+.2f}, {d['interval_at_largest'][1]:+.2f}]; "
                  f"disjoint at {len(d['widths_disjoint_supported'])} grid widths")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--sets", default="stare,chasedb1,drive,fovea")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--run", default="dice1", help="segmenter run (mask folder), e.g. frangi after sizebias/retina/frangi.py")
    ap.add_argument("--quick", action="store_true", help="STARE only, 2 draws")
    a = ap.parse_args()
    RUN[0] = a.run
    if a.quick:
        a.sets, a.boot = "stare", 2
    sets = a.sets.split(",")
    if a.cmd == "run":
        run(sets, a.boot, a.jobs)
    else:
        summary(sets, a.boot, ("" if a.run == "dice1" else f"_{a.run}") + ("_quick" if a.quick else ""))


if __name__ == "__main__":
    main()
