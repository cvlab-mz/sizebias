"""Fold-consistent size-band analysis in LIDC-IDRI (Table 9 and every band figure of the article).

The segmenter is two networks of one recipe: the nodules of patient half 1 are read by the network trained on half 2,
and the reverse (data_prep/lidc_export.py). Here every reading is corrected with a curve of the network that made it,
fitted on patients disjoint from the patient corrected: inside each patient half (one network) the patients are split
into two parts by a seeded permutation (seed [SEED, 13, half index], fixed on the patients of the primary load and
carried through the samples and the resamples); the curves are fitted on one part and applied to the other part, and
the reverse.

Inputs: the crops (lidc_read.load; default data/lidc/crops); <results>/lidc_{primary,ge3}.json of
experiments/table8_lidc.py (run --sample <sample> --boot 2000 --slim; the fold difference of the robust curve comes
from the per-half fits stored in every draw); the draws of experiments/tableS6_lidc_extended.py (code-path check).
Samples: primary (two to four readers) and ge3 (three or four readers). Draws: the point estimate (draw -1) and the
2,000 patient resamples of table8_lidc.py (table8_lidc._resample with default_rng([SEED, b])).
Per draw and part: robust model (nu = 4) and near-Gaussian model (nu = 30), slot R1 as anchor, reader-average scale;
consensus-mask and reader-mean binned curves (12 bins). Bands at 6 and 8 mm by table8_lidc.correct and table8_lidc.band.
Outputs per draw: band-change shares between corrections, agreement with the readers' band on four-reader nodules
(pooled and per network), iteration counts, flag (a fit at the iteration limit, or |robust curve| above 3 mm on the
supported range of a part). From the point estimate: the share of changed nodules within 0.5 mm of a threshold.
  check    (i) with the half split and the other-half pairing the code reproduces the band shares in the draws of
           tableS6_lidc_extended.py (point and first draws, 1e-12); (ii) synthetic nodules whose segmenter bias
           differs by 0.4 mm between the halves: the fold-consistent correction agrees with the readers' band at least
           as often as no correction and more often than the cross-network correction; (iii) per-half point fits
           reproduce the values stored by table8_lidc.py
  run      all draws (checkpoints <cache>/lidc_bands/<sample>/draw_<b>.json), then the summary
  summary  <results>/lidc_bands.{json,txt} and lidc_bands_draws.json
Usage: python experiments/table9_lidc_bands.py <check|run|summary> [--boot 2000] [--jobs N] [--crops DIR] [--quick]
  --quick: primary sample only, the point estimate and 2 draws (after python experiments/table8_lidc.py run --quick and
           python experiments/tableS6_lidc_extended.py --quick); intervals need at least 10 draws and are left empty.
"""
import argparse, json, pathlib, sys, time

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table8_lidc as LR  # noqa: E402
from lidc_read import load, require_crops, SEED, CROPS  # noqa: E402
import paths  # noqa: E402

CKPT = paths.CACHE / "lidc_bands"
CKPT_EXT = paths.CACHE / "lidc_extended"
OUT = paths.RESULTS
SAMPLES = {"primary": None, "ge3": (3, 4)}
ARMS = ("model", "nu30", "cp_C50", "cp_RM")
HALVES = ("half1", "half2")
SZ_IDX = (1, 2, 3, 4)                                 # 6, 8, 10, 15 mm in table8_lidc.SIZES
CAP = 300
CHANGES = (("model", "cp_C50"), ("nu30", "cp_C50"), ("model", "nu30"), ("model", "cp_RM"), ("nu30", "cp_RM"))
PAIRED = {"model_minus_rawS": ("model", "rawS"), "model_minus_cp_C50": ("model", "cp_C50"), "nu30_minus_rawS": ("nu30", "rawS"),
          "cp_C50_minus_rawS": ("cp_C50", "rawS"), "model_minus_nu30": ("model", "nu30"), "cp_RM_minus_rawS": ("cp_RM", "rawS")}
QUICK = [False]


def _tag():
    return "_quick" if QUICK[0] else ""


def _ckpt():
    return CKPT.with_name(CKPT.name + _tag())


def _samples():
    return ("primary",) if QUICK[0] else tuple(SAMPLES)


def add_parts(px):
    """Part label (a or b) of every nodule: a seeded split of the patients inside each half."""
    part = np.empty(len(px["img"]), dtype="<U1")
    for h in HALVES:
        pats = np.unique(px["img"][px["half"] == h])
        perm = np.random.default_rng([SEED, 13, HALVES.index(h)]).permutation(pats)
        a = set(perm[: len(perm) // 2].tolist())
        m = px["half"] == h
        part[m] = np.where([p in a for p in px["img"][m]], "a", "b")
    return dict(px, part=part)


def sample(name, crops=CROPS, px0=None):
    if px0 is None:
        px0, info = load(crops)
    else:
        info = {}
    px = add_parts(px0)                              # split fixed on the primary load
    rd = SAMPLES[name]
    if rd is not None:
        keep = (px["n_ann"] >= rd[0]) & (px["n_ann"] <= rd[1])
        px = {k: v[keep] for k, v in px.items()}
    info = dict(info, sample=name, clusters=int(len(px["S"])), patients=int(len(np.unique(px["img"]))))
    return px, info, LR.support(px)


def curves(q, sup):
    """The four correction curves fitted on the nodules q, with the iteration counts and the largest |robust curve|."""
    m_rob, m_ng = LR.fit(q, "R1", 4.0), LR.fit(q, "R1", 30.0)
    cps = LR.cp_curves(q)
    c = {"model": LR.ra_curve(m_rob), "nu30": LR.ra_curve(m_ng), "cp_C50": cps["cp_C50"], "cp_RM": cps["cp_RM"]}
    return c, [int(m_rob.iters), int(m_ng.iters)], float(np.nanmax(np.abs(c["model"][LR._in(sup)])))


def corrected(px, sup, pairing="fold"):
    """Corrected diameters per arm. pairing 'fold': curves of the same half, fitted on the other part of its patients.
    pairing 'cross': curves fitted on the other half (the pairing of table8_lidc.clinical), for the code-path check."""
    o = px["oS"]
    xh = {a: np.full(len(o), np.nan) for a in ARMS}
    its, ramax = [], []
    if pairing == "fold":
        for h in HALVES:
            cv = {}
            for p in "ab":
                sel = (px["half"] == h) & (px["part"] == p)
                cv[p], it, rm = curves({k: v[sel] for k, v in px.items()}, sup)
                its += it
                ramax.append(rm)
            for p, other in (("a", "b"), ("b", "a")):
                sel = o & (px["half"] == h) & (px["part"] == p)
                for a in ARMS:
                    xh[a][sel] = LR.correct(px["S"][sel], cv[other][a])
    else:
        cv = {}
        for h in HALVES:
            cv[h], it, rm = curves({k: v[px["half"] == h] for k, v in px.items()}, sup)
            its += it
            ramax.append(rm)
        for h, other in (("half1", "half2"), ("half2", "half1")):
            sel = o & (px["half"] == h)
            for a in ARMS:
                xh[a][sel] = LR.correct(px["S"][sel], cv[other][a])
    return xh, its, ramax


def tables(px, xh):
    o = px["oS"]
    b = {a: LR.band(xh[a]) for a in ARMS}
    b["rawS"] = LR.band(np.where(o, px["S"], np.nan))
    rb = LR.band(px["RM"])
    out = {f"{x}_vs_{y}": float(np.mean(b[x][o] != b[y][o])) for x, y in CHANGES}
    four = o & (px["n_ann"] == 4)
    out["n_four"] = int(four.sum())
    for a in ARMS + ("rawS",):
        out[f"agree_RM_{a}"] = float(np.mean(b[a][four] == rb[four])) if four.any() else None
    for h in HALVES:
        f = four & (px["half"] == h)
        oh = o & (px["half"] == h)
        out[h] = {"n_four": int(f.sum()), "n": int(oh.sum()), "model_vs_cp_C50": float(np.mean(b["model"][oh] != b["cp_C50"][oh]))}
        for a in ARMS + ("rawS",):
            out[h][f"agree_RM_{a}"] = float(np.mean(b[a][f] == rb[f])) if f.any() else None
    return out


def one_draw(px0, sup, b, keep_points=False):
    px = px0 if b < 0 else LR._resample(px0, np.random.default_rng([SEED, b]))
    t0 = time.time()
    xh, its, ramax = corrected(px, sup)
    r = {"bands": tables(px, xh), "iters": its, "model_ra_max_abs": max(ramax),
         "flag": bool(any(i >= CAP for i in its) or max(ramax) > 3.0), "seconds": time.time() - t0}
    if keep_points:                                   # point estimate: per-nodule values for the near-threshold count
        o = px["oS"]
        r["points"] = {"S": px["S"][o], "RM": px["RM"][o], "n_ann": px["n_ann"][o], "img": px["img"][o],
                       "half": [str(x) for x in px["half"][o]], "part": [str(x) for x in px["part"][o]],
                       **{f"x_{a}": xh[a][o] for a in ARMS}}
        r["parts"] = {f"{h}{p}": sorted(int(i) for i in np.unique(px["img"][(px["half"] == h) & (px["part"] == p)]))
                      for h in HALVES for p in "ab"}
        r["part_nodules"] = {f"{h}{p}": int(((px["half"] == h) & (px["part"] == p)).sum()) for h in HALVES for p in "ab"}
    return LR._jsonable(r)


_G = {}


def _init(name, crops, ckpt):
    px, info, sup = sample(name, crops)
    _G.update(name=name, px=px, sup=sup, ckpt=ckpt)


def _job(b):
    f = _G["ckpt"] / _G["name"] / f"draw_{b:05d}.json"
    if f.exists():
        return b, None
    try:
        r = one_draw(_G["px"], _G["sup"], b, keep_points=b < 0)
    except Exception as e:                            # a failed draw is recorded, not hidden
        r = {"error": repr(e)}
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(r))
    tmp.rename(f)
    return b, r.get("error")


def run(boot, jobs, crops=CROPS):
    from multiprocessing import Pool
    ckpt = _ckpt()
    for name in _samples():
        (ckpt / name).mkdir(parents=True, exist_ok=True)
        pending = [b for b in range(-1, boot) if not (ckpt / name / f"draw_{b:05d}.json").exists()]
        print(f"{name}: {len(pending)} draws to do", flush=True)
        t0 = time.time()
        with Pool(jobs, initializer=_init, initargs=(name, crops, ckpt)) as p:
            for i, (b, err) in enumerate(p.imap_unordered(_job, pending, chunksize=1), 1):
                if err:
                    print(f"  draw {b} ERROR {err}", flush=True)
                if i % 100 == 0 or i == len(pending):
                    print(f"  {name}: {i}/{len(pending)} draws, {time.time() - t0:.0f} s", flush=True)
    summary(boot, crops)


def _run_file(name):
    f = OUT / f"lidc_{name}{_tag()}.json"
    if not f.exists():
        sys.exit(f"{f} not found. Run first: python experiments/table8_lidc.py run --sample {name} "
                 + ("--quick" if QUICK[0] else "--boot 2000 --slim"))
    return json.loads(f.read_text())


# ------------------------------------------------------------------------------------------------- checks
def check(crops=CROPS):
    ok = True
    ext = CKPT_EXT.with_name(CKPT_EXT.name + _tag())
    last = 2 if QUICK[0] else 4
    for name in _samples():                           # (i) code path: half split and cross pairing against the extended draws
        px, info, sup = sample(name, crops)
        worst = 0.0
        for b in range(-1, last):
            fe = ext / name / f"draw_{b:05d}.json"
            if not fe.exists():
                sys.exit(f"{fe} not found. Run first: python experiments/tableS6_lidc_extended.py " + ("--quick" if QUICK[0] else "run"))
            q = px if b < 0 else LR._resample(px, np.random.default_rng([SEED, b]))
            xh, _, _ = corrected(q, sup, "cross")
            t = tables(q, xh)
            ref = json.loads(fe.read_text())["ext"]["bands"]
            for k in ("model_vs_cp_C50", "nu30_vs_cp_C50", "model_vs_nu30", "model_vs_cp_RM", "nu30_vs_cp_RM", "agree_RM_model",
                      "agree_RM_nu30", "agree_RM_cp_C50", "agree_RM_cp_RM", "agree_RM_rawS"):
                worst = max(worst, abs(t[k] - ref[k]))
        print(f"CHECK {'OK' if worst <= 1e-12 else 'FAIL'} (i) {name}: other-half pairing reproduces the band shares of tableS6_lidc_extended.py "
              f"on the point and {last} draws, max |diff| {worst:.1e}")
        ok &= worst <= 1e-12
        X = _run_file(name)                           # (iii) per-half point fits
        d = 0.0
        for h in HALVES:
            c = LR.ra_curve(LR.fit({k: v[px["half"] == h] for k, v in px.items()}, "R1", 4.0))
            for i, v in zip(range(len(LR.SIZES)), LR._at(c, sup)):
                r = X["point"]["half"][h]["model_ra_at"][i]
                if (v is None) != (r is None):
                    d = 9.0
                elif v is not None:
                    d = max(d, abs(v - r))
        print(f"CHECK {'OK' if d <= 1e-9 else 'FAIL'} (iii) {name}: per-half robust curves refitted here equal the point values stored by table8_lidc.py, max |diff| {d:.1e}")
        ok &= d <= 1e-9
    px, _, _ = LR.synth(n=3600, seed=3)               # (ii) synthetic: networks differ by 0.4 mm
    px = dict(px)
    px["S"] = np.where(px["half"] == "half2", px["S"] + 0.4, px["S"])
    px = add_parts(px)
    sup = LR.support(px)
    four = px["oS"] & (px["n_ann"] == 4)
    rb = LR.band(px["RM"])
    ag = {}
    for pairing in ("fold", "cross"):
        xh, _, _ = corrected(px, sup, pairing)
        ag[pairing] = float(np.mean(LR.band(xh["model"])[four] == rb[four]))
    ag["raw"] = float(np.mean(LR.band(px["S"])[four] == rb[four]))
    synth_ok = ag["fold"] >= ag["raw"] and ag["fold"] > ag["cross"]
    print(f"CHECK {'OK' if synth_ok else 'FAIL'} (ii) synthetic, networks 0.4 mm apart, {int(four.sum())} four-reader nodules: agreement with the readers' band "
          f"fold-consistent {ag['fold']:.3f}, uncorrected {ag['raw']:.3f}, cross-network {ag['cross']:.3f}")
    ok &= synth_ok
    for h in HALVES:                                  # the parts are disjoint in patients and lie inside one half
        pa = set(px["img"][(px["half"] == h) & (px["part"] == "a")].tolist())
        pb = set(px["img"][(px["half"] == h) & (px["part"] == "b")].tolist())
        ok &= not (pa & pb)
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
    return ok


# ------------------------------------------------------------------------------------------------- summary
def _ci(v):
    v = np.array([np.nan if x is None else x for x in v], float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) >= 10 else None


def stat(pt, vals, keep):
    vals = np.array([np.nan if x is None else x for x in vals], float)
    return {"est": pt, "ci95": _ci(vals), "ci95_unflagged": _ci(vals[keep])}


def fold_difference(name):
    """Robust curve of the network that reads half 1 minus that of the network that reads half 2, reader-average scale,
    from the per-half fits stored in the draws of table8_lidc.py. It confounds network and patient half."""
    X = _run_file(name)
    out = {"sizes_mm": [LR.SIZES[i] for i in SZ_IDX], "at": [], "half1": [], "half2": []}
    for i in SZ_IDX:
        def g(d):
            return d["half"]["half1"]["model_ra_at"][i] - d["half"]["half2"]["model_ra_at"][i]
        out["at"].append({"est": g(X["point"]), "ci95": _ci([g(d) for d in X["draws"]])})
        for h in HALVES:
            out[h].append(X["point"]["half"][h]["model_ra_at"][i])
    return out


def _fmt(e, sc=100.0, nd=1):
    if e["est"] is None:
        return "n/a"
    return f"{sc * e['est']:.{nd}f}" + (f" [{sc * e['ci95'][0]:.{nd}f}, {sc * e['ci95'][1]:.{nd}f}]" if e["ci95"] else "")


def summarise(name, boot, lines, crops=CROPS):
    ckpt = _ckpt()
    files = [ckpt / name / f"draw_{b:05d}.json" for b in range(-1, boot)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        sys.exit(f"{name}: {len(missing)} draws missing in {ckpt / name}. Run first: python experiments/table9_lidc_bands.py run" + (" --quick" if QUICK[0] else ""))
    dr = [json.loads(f.read_text()) for f in files]
    if any("error" in d for d in dr):
        sys.exit(f"CHECK FAIL {name}: failed draws {[i - 1 for i, d in enumerate(dr) if 'error' in d][:10]}")
    pt, D = dr[0], dr[1:]
    px, info, sup = sample(name, crops)
    flag = np.array([d["flag"] for d in D])
    keep = ~flag

    def B(d, k):
        return d["bands"][k]

    res = {"info": info, "supported": list(sup), "boot": boot, "flagged_draws": int(flag.sum()), "point_flagged": bool(pt["flag"]),
           "cap_hits_draws": int(sum(any(i >= CAP for i in d["iters"]) for d in D)), "fits_per_draw": len(pt["iters"]),
           "part_nodules": pt["part_nodules"], "part_patients": {k: len(v) for k, v in pt["parts"].items()}, "bands": {}, "paired_points": {}, "per_network": {}}
    keys = [f"{x}_vs_{y}" for x, y in CHANGES] + [f"agree_RM_{a}" for a in ARMS + ("rawS",)]
    for k in keys:
        res["bands"][k] = stat(B(pt, k), [B(d, k) for d in D], keep)
    res["bands"]["n_four"] = pt["bands"]["n_four"]
    for nm, (a, b) in PAIRED.items():
        v = 100 * (np.array([B(d, f"agree_RM_{a}") for d in D]) - np.array([B(d, f"agree_RM_{b}") for d in D]))
        res["paired_points"][nm] = stat(100 * (B(pt, f"agree_RM_{a}") - B(pt, f"agree_RM_{b}")), v, keep)
    for h in HALVES:
        e = {"n_four": pt["bands"][h]["n_four"], "n": pt["bands"][h]["n"]}
        for k in ["model_vs_cp_C50"] + [f"agree_RM_{a}" for a in ARMS + ("rawS",)]:
            e[k] = stat(pt["bands"][h][k], [d["bands"][h][k] for d in D], keep)
        v = 100 * (np.array([d["bands"][h]["agree_RM_model"] for d in D]) - np.array([d["bands"][h]["agree_RM_rawS"] for d in D]))
        e["model_minus_rawS_points"] = stat(100 * (pt["bands"][h]["agree_RM_model"] - pt["bands"][h]["agree_RM_rawS"]), v, keep)
        res["per_network"][h] = e
    # near a threshold, from the point estimate
    P = pt["points"]
    xm, xc = np.array(P["x_model"], float), np.array(P["x_cp_C50"], float)
    ch = LR.band(xm) != LR.band(xc)
    if abs(float(ch.mean()) - B(pt, "model_vs_cp_C50")) > 1e-12:
        sys.exit("CHECK FAIL: band change recomputed from the stored corrected diameters")
    dist = np.min(np.abs(xm[:, None] - np.array(LR.BANDS)[None]), 1)
    res["near_threshold"] = {"detected": int(len(xm)), "changed": int(ch.sum()), "within_0.5": float(np.mean(dist[ch] <= 0.5)),
                             "all_detected_within_0.5": float(np.mean(dist <= 0.5)),
                             "changed_model_band_higher": int(np.sum(LR.band(xm)[ch] > LR.band(xc)[ch]))}
    res["fold_difference"] = fold_difference(name)
    b = res["bands"]
    lines += [f"{name}: {info['clusters']} nodules, {info['patients']} patients; nodules per part {res['part_nodules']}; flagged draws {res['flagged_draws']} of {boot} "
              f"(a fit at the iteration limit in {res['cap_hits_draws']})",
              "  band change (%): " + "; ".join(f"{x} vs {y} {_fmt(b[f'{x}_vs_{y}'])}" for x, y in CHANGES),
              "  agreement with the readers' band, four-reader nodules (%): " + "; ".join(f"{a} {_fmt(b['agree_RM_' + a])}" for a in ARMS + ("rawS",)),
              "  paired differences (points): " + "; ".join(f"{k} {_fmt(v, 1.0)}" for k, v in res["paired_points"].items()),
              "  per network: " + "; ".join(f"{h} model {_fmt(res['per_network'][h]['agree_RM_model'])}, uncorrected {_fmt(res['per_network'][h]['agree_RM_rawS'])}, "
                                          f"difference {_fmt(res['per_network'][h]['model_minus_rawS_points'], 1.0)}" for h in HALVES),
              f"  near a threshold: changed {res['near_threshold']['changed']} of {res['near_threshold']['detected']}, within 0.5 mm "
              f"{100 * res['near_threshold']['within_0.5']:.0f}% (all detected {100 * res['near_threshold']['all_detected_within_0.5']:.0f}%), "
              f"model band higher in {res['near_threshold']['changed_model_band_higher']}",
              "  fold difference of the robust curve (half 1 network minus half 2 network, mm): " + "; ".join(
                  f"{s:g} mm {_fmt(e, 1.0, 2)}" for s, e in zip(res["fold_difference"]["sizes_mm"], res["fold_difference"]["at"]))]
    return res, pt, D


def summary(boot, crops=CROPS):
    lines, S = [], {"samples": {}}
    full = {}
    for name in _samples():
        S["samples"][name], pt, D = summarise(name, boot, lines, crops)
        full[name] = {"point": pt, "draws": [{"bands": d["bands"], "flag": d["flag"]} for d in D]}
    d = S["samples"]["primary"]["bands"]["nu30_vs_cp_C50"]
    S["near_gaussian_band_change"] = {"share": d["est"], "ci": d["ci95"], "ge_5pct": bool(d["est"] >= 0.05),
                                      "ci_excludes_zero": bool(d["ci95"][0] > 0) if d["ci95"] else None}
    lines.append(f"Band change, near-Gaussian model against the consensus-mask curve, primary: {_fmt(d)}%; at least 5%: {S['near_gaussian_band_change']['ge_5pct']}; "
                 f"interval excludes zero: {S['near_gaussian_band_change']['ci_excludes_zero']}")
    paths.results_file(f"lidc_bands{_tag()}.json").write_text(json.dumps(S, indent=1))
    paths.results_file(f"lidc_bands_draws{_tag()}.json").write_text(json.dumps(full))
    paths.results_file(f"lidc_bands{_tag()}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "summary"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--crops", default=str(CROPS))
    ap.add_argument("--quick", action="store_true", help="primary sample only, the point estimate and 2 draws")
    a = ap.parse_args()
    if a.quick:
        QUICK[0] = True
        a.boot = 2
    require_crops(a.crops)
    if a.cmd == "check":
        sys.exit(0 if check(a.crops) else 1)
    {"run": lambda: run(a.boot, a.jobs, a.crops), "summary": lambda: summary(a.boot, a.crops)}[a.cmd]()


if __name__ == "__main__":
    main()
