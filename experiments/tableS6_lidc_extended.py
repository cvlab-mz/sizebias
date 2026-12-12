"""LIDC-IDRI patient bootstrap rerun with extended outputs.

Inputs: crops (lidc_read.load; default data/lidc/crops) and the runs of experiments/table8_lidc.py,
<results>/lidc_{primary,ge3}.json (run --sample <sample> --boot 2000 --slim).
Article numbers from this script: the median number of iterations, the condition number of the combination's
covariance, the share of resamples in which the combination gives weight to the instrumental estimator
(lambda.share_draws_zero), the RMS gap between the consensus-binned curve and the near-Gaussian model, and the one-slot
binned curve minus the instrumental estimator. The band shares computed here pair each patient half with the curves
of the other half; the band figures of the article come from experiments/table9_lidc_bands.py, which uses these draws
as a code-path check.
Samples: primary (nodules marked by two to four readers) and ge3 (three or four readers). Draws: the point estimate
(draw -1) and the same 2,000 patient resamples as table8_lidc.py (table8_lidc._resample with default_rng([SEED, b])).
Method: table8_lidc.quantities is called unchanged; table8_lidc.fit is wrapped by a recorder, so the existing quantities are
reproduced by construction and the extras reuse the recorded models (robust nu = 4 and near-Gaussian nu = 30 with slot
R1 as anchor, and the two patient-half fits). Two nu = 30 half fits are added.
Added per draw: cross-fitted nu = 30 corrections; band changes at 6 and 8 mm (nu30 vs consensus = Delta30, robust vs
nu30, nu30 vs reader mean); agreement of each arm with the readers' band and with the band of the consensus-mask
diameter on four-reader nodules; EM iterations and cap hits (300) of every fit; condition number of the combination's
Sigma (code path of table8_lidc.gs, same seed; lambda must equal the stored one); the curves consensus-binned minus nu = 30
and minus the robust model on the supported grid (RMS gap, pointwise interval); binned on slot 1 minus the instrumental
estimator (slot 1 anchor, slot 2 instrument) at 6, 8, 10, 15 mm and as an RMS over the supported widths where the
instrumental estimator is defined (model-free contrast).
Degeneracy flag: any fit at 300 iterations, or max |reader-average curve| over the supported range above 3 mm.
Intervals with all draws (primary) and without flagged draws (sensitivity).
Checks: existing scalar quantities against the table8_lidc.py files (1e-12; when floating-point summation differs, the
values at the printed precision are compared); band-change code against table8_lidc.clinical in every draw; one curve
in both arms gives zero.
  test     draws -1..3 of each sample in one process, with the comparison on them
  run      all draws (checkpoints <cache>/lidc_extended/<sample>/draw_<b>.json), then the summary
  summary  <results>/lidc_extended_{primary,ge3}.json, <results>/lidc_extended_summary.{json,txt}
Usage: python experiments/tableS6_lidc_extended.py <cmd> [--jobs 4] [--boot 2000] [--crops DIR]
  --quick: test on the primary sample with draws -1..1, against lidc_primary_quick.json (table8_lidc.py run --quick).
"""
import argparse, json, pathlib, sys, time

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table8_lidc as LR  # noqa: E402
from lidc_read import load, require_crops, GRID_MM, SLOTS, SEED, CROPS  # noqa: E402
import paths  # noqa: E402

CKPT = paths.CACHE / "lidc_extended"
OUT = paths.RESULTS
SAMPLES = {"primary": None, "ge3": (3, 4)}
ARMS = ("model", "nu30", "cp_C50", "cp_RM")
SZ = (6.0, 8.0, 10.0, 15.0)
CAP = 300
REC = []
_fit0 = LR.fit


def _rec_fit(px, anchor="R1", nu=4.0):
    m = _fit0(px, anchor, nu)
    REC.append((anchor, float(nu), len(px["S"]), m))
    return m


LR.fit = _rec_fit                                    # every fit made by table8_lidc.quantities is recorded


def sample(name, crops=CROPS):
    px, info = load(crops)
    rd = SAMPLES[name]
    if rd is not None:                               # as table8_lidc.run(readers=(3, 4))
        keep = (px["n_ann"] >= rd[0]) & (px["n_ann"] <= rd[1])
        px = {k: v[keep] for k, v in px.items()}
        info = dict(info, readers=list(rd), clusters=int(keep.sum()), patients=int(len(np.unique(px["img"]))))
    return px, info, LR.support(px)


def band_tables(px, half_curves):
    """Cross-fitted corrected readings per arm (as table8_lidc.clinical) and the band shares."""
    o = px["oS"]
    xh = {}
    for arm in half_curves["half1"]:
        v = np.full(len(o), np.nan)
        for h, other in (("half1", "half2"), ("half2", "half1")):
            sel = o & (px["half"] == h)
            v[sel] = LR.correct(px["S"][sel], half_curves[other][arm])
        xh[arm] = v
    b = {a: LR.band(xh[a][o]) for a in xh}
    out = {"model_vs_cp_C50": float(np.mean(b["model"] != b["cp_C50"])),
           "nu30_vs_cp_C50": float(np.mean(b["nu30"] != b["cp_C50"])),
           "model_vs_nu30": float(np.mean(b["model"] != b["nu30"])),
           "nu30_vs_cp_RM": float(np.mean(b["nu30"] != b["cp_RM"])),
           "model_vs_cp_RM": float(np.mean(b["model"] != b["cp_RM"])),
           "same_curve_both_arms": float(np.mean(b["model"] != LR.band(xh["model"][o])))}
    four = o & (px["n_ann"] == 4)
    out["n_four"] = int(four.sum())
    for ref in ("RM", "C50"):
        rb = LR.band(px[ref][four])
        for a in xh:
            out[f"agree_{ref}_{a}"] = float(np.mean(LR.band(xh[a][four]) == rb)) if four.any() else None
        out[f"agree_{ref}_rawS"] = float(np.mean(LR.band(px["S"][four]) == rb)) if four.any() else None
    return out


def sigma_cond(px, m30, seed):
    """Sigma of the combination by the code path of table8_lidc.gs (same seed): condition number, smallest eigenvalue, lambda."""
    xb, X, tri, k = LR.ti(px)
    d, img = (px["S"] - px["R1"])[tri], px["img"][tri].astype(int)
    rng = np.random.default_rng(seed)
    ids = np.unique(img)
    pos = np.searchsorted(ids, img)
    boots = []
    for _ in range(LR.GS_BOOT):
        w = np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))[pos].astype(float)
        n = np.bincount(k, w, LR.NB_TI)
        boots.append(np.bincount(k, w * d, LR.NB_TI) / np.maximum(n, 1e-12))
    S = np.cov(np.array(boots).T)
    r = X - np.interp(xb, m30.g, m30.a["S"])
    Q = float(r @ np.linalg.solve(S + 1e-9 * np.eye(LR.NB_TI), r))
    lam = max(0.0, 1.0 - (LR.NB_TI - 2) / Q) if Q > 0 else 0.0
    ev = np.linalg.eigvalsh(S)
    return float(ev[-1] / ev[0]) if ev[0] > 0 else float("inf"), float(ev[0]), lam


def one_draw(px0, sup, b):
    px = px0 if b < 0 else LR._resample(px0, np.random.default_rng([SEED, b]))
    REC.clear()
    t0 = time.time()
    q = LR.quantities(px, sup, True, seed=max(b, 0))
    rec = list(REC)
    sig = [(a, nu) for a, nu, _, _ in rec]
    want = [(s, 4.0) for s in SLOTS] + [("R1", 30.0), ("R2", 30.0), ("R1", 4.0), ("R1", 4.0)]
    if sig != want:
        raise RuntimeError(f"recorder: unexpected fit sequence {sig}")
    m30 = rec[4][3]
    hm4 = {"half1": rec[6][3], "half2": rec[7][3]}
    ins = LR._in(sup)
    its = [m.iters for _, _, _, m in rec]
    hc = {}
    for h in ("half1", "half2"):
        qh = {k: v[px["half"] == h] for k, v in px.items()}
        if len(qh["S"]) != (rec[6] if h == "half1" else rec[7])[2]:
            raise RuntimeError("recorder: half sizes do not match")
        m30h = _fit0(qh, "R1", 30.0)
        its.append(m30h.iters)
        cps = LR.cp_curves(qh)
        hc[h] = {"model": LR.ra_curve(hm4[h]), "nu30": LR.ra_curve(m30h), "cp_C50": cps["cp_C50"], "cp_RM": cps["cp_RM"]}
    ext = {"bands": band_tables(px, hc)}
    for k in ("model_vs_cp_C50", "model_vs_cp_RM", "agree_RM_model", "agree_RM_cp_C50", "agree_RM_cp_RM", "agree_RM_rawS"):
        if q["clinical"][k] is not None and abs(ext["bands"][k] - q["clinical"][k]) > 1e-12:   # same arms by both code paths
            raise RuntimeError(f"band code differs from table8_lidc.clinical for {k}")
    cond, emin, lam = sigma_cond(px, m30, max(b, 0))
    if abs(lam - q["gs_lambda"]) > 1e-12:
        raise RuntimeError(f"lambda by the Sigma recomputation {lam} differs from the stored {q['gs_lambda']}")
    r30 = LR.ra_curve(m30)
    d30, d4 = (q["cp_C50"] - r30)[ins], (q["cp_C50"] - q["model_ra"])[ins]
    mf = (q["cp_R1"] - q["ti_R1R2"])
    mfi = mf[ins]
    ramax = float(np.nanmax(np.abs(q["model_ra"][ins])))
    ext.update(iters=its, cap_hits=int(sum(i >= CAP for i in its)), sigma_cond=cond, sigma_min_eig=emin, lam=lam,
               cpC50_minus_nu30_grid=d30, cpC50_minus_model_grid=d4,
               rms_cpC50_minus_nu30=float(np.sqrt(np.nanmean(d30 ** 2))), rms_cpC50_minus_model=float(np.sqrt(np.nanmean(d4 ** 2))),
               cpR1_minus_ti_grid=mfi, cpR1_minus_ti_at=[float(np.interp(s, GRID_MM, mf)) if sup[0] <= s <= sup[1] else None for s in SZ],
               cpR1_minus_ti_rms=float(np.sqrt(np.nanmean(mfi ** 2))), cpR1_minus_ti_widths_defined=int(np.isfinite(mfi).sum()),
               model_ra_max_abs=ramax, flag=bool(any(i >= CAP for i in its) or ramax > 3.0), seconds_total=time.time() - t0)
    keep = {k: v for k, v in q.items() if k not in LR.GRID_KEYS}
    keep["ext"] = ext
    return LR._jsonable(keep)


_G = {}


def _init(name, crops=CROPS, ckpt=CKPT):
    px, info, sup = sample(name, crops)
    _G.update(name=name, px=px, sup=sup, ckpt=ckpt)


def _job(b):
    f = _G["ckpt"] / _G["name"] / f"draw_{b:05d}.json"
    if f.exists():
        return b, None
    try:
        r = one_draw(_G["px"], _G["sup"], b)
    except Exception as e:                           # a failed draw is recorded, not hidden
        r = {"error": repr(e)}
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(r))
    tmp.rename(f)
    return b, r.get("error")


def run(boot, jobs, crops=CROPS):
    from multiprocessing import Pool
    for name in SAMPLES:
        (CKPT / name).mkdir(parents=True, exist_ok=True)
        pending = [b for b in range(-1, boot) if not (CKPT / name / f"draw_{b:05d}.json").exists()]
        print(f"{name}: {len(pending)} draws to do", flush=True)
        t0 = time.time()
        with Pool(jobs, initializer=_init, initargs=(name, crops)) as p:
            for i, (b, err) in enumerate(p.imap_unordered(_job, pending, chunksize=1), 1):
                if err:
                    print(f"  draw {b} ERROR {err}", flush=True)
                if i % 50 == 0 or i == len(pending):
                    print(f"  {name}: {i}/{len(pending)} draws, {time.time() - t0:.0f} s", flush=True)
    summary(boot, crops)


# ------------------------------------------------------------------------------------------------- comparison
SCAL = ("slot_consistency", "estimator_agreement", "cp_minus_model", "gs_lambda", "bias_ra_at", "nu30_ra_at", "cpC50_minus_nu30_at", "cpRM_minus_nu30_at", "shared_error", "clinical")


def _flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flat(v, f"{pre}{k}.")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _flat(v, f"{pre}{i}.")
    else:
        yield pre[:-1], o


def flat(d, keys=SCAL):
    return dict(_flat({k: d[k] for k in keys if k in d}))


def compare(mine, ref, keys=SCAL):
    """Max |diff| per top-level key between two lists of draws (None must match None)."""
    out, miss = {}, 0
    for a, b in zip(mine, ref):
        fa, fb = flat(a, keys), flat(b, keys)
        for k in fb:
            if k not in fa or (fa[k] is None) != (fb[k] is None):
                miss += 1
                continue
            if fb[k] is None:
                continue
            top = k.split(".")[0]
            out[top] = max(out.get(top, 0.0), abs(float(fa[k]) - float(fb[k])))
    return out, miss


def printed(mine, ref, keys=SCAL):
    """Point value and 2.5/97.5 percentiles of every scalar at the printed precision (2 decimals; shares x100 at 1)."""
    A, B = [flat(d, keys) for d in mine], [flat(d, keys) for d in ref]
    n_cmp = n_bad = 0
    bad = []
    for k in B[0]:
        if B[0][k] is None:
            continue
        nd, sc = (1, 100.0) if k.startswith("clinical.") and "n_four" not in k else (2, 1.0)
        va = np.array([np.nan if d.get(k) is None else d[k] for d in A[1:]], float) * sc
        vb = np.array([np.nan if d.get(k) is None else d[k] for d in B[1:]], float) * sc
        pa = [A[0][k] * sc] + list(np.nanpercentile(va, [2.5, 97.5]))
        pb = [B[0][k] * sc] + list(np.nanpercentile(vb, [2.5, 97.5]))
        for x, y in zip(pa, pb):
            n_cmp += 1
            if f"{x:.{nd}f}" != f"{y:.{nd}f}":
                n_bad += 1
                bad.append(f"{k}: {x:.{nd + 2}f} vs {y:.{nd + 2}f}")
    return n_cmp, n_bad, bad[:12]


def read_draws(name, bs, ckpt=CKPT):
    return [json.loads((ckpt / name / f"draw_{b:05d}.json").read_text()) for b in bs]


def hard_stop(name, bs, lines, tag="", ckpt=CKPT):
    """bs: draw indices present (starting with -1). Returns the comparison record."""
    f = OUT / f"lidc_{name}{tag}.json"
    if not f.exists():
        sys.exit(f"{f} not found. Run first: python experiments/table8_lidc.py run --sample {name} "
                 + ("--quick" if tag else "--boot 2000 --slim"))
    X = json.loads(f.read_text())
    mine = read_draws(name, bs, ckpt)
    err = [b for b, d in zip(bs, mine) if "error" in d]
    if err:
        sys.exit(f"CHECK FAIL {name}: failed draws {err[:10]}")
    ref = [X["point"]] + [X["draws"][b] for b in bs[1:]]
    d, miss = compare(mine, ref)
    worst = max(d.values())
    rec = {"draws_compared": len(bs), "max_abs_diff_per_key": d, "missing_or_none_mismatch": miss, "equal_1e-12": bool(worst <= 1e-12 and miss == 0)}
    lines.append(f"CHECK {'OK' if rec['equal_1e-12'] else 'DIFF'} {name}: existing scalars against {f.name}, "
                 f"{len(bs)} draws incl. the point estimate, max |diff| {worst:.2e}, None mismatches {miss}")
    if not rec["equal_1e-12"]:
        n_cmp, n_bad, bad = printed(mine, ref)
        rec["printed_precision"] = {"values_compared": n_cmp, "values_different": n_bad, "examples": bad}
        lines.append(f"CHECK {'OK' if n_bad == 0 else 'FAIL'} {name}: at the printed precision {n_bad} of {n_cmp} point values and interval ends differ"
                     + (": " + "; ".join(bad) if bad else ""))
        lines.append("   max |diff| per key: " + ", ".join(f"{k} {v:.1e}" for k, v in d.items()))
    return rec


# ------------------------------------------------------------------------------------------------- summary
def _ci(v):
    v = np.array([np.nan if x is None else x for x in v], float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if len(v) >= 10 else None


def stat(pt, vals, keep):
    vals = np.array([np.nan if x is None else x for x in vals], float)
    return {"est": pt, "ci95": _ci(vals), "ci95_unflagged": _ci(vals[keep])}


def band_curve(pt, D):
    D = np.array([[np.nan if x is None else x for x in r] for r in D], float)
    pt = np.array([np.nan if x is None else x for x in pt], float)
    ok = np.isfinite(pt) & (np.isfinite(D).mean(0) > 0.5)
    lo, hi = np.nanpercentile(D, 2.5, 0), np.nanpercentile(D, 97.5, 0)
    pw = ok & ((lo > 0) | (hi < 0))
    return {"widths": int(ok.sum()), "widths_pointwise_excluding_zero": int(pw.sum())}


def summarise(name, boot, lines, crops=CROPS):
    bs = list(range(-1, boot))
    chk = hard_stop(name, bs, lines)
    dr = read_draws(name, bs)
    pt, D = dr[0], dr[1:]
    px, info, sup = sample(name, crops)
    grid = GRID_MM[LR._in(sup)]
    flag = np.array([d["ext"]["flag"] for d in D])
    keep = ~flag
    res = {"info": info, "supported": list(sup), "boot": boot, "hard_stop": chk,
           "flagged_draws": int(flag.sum()), "point_flagged": bool(pt["ext"]["flag"]),
           "cap_hits_draws": int(sum(d["ext"]["cap_hits"] > 0 for d in D)), "cap_hits_fits": int(sum(d["ext"]["cap_hits"] for d in D)),
           "cap_hits_point": int(pt["ext"]["cap_hits"]), "fits_per_draw": len(pt["ext"]["iters"]),
           "iters": {"point": pt["ext"]["iters"], "median_draws": float(np.median([d["ext"]["iters"] for d in D])),
                     "max_draws": int(np.max([d["ext"]["iters"] for d in D]))},
           "model_ra_max_abs": {"point": pt["ext"]["model_ra_max_abs"], "max_draws": float(np.max([d["ext"]["model_ra_max_abs"] for d in D]))}}
    lam = np.array([d["ext"]["lam"] for d in D])
    res["lambda"] = {"est": pt["ext"]["lam"], "share_draws_zero": float(np.mean(lam == 0)), "ci95_nonregular_at_boundary": _ci(lam),
                     "share_draws_zero_unflagged": float(np.mean(lam[keep] == 0))}
    cd = np.array([d["ext"]["sigma_cond"] for d in D])
    res["sigma_cond"] = {"point": pt["ext"]["sigma_cond"], "median_draws": float(np.median(cd)), "min_draws": float(cd.min()), "max_draws": float(cd.max())}
    res["bands"] = {k: stat(pt["ext"]["bands"][k], [d["ext"]["bands"][k] for d in D], keep) for k in pt["ext"]["bands"] if k != "n_four"}
    res["bands"]["n_four"] = pt["ext"]["bands"]["n_four"]
    pairs = {"agree_RM_nu30_minus_rawS": ("agree_RM_nu30", "agree_RM_rawS"), "agree_RM_nu30_minus_cp_C50": ("agree_RM_nu30", "agree_RM_cp_C50"),
             "agree_RM_model_minus_nu30": ("agree_RM_model", "agree_RM_nu30"), "agree_RM_model_minus_rawS": ("agree_RM_model", "agree_RM_rawS"),
             "agree_C50_cp_C50_minus_rawS": ("agree_C50_cp_C50", "agree_C50_rawS"), "agree_C50_model_minus_rawS": ("agree_C50_model", "agree_C50_rawS"),
             "agree_C50_nu30_minus_rawS": ("agree_C50_nu30", "agree_C50_rawS"), "agree_C50_cp_C50_minus_model": ("agree_C50_cp_C50", "agree_C50_model")}
    res["paired_points"] = {}
    for nm, (a, b) in pairs.items():
        v = 100 * (np.array([d["ext"]["bands"][a] for d in D]) - np.array([d["ext"]["bands"][b] for d in D]))
        res["paired_points"][nm] = stat(100 * (pt["ext"]["bands"][a] - pt["ext"]["bands"][b]), v, keep)
    for k in ("rms_cpC50_minus_nu30", "rms_cpC50_minus_model", "cpR1_minus_ti_rms"):
        res[k] = stat(pt["ext"][k], [d["ext"][k] for d in D], keep)
    res["pointwise_cpC50_minus_nu30"] = band_curve(pt["ext"]["cpC50_minus_nu30_grid"], [d["ext"]["cpC50_minus_nu30_grid"] for d in D])
    res["pointwise_cpC50_minus_model"] = band_curve(pt["ext"]["cpC50_minus_model_grid"], [d["ext"]["cpC50_minus_model_grid"] for d in D])
    res["cpR1_minus_ti"] = {"sizes_mm": list(SZ), "at": [stat(pt["ext"]["cpR1_minus_ti_at"][i], [d["ext"]["cpR1_minus_ti_at"][i] for d in D], keep) for i in range(len(SZ))],
                            "rms": res.pop("cpR1_minus_ti_rms"), "widths_defined_point": pt["ext"]["cpR1_minus_ti_widths_defined"], "supported_widths": int(len(grid)),
                            "band": band_curve(pt["ext"]["cpR1_minus_ti_grid"], [d["ext"]["cpR1_minus_ti_grid"] for d in D])}
    if abs(pt["ext"]["bands"]["same_curve_both_arms"]) > 0 or max(d["ext"]["bands"]["same_curve_both_arms"] for d in D) > 0:
        sys.exit("CHECK FAIL: one curve in both arms does not give a band change of zero")
    X = json.loads((OUT / f"lidc_{name}.json").read_text())["point"]["clinical"]
    dbp = max(abs(res["bands"][k]["est"] - X[k]) for k in ("model_vs_cp_C50", "model_vs_cp_RM", "agree_RM_model", "agree_RM_cp_C50", "agree_RM_rawS"))
    res["band_code_check"] = {"point_max_abs_diff": dbp}
    lines.append(f"CHECK {'OK' if dbp <= 1e-12 else 'FAIL'} {name}: band-change code against the point estimate of table8_lidc.py, max |diff| {dbp:.1e}; "
                 f"one curve in both arms gives 0")
    if dbp > 1e-9:
        sys.exit("CHECK FAIL: band-change code does not reproduce the point estimate of table8_lidc.py")
    paths.results_file(f"lidc_extended_{name}.json").write_text(json.dumps({"sample": name,
                                                         "info": info, "supported": list(sup), "seed": SEED, "grid_supported_mm": grid.tolist(),
                                                         "point": pt, "draws": D}))
    return res


def summary(boot, crops=CROPS):
    lines, S = [], {"samples": {}}
    for name in SAMPLES:
        S["samples"][name] = r = summarise(name, boot, lines, crops)
        f = lambda e, sc=100.0, nd=1: (f"{sc * e['est']:.{nd}f} [{sc * e['ci95'][0]:.{nd}f}, {sc * e['ci95'][1]:.{nd}f}]"
                                       f" (unflagged [{sc * e['ci95_unflagged'][0]:.{nd}f}, {sc * e['ci95_unflagged'][1]:.{nd}f}])")
        b = r["bands"]
        lines += [f"{name}: {r['info']['clusters']} nodules; flagged draws {r['flagged_draws']} of {boot}; draws with a cap hit {r['cap_hits_draws']} "
                  f"({r['cap_hits_fits']} fits); iterations median {r['iters']['median_draws']:.0f}, max {r['iters']['max_draws']}; "
                  f"lambda = 0 in {100 * r['lambda']['share_draws_zero']:.1f}% of draws (point {r['lambda']['est']:.3f}); "
                  f"Sigma condition number point {r['sigma_cond']['point']:.0f}, median {r['sigma_cond']['median_draws']:.0f}, "
                  f"range {r['sigma_cond']['min_draws']:.0f}-{r['sigma_cond']['max_draws']:.0f}",
                  f"  band change (%): robust vs consensus {f(b['model_vs_cp_C50'])}; nu30 vs consensus (Delta30) {f(b['nu30_vs_cp_C50'])}; "
                  f"robust vs nu30 {f(b['model_vs_nu30'])}; nu30 vs reader mean {f(b['nu30_vs_cp_RM'])}; robust vs reader mean {f(b['model_vs_cp_RM'])}",
                  "  agreement with the readers' band, four-reader nodules (%): " + "; ".join(f"{a} {f(b['agree_RM_' + a])}" for a in ARMS + ("rawS",)),
                  "  agreement with the consensus-mask band (%): " + "; ".join(f"{a} {f(b['agree_C50_' + a])}" for a in ARMS + ("rawS",)),
                  "  paired differences (points): " + "; ".join(f"{k} {f(v, 1.0)}" for k, v in r["paired_points"].items()),
                  f"  RMS gap consensus-binned minus nu30 {f(r['rms_cpC50_minus_nu30'], 1.0, 2)} mm, minus robust {f(r['rms_cpC50_minus_model'], 1.0, 2)} mm; "
                  f"pointwise interval excludes zero at {r['pointwise_cpC50_minus_nu30']['widths_pointwise_excluding_zero']} / "
                  f"{r['pointwise_cpC50_minus_model']['widths_pointwise_excluding_zero']} of {r['pointwise_cpC50_minus_nu30']['widths']} supported widths",
                  "  binned on slot 1 minus instrumental (mm): " + "; ".join(
                      f"{s:g} mm {f(e, 1.0, 2)}" for s, e in zip(SZ, r["cpR1_minus_ti"]["at"]) if e["est"] is not None)
                  + f"; RMS {f(r['cpR1_minus_ti']['rms'], 1.0, 2)}; defined at {r['cpR1_minus_ti']['widths_defined_point']} of "
                    f"{r['cpR1_minus_ti']['supported_widths']} supported widths; pointwise excl. zero at "
                    f"{r['cpR1_minus_ti']['band']['widths_pointwise_excluding_zero']}"]
    d = S["samples"]["primary"]["bands"]["nu30_vs_cp_C50"]
    S["near_gaussian_band_change"] = {"share": d["est"], "ci": d["ci95"], "ge_5pct": bool(d["est"] >= 0.05), "ci_excludes_zero": bool(d["ci95"][0] > 0),
                         "met": bool(d["est"] >= 0.05 and d["ci95"][0] > 0)}
    lines.append(f"RULE: Delta30 {100 * d['est']:.1f}% [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]; >= 5%: {S['near_gaussian_band_change']['ge_5pct']}; "
                 f"interval excludes zero: {S['near_gaussian_band_change']['ci_excludes_zero']}; both: {S['near_gaussian_band_change']['met']}")
    paths.results_file("lidc_extended_summary.json").write_text(json.dumps(S, indent=1))
    paths.results_file("lidc_extended_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def test(crops=CROPS, quick=False):
    lines = []
    ckpt, tag, last = (CKPT.with_name(CKPT.name + "_quick"), "_quick", 2) if quick else (CKPT, "", 4)
    for name in (("primary",) if quick else SAMPLES):
        (ckpt / name).mkdir(parents=True, exist_ok=True)
        _init(name, crops, ckpt)
        for b in range(-1, last):
            t0 = time.time()
            _, err = _job(b)
            print(f"{name} draw {b}: {time.time() - t0:.1f} s{' ERROR ' + err if err else ''}", flush=True)
        hard_stop(name, list(range(-1, last)), lines, tag, ckpt)
        d = read_draws(name, [-1], ckpt)[0]["ext"]
        lines.append(f"   {name} point: bands {d['bands']}; iters {d['iters']}; Sigma cond {d['sigma_cond']:.0f}; lambda {d['lam']:.3f}; "
                     f"cpR1 minus ti at {d['cpR1_minus_ti_at']}; rms {d['cpR1_minus_ti_rms']:.3f}; flag {d['flag']}")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="test", choices=["test", "run", "summary"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--crops", default=str(CROPS))
    ap.add_argument("--quick", action="store_true", help="test on the primary sample, draws -1..1")
    a = ap.parse_args()
    require_crops(a.crops)
    if a.quick:
        test(a.crops, quick=True)
        return
    {"test": lambda: test(a.crops), "run": lambda: run(a.boot, a.jobs, a.crops), "summary": lambda: summary(a.boot, a.crops)}[a.cmd]()


if __name__ == "__main__":
    main()
