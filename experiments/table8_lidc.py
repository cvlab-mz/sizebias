"""LIDC-IDRI analysis: bias curves of the segmenter from four exchangeable readers, with a patient bootstrap.
Readings from lidc_read.load (one row per nodule cluster: slots R1..R4, segmenter S, C50, RM).

Subcommands:
  check                synthetic nodules with known curves: estimators, scales, clinical step, bootstrap plumbing
  receipt [--crops DIR]
                       truncated and shared counts, RM median and 99th percentile, one fit time; applies the stop
                       rules (RM p99 > 43 mm, fit > 600 s)
  run [--sample primary|sens|ge3|eq3|eq4] [--boot 200] [--jobs 2] [--slim] [--quick]
                       point estimates and the patient bootstrap. Samples: primary (2-4 readers, truncated and shared
                       readings missing), sens (>= 1 reader, truncated and shared readings kept), ge3 / eq3 / eq4
                       (primary nodules marked by 3-4, 3, 4 readers). The downstream scripts read the runs with
                       --boot 2000 --slim. --quick: point estimate and 2 draws (file lidc_<sample>_quick).
Outputs: <results>/lidc_<sample>.json and .txt; lidc_receipt.json.

Scales. Anchor-scale curve: a_S(W) on the anchor slot's scale (x = W). Reader-average scale: m(W) = mean of the four
slots' bias curves, b_S(x) = a_S(W) - m(W) at x = W + m(W). The supported range is the 5th-95th percentile of RM over
primary clusters with S detected, fixed from the full sample.
Checks reported per draw: slot_consistency (largest pairwise mean |diff| of the four slots' reader-average curves),
estimator_agreement (RMSE of the instrumental estimator against MEM2 nu = 30 on the anchor's scale), cp_minus_model
(common practice minus the model).
Usage: python experiments/table8_lidc.py <cmd> [...]
"""
import argparse, json, pathlib, sys, time

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from lidc_read import load, GRID_MM, SLOTS, SEED  # noqa: E402
from lidc_read import CROPS  # noqa: E402
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

OUT = paths.RESULTS
SIZES = (4.0, 6.0, 8.0, 10.0, 15.0, 20.0)
NB_TI, NB_CP, GS_BOOT = 15, 12, 300
INST = SLOTS + ("S",)
BANDS = (6.0, 8.0)
PAIRS = [(a, b) for i, a in enumerate(SLOTS) for b in SLOTS[i + 1:]]


# ------------------------------------------------------------------------------------------------- estimators
def _on(x, y):
    """Curve on GRID_MM from points (x, y); nan outside the points' range."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    o = np.argsort(x)
    return np.interp(GRID_MM, x[o], y[o], left=np.nan, right=np.nan)


def fit(px, anchor="R1", nu=4.0):
    Y = {k: np.where(px["o" + k], px[k], np.nan) for k in INST}
    O = {k: px["o" + k].astype(bool) for k in INST}
    return MEM2(nu=nu, grid=GRID_MM.copy()).fit(Y, O, anchor)


def mshift(m):
    return np.mean([m.a[s] for s in SLOTS], 0)


def ra_curve(m):
    mg = mshift(m)
    return _on(m.g + mg, m.a["S"] - mg)


def anchor_curve(m):
    return _on(m.g, m.a["S"])


def ti(px, A="R1", B="R2"):
    tri = px["o" + A] & px["o" + B] & px["oS"]
    z = px[B][tri]
    q = np.quantile(z, np.linspace(0, 1, NB_TI + 1))
    k = np.clip(np.searchsorted(q, z, side="right") - 1, 0, NB_TI - 1)
    n = np.bincount(k, None, NB_TI)
    xb = np.bincount(k, px[A][tri], NB_TI) / n
    yb = np.bincount(k, (px["S"] - px[A])[tri], NB_TI) / n
    return xb, yb, tri, k


def gs(px, m30, A="R1", B="R2", seed=0):
    """Green and Strawderman combination of ti (X, unbiased) and the nu=30 model on A's scale (Y), as estimators._gs."""
    xb, X, tri, k = ti(px, A, B)
    d, img = (px["S"] - px[A])[tri], px["img"][tri].astype(int)
    rng = np.random.default_rng(seed)
    ids = np.unique(img)
    pos = np.searchsorted(ids, img)
    boots = []
    for _ in range(GS_BOOT):
        w = np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))[pos].astype(float)
        n = np.bincount(k, w, NB_TI)
        boots.append(np.bincount(k, w * d, NB_TI) / np.maximum(n, 1e-12))
    S = np.cov(np.array(boots).T)
    Y = np.interp(xb, m30.g, m30.a["S"])
    r = X - Y
    Q = float(r @ np.linalg.solve(S + 1e-9 * np.eye(NB_TI), r))
    lam = max(0.0, 1.0 - (NB_TI - 2) / Q) if Q > 0 else 0.0
    return _on(xb, Y + lam * r), lam


def cp(d, x):
    ok = np.isfinite(d) & np.isfinite(x)
    d, x = d[ok], x[ok]
    q = np.quantile(x, np.linspace(0, 1, NB_CP + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, NB_CP - 1)
    n = np.bincount(k, None, NB_CP)
    return _on(np.bincount(k, x, NB_CP) / n, np.bincount(k, d, NB_CP) / n)


def cp_curves(px):
    o = px["oS"]
    r1 = o & px["oR1"]
    return {"cp_R1": cp((px["S"] - px["R1"])[r1], px["R1"][r1]),
            "cp_C50": cp((px["S"] - px["C50"])[o], px["C50"][o]),
            "cp_RM": cp((px["S"] - px["RM"])[o], px["RM"][o])}


# ------------------------------------------------------------------------------------------------- quantities
def _in(sup):
    return (GRID_MM >= sup[0]) & (GRID_MM <= sup[1])


def _at(curve, sup):
    return [float(np.interp(s, GRID_MM, curve)) if sup[0] <= s <= sup[1] else None for s in SIZES]


def reader_pair_absdiff(px):
    v = [np.abs(px[a] - px[b])[px["o" + a] & px["o" + b]] for a, b in PAIRS]
    return float(np.mean(np.concatenate(v)))


def shared_error(px, m):
    """Shared-error diagnostic on clusters marked by all four slots with S detected: c = mean reader-reader minus mean
    reader-segmenter residual correlation, each W-hat from two readers (fitted nu=4 curves and noise, no detection)."""
    sel = px["oS"] & np.all([px["o" + s] for s in SLOTS], 0)
    if sel.sum() < 30:
        return {"n": int(sel.sum()), "c": None, "r": None}
    g, lf = m.g, np.log(m.f + 1e-300)

    def what(use):
        L = lf[None] + sum(m._logpdf(px[k][sel][:, None], (g + m.a[k])[None], m.s[k][None]) for k in use)
        P = np.exp(L - L.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        return P @ g

    def res(k, W):
        return px[k][sel] - (W + np.interp(W, g, m.a[k]))

    rr = []
    for a, b in PAIRS:
        W = what([s for s in SLOTS if s not in (a, b)])
        rr.append(np.corrcoef(res(a, W), res(b, W))[0, 1])
    rs = []
    for a in SLOTS:
        oth = [s for s in SLOTS if s != a]
        for i in range(3):
            W = what([s for j, s in enumerate(oth) if j != i])
            rs.append(np.corrcoef(res(a, W), res("S", W))[0, 1])
    c = float(np.mean(rr) - np.mean(rs))
    return {"n": int(sel.sum()), "rr": float(np.mean(rr)), "rs": float(np.mean(rs)), "c": c,
            "r": float(np.sqrt(c / (1 - c))) if c > 0 else 0.0}


def correct(S, curve):
    """x-hat solving x + b(x) = S, b made monotone-safe by the cumulative maximum, clamped to the grid; b is held
    flat outside its estimated range."""
    ok = np.isfinite(curve)
    b = np.interp(GRID_MM, GRID_MM[ok], curve[ok])
    y = np.maximum.accumulate(GRID_MM + b)
    return np.interp(S, y, GRID_MM)


def band(x):
    return np.digitize(x, BANDS)


def clinical(px, half_curves):
    """Cross-fitted: each cluster corrected with the curves fitted on the other half."""
    o = px["oS"]
    xh = {}
    for arm in ("model", "cp_C50", "cp_RM", "cp_R1"):
        v = np.full(len(o), np.nan)
        for h, other in (("half1", "half2"), ("half2", "half1")):
            sel = o & (px["half"] == h)
            v[sel] = correct(px["S"][sel], half_curves[other][arm])
        xh[arm] = v
    bm = band(xh["model"][o])
    out = {f"model_vs_{a}": float(np.mean(bm != band(xh[a][o]))) for a in ("cp_C50", "cp_RM", "cp_R1")}
    out["rawS_vs_RM"] = float(np.mean(band(px["S"][o]) != band(px["RM"][o])))
    four = o & (px["n_ann"] == 4)
    out["n_four"] = int(four.sum())
    for a in ("model", "cp_C50", "cp_RM", "cp_R1"):
        out[f"agree_RM_{a}"] = float(np.mean(band(xh[a][four]) == band(px["RM"][four]))) if four.any() else None
    out["agree_RM_rawS"] = float(np.mean(band(px["S"][four]) == band(px["RM"][four]))) if four.any() else None
    return out


def half_fit(px, h):
    q = {k: v[px["half"] == h] for k, v in px.items()}
    m4 = fit(q, "R1", 4.0)
    xb, yb, _, _ = ti(q)
    return q, {"model": ra_curve(m4), "model_R1": anchor_curve(m4), "ti": _on(xb, yb), **cp_curves(q)}


def quantities(px, sup, per_half=True, seed=0):
    t0 = time.time()
    m4 = {a: fit(px, a, 4.0) for a in SLOTS}
    m30 = {a: fit(px, a, 30.0) for a in ("R1", "R2")}
    ra = {a: ra_curve(m4[a]) for a in SLOTS}
    cps = cp_curves(px)
    ins = _in(sup)
    out = {"model_ra": ra["R1"], "model_R1": anchor_curve(m4["R1"]), **cps}
    # slot self-consistency
    l1 = max(float(np.nanmean(np.abs(ra[a] - ra[b])[ins])) for a, b in PAIRS)
    rp = reader_pair_absdiff(px)
    mg = mshift(m4["R1"])
    xs = m4["R1"].g + mg
    sdin = (xs >= sup[0]) & (xs <= sup[1])
    noise = float(np.mean([m4["R1"].s[s][sdin].mean() for s in SLOTS]))
    out["slot_consistency"] = {"value": l1, "reader_pair_absdiff": rp, "ratio": l1 / rp}
    # estimator agreement: ti vs MEM2 nu30 on the anchor's scale, (A, B) = (R1, R2) and (R2, R1)
    l2 = {}
    for A, B in (("R1", "R2"), ("R2", "R1")):
        xb, yb, _, _ = ti(px, A, B)
        c_ti, c_m = _on(xb, yb), anchor_curve(m30[A])
        w = ins & np.isfinite(c_ti) & np.isfinite(c_m)
        l2[f"{A}{B}"] = float(np.sqrt(np.mean((c_ti - c_m)[w] ** 2)))
        out[f"ti_{A}{B}"] = c_ti
    out["estimator_agreement"] = {**l2, "noise_sd": noise, "ratio_R1R2": l2["R1R2"] / noise, "ratio_R2R1": l2["R2R1"] / noise}
    # common practice against the model
    l3 = {}
    for arm, ref in (("cp_R1", out["model_R1"]), ("cp_C50", ra["R1"]), ("cp_RM", ra["R1"])):
        dlt = cps[arm] - ref
        l3[arm] = {"max_abs": float(np.nanmax(np.abs(dlt[ins]))), "at_sizes": _at(dlt, sup)}
    out["cp_minus_model"] = l3
    # reported
    gsc, lam = gs(px, m30["R1"], seed=seed)
    out["gs_mem2_30"], out["gs_lambda"] = gsc, lam
    out["bias_ra_at"] = _at(ra["R1"], sup)
    r30 = ra_curve(m30["R1"])                                  # near-Gaussian contrasts, in every draw
    out["nu30_ra_at"] = _at(r30, sup)
    out["cpC50_minus_nu30_at"] = _at(cps["cp_C50"] - r30, sup)
    out["cpRM_minus_nu30_at"] = _at(cps["cp_RM"] - r30, sup)
    out["bias_R1_at"] = {k: _at(out[k], sup) for k in ("model_R1", "ti_R1R2", "gs_mem2_30")}
    out["detection_at"] = {k: [float(np.interp(s, m4["R1"].g, m4["R1"].pi[k])) for s in SIZES] for k in INST}
    out["noise_at"] = {k: [float(np.interp(s, m4["R1"].g, m4["R1"].s[k])) for s in SIZES] for k in INST}
    out["shared_error"] = shared_error(px, m4["R1"])
    if per_half:
        hc, hq = {}, {}
        for h in ("half1", "half2"):
            hq[h], hc[h] = half_fit(px, h)
        out["clinical"] = clinical(px, hc)
        out["half"] = {h: {"model_ra_at": _at(hc[h]["model"], sup), "ti_at": _at(hc[h]["ti"], sup),
                           "cp_C50_at": _at(hc[h]["cp_C50"], sup),
                           "cp_C50_minus_model_max_abs": float(np.nanmax(np.abs((hc[h]["cp_C50"] - hc[h]["model"])[ins])))}
                       for h in hc}
    out["seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------- bootstrap
_G = {}


def _init(px, sup, per_half):
    _G.update(px=px, sup=sup, per_half=per_half)


def _resample(px, rng):
    pats = np.unique(px["img"])
    rows_of = {p: np.flatnonzero(px["img"] == p) for p in pats}
    pick = rng.choice(pats, len(pats))
    idx = np.concatenate([rows_of[p] for p in pick])
    new = np.concatenate([np.full(len(rows_of[p]), i) for i, p in enumerate(pick)])
    q = {k: v[idx] for k, v in px.items()}
    q["img"] = new
    return q


def _draw(b):
    px, sup = _G["px"], _G["sup"]
    if b >= 0:
        px = _resample(px, np.random.default_rng([SEED, b]))
    try:
        return b, quantities(px, sup, _G["per_half"], seed=max(b, 0))
    except Exception as e:                                    # a failed draw is recorded, not hidden
        return b, {"error": repr(e)}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [None if not np.isfinite(v) else float(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def support(px):
    rm = px["RM"][px["oS"]]
    return (float(np.percentile(rm, 5)), float(np.percentile(rm, 95)))


SAMPLES = {"primary": (False, None), "sens": (True, None), "ge3": (False, "3,4"), "eq3": (False, "3,3"),
           "eq4": (False, "4,4")}
GRID_KEYS = ("model_ra", "model_R1", "cp_R1", "cp_C50", "cp_RM", "ti_R1R2", "ti_R2R1", "gs_mem2_30")


def run(crops, boot, jobs, sens, per_half=True, out_name=None, readers=None, slim=False):
    """readers=(lo, hi): keep clusters marked by lo..hi readers. slim: drop the
    full-grid curves from the bootstrap draws (point estimate keeps them)."""
    from multiprocessing import Pool
    kw = dict(min_readers=1, truncated="keep", shared="keep") if sens else {}
    px, info = load(crops, **kw)
    if readers is not None:
        keep = (px["n_ann"] >= readers[0]) & (px["n_ann"] <= readers[1])
        px = {k: v[keep] for k, v in px.items()}
        info = dict(info, readers=list(readers), clusters=int(keep.sum()), patients=int(len(np.unique(px["img"]))))
    sup = support(px)
    print(f"{info}; supported range {sup[0]:.2f}-{sup[1]:.2f} mm; boot {boot}", flush=True)
    res = {}
    with Pool(jobs, initializer=_init, initargs=(px, sup, per_half)) as p:
        for b, q in p.imap_unordered(_draw, range(-1, boot)):
            if slim and b >= 0:
                q = {k: v for k, v in q.items() if k not in GRID_KEYS}
            res[b] = q
            if b < 0 or (b + 1) % 10 == 0:
                print(f"draw {b} done ({q.get('seconds', 0):.0f} s){' ERROR ' + q['error'] if 'error' in q else ''}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = out_name or ("lidc_sens" if sens else "lidc_primary")
    payload = {"info": info, "supported": sup,
               "sizes": SIZES, "grid": GRID_MM, "seed": SEED, "boot": boot, "point": res.pop(-1),
               "draws": [res[b] for b in sorted(res)]}
    (OUT / f"{name}.json").write_text(json.dumps(_jsonable(payload)))
    txt = summary(payload)
    (OUT / f"{name}.txt").write_text(txt)
    print(txt)


# ------------------------------------------------------------------------------------------------- summary
def _ci(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)) if len(v) >= 10 else (None, None, len(v))


def _get(d, path):
    for p in path:
        if d is None:
            return None
        d = d[p] if isinstance(d, dict) else (d[p] if isinstance(d, list) and p < len(d) else None)
    return d


def summary(P):
    pt, dr = P["point"], [d for d in P["draws"] if "error" not in d]
    nerr = len(P["draws"]) - len(dr)
    L = [f"LIDC-IDRI: {P['info']}", f"supported range (RM 5-95%): {P['supported'][0]:.2f}-{P['supported'][1]:.2f} mm; "
         f"bootstrap draws {len(dr)} ok, {nerr} failed"]

    def line(name, path, fmt="{:.3f}"):
        v = _get(pt, path)
        lo, hi, n = _ci([_get(d, path) for d in dr])
        s = "n/a" if v is None else fmt.format(v)
        ci = f" (95% CI {fmt.format(lo)} to {fmt.format(hi)})" if lo is not None else ""
        L.append(f"  {name}: {s}{ci}")

    L.append("Slot self-consistency (largest pairwise mean |diff| of reader-average-scale curves, mm)")
    line("slot consistency", ["slot_consistency", "value"]); line("mean reader-pair |difference|", ["slot_consistency", "reader_pair_absdiff"])
    line("ratio", ["slot_consistency", "ratio"])
    L.append("Estimator agreement (RMSE ti vs MEM2 nu30, anchor scale, mm)")
    line("(R1, R2)", ["estimator_agreement", "R1R2"]); line("(R2, R1)", ["estimator_agreement", "R2R1"])
    line("reader noise SD", ["estimator_agreement", "noise_sd"])
    line("ratio (R1, R2)", ["estimator_agreement", "ratio_R1R2"]); line("ratio (R2, R1)", ["estimator_agreement", "ratio_R2R1"])
    L.append("Common practice minus model (mm): largest |difference|, and per size with interval disjointness")
    sizes = P["sizes"]
    for arm in ("cp_R1", "cp_C50", "cp_RM"):
        line(f"{arm} max |cp - model|", ["cp_minus_model", arm, "max_abs"])
        for i, s in enumerate(sizes):
            v = _get(pt, ["cp_minus_model", arm, "at_sizes", i])
            if v is None:
                continue
            lo, hi, _ = _ci([_get(d, ["cp_minus_model", arm, "at_sizes", i]) for d in dr])
            dis = "" if lo is None else (" DISJOINT" if lo > 0 or hi < 0 else "")
            L.append(f"    {arm} at {s:g} mm: {v:+.3f}" + (f" ({lo:+.3f} to {hi:+.3f}){dis}" if lo is not None else ""))
    L.append("Segmenter bias, reader-average scale (mm), model nu4 anchor R1")
    for i, s in enumerate(sizes):
        if _get(pt, ["bias_ra_at", i]) is not None:
            line(f"at {s:g} mm", ["bias_ra_at", i], "{:+.3f}")
    L.append("On R1's scale (mm): model nu4, ti (R1, R2), gs_mem2_30")
    for k in ("model_R1", "ti_R1R2", "gs_mem2_30"):
        for i, s in enumerate(sizes):
            if _get(pt, ["bias_R1_at", k, i]) is not None:
                line(f"{k} at {s:g} mm", ["bias_R1_at", k, i], "{:+.3f}")
    line("gs lambda", ["gs_lambda"])
    L.append("Shared reader error")
    line("c", ["shared_error", "c"]); line("r", ["shared_error", "r"])
    if "clinical" in pt:
        L.append("Clinical bands (< 6, 6 to < 8, >= 8 mm), cross-fitted")
        for k in pt["clinical"]:
            if k != "n_four":
                line(k, ["clinical", k])
        L.append(f"  clusters marked by all four: {pt['clinical']['n_four']}")
        L.append("Per half (fit on that half): reader-average-scale bias at sizes, model / ti (R1 scale) / cp_C50")
        for h in ("half1", "half2"):
            L.append(f"  {h}: model {pt['half'][h]['model_ra_at']}  cp_C50 {pt['half'][h]['cp_C50_at']}  "
                     f"cp_C50 minus model max {pt['half'][h]['cp_C50_minus_model_max_abs']:.3f}")
    L.append(f"point fit time {pt.get('seconds', 0):.0f} s")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------- receipt
def receipt(crops):
    px, info = load(crops)
    _, info_k = load(crops, truncated="keep", shared="keep")
    trunc = int(np.sum(px["trunc"]))
    shared = int(np.sum(px["shared"]))
    rm = px["RM"]
    t0 = time.time()
    fit(px, "R1", 4.0)
    sec = time.time() - t0
    s = {"info": info, "primary_clusters": int(len(rm)), "S_detected_primary": int(px["oS"].sum()),
         "truncated": trunc, "shared": shared, "truncated_and_shared": int(np.sum(px["trunc"] & px["shared"])),
         "RM_median": float(np.median(rm)), "RM_p99": float(np.percentile(rm, 99)), "fit_seconds": sec,
         "supported": support(px)}
    s["stop"] = [m for m, bad in ((f"RM p99 {s['RM_p99']:.1f} > 43 mm", s["RM_p99"] > 43),
                                  (f"fit {sec:.0f} s > 600 s", sec > 600)) if bad]
    paths.results_file("lidc_receipt.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    print("RECEIPT: " + ("PASSED" if not s["stop"] else "STOP: " + "; ".join(s["stop"])))
    return not s["stop"]


# ------------------------------------------------------------------------------------------------- synthetic check
def synth(n=1800, seed=1):
    rng = np.random.default_rng(seed)
    W = np.exp(rng.normal(np.log(8), 0.45, n)).clip(3, 35)
    a = {"R1": 0 * W, "R2": 0.3 + 0 * W, "R3": -0.4 + 0 * W, "R4": 0.2 + 0.02 * (W - 8)}
    aS = -0.5 + 0.06 * (W - 8)
    sd = 0.4 + 0.04 * W
    px = {}
    for k in SLOTS:
        y = W + a[k] + rng.normal(0, 1, n) * sd
        o = rng.random(n) < 1 / (1 + np.exp(-(1.5 + 0.8 * np.log(W / 5))))
        px[k], px["o" + k] = np.where(o, y, np.nan), o
    yS = W + aS + rng.normal(0, 1, n) * (0.3 + 0.03 * W)
    oS = rng.random(n) < 1 / (1 + np.exp(-(1.0 + 1.0 * np.log(W / 5))))
    px["S"], px["oS"] = np.where(oS, yS, np.nan), oS
    nn = np.sum([px["o" + k] for k in SLOTS], 0)
    keep = nn >= 2
    px = {k: v[keep] for k, v in px.items()}
    W = W[keep]
    px["RM"] = np.nanmean([px[k] for k in SLOTS], 0)
    px["C50"] = px["RM"] - 0.3 + rng.normal(0, 0.2, keep.sum())
    px["n_ann"] = np.sum([px["o" + k] for k in SLOTS], 0)
    px["img"] = np.arange(keep.sum()) // 2
    px["half"] = np.where(px["img"] % 2 == 0, "half1", "half2")
    px["trunc"] = np.zeros(keep.sum(), bool)
    px["shared"] = np.zeros(keep.sum(), bool)
    # truth on the reader-average scale: m(W) = mean slot bias (anchor R1 = 0 already); b(x) at x = W + m(W)
    g = GRID_MM
    mg = (0 + 0.3 - 0.4 + (0.2 + 0.02 * (g - 8))) / 4
    true_ra = _on(g + mg, (-0.5 + 0.06 * (g - 8)) - mg)
    true_r1 = -0.5 + 0.06 * (g - 8)
    return px, true_ra, true_r1


def check():
    ok = True
    px, true_ra, true_r1 = synth()
    sup = support(px)
    ins = _in(sup)
    t0 = time.time()
    q = quantities(px, sup, per_half=True)
    print(f"synthetic: {len(px['RM'])} clusters, supported {sup[0]:.1f}-{sup[1]:.1f} mm, quantities in {time.time() - t0:.0f} s")
    e_ra = float(np.sqrt(np.nanmean((q["model_ra"] - true_ra)[ins] ** 2)))
    e_r1 = float(np.sqrt(np.nanmean((q["model_R1"] - true_r1)[ins] ** 2)))
    c_ti = q["ti_R1R2"]
    w = ins & np.isfinite(c_ti)
    e_ti = float(np.sqrt(np.mean((c_ti - true_r1)[w] ** 2)))
    e_gs = float(np.sqrt(np.nanmean((q["gs_mem2_30"] - true_r1)[w] ** 2)))
    e_rm = float(np.sqrt(np.nanmean((q["cp_RM"] - true_ra)[ins] ** 2)))
    e_c1 = float(np.sqrt(np.nanmean((q["cp_R1"] - true_r1)[ins] ** 2)))
    print(f"1. model, reader-average scale: RMSE {e_ra:.3f} mm (<= 0.15)"); ok &= e_ra <= 0.15
    print(f"2. model, R1 scale: RMSE {e_r1:.3f} mm (<= 0.15)"); ok &= e_r1 <= 0.15
    print(f"3. ti (R1, R2): RMSE {e_ti:.3f} mm (<= 0.30); gs RMSE {e_gs:.3f} (<= 0.30)"); ok &= e_ti <= 0.3 and e_gs <= 0.3
    print(f"4. cp_R1 (binned on one noisy reader) is further from the truth than the model on R1's scale: "
          f"{e_c1:.3f} > {e_r1:.3f}; cp_RM (mean of up to 4 readers, reported only) {e_rm:.3f}")
    ok &= e_c1 > e_r1
    print(f"5. slot consistency {q['slot_consistency']['value']:.3f} mm (slots consistent: < 0.15); estimator agreement "
          f"{q['estimator_agreement']['R1R2']:.3f}/{q['estimator_agreement']['R2R1']:.3f} mm")
    ok &= q["slot_consistency"]["value"] < 0.15
    x = np.array([5.0, 7.0, 9.0])
    bias0 = np.zeros_like(GRID_MM)
    bias1 = np.full_like(GRID_MM, 1.0)
    c1 = np.allclose(correct(x, bias0), x) and np.allclose(correct(x, bias1), x - 1.0)
    print("6. correction: zero bias leaves readings, +1 mm bias subtracts 1 mm:", c1); ok &= c1
    c2 = list(band(np.array([5.9, 6.0, 7.99, 8.0]))) == [0, 1, 1, 2]
    print("7. bands < 6, 6 to < 8, >= 8:", c2); ok &= c2
    cl = q["clinical"]
    print(f"8. clinical (cross-fitted): model vs cp_C50 {cl['model_vs_cp_C50']:.3f}, raw S vs RM {cl['rawS_vs_RM']:.3f}; "
          f"agreement with RM on 4-reader clusters: model {cl['agree_RM_model']:.3f}, raw S {cl['agree_RM_rawS']:.3f}")
    ok &= cl["agree_RM_model"] >= cl["agree_RM_rawS"] - 0.02
    se = q["shared_error"]
    print(f"9. shared-error diagnostic with independent errors: c {se['c']:+.3f} (|c| < 0.1), r {se['r']:.2f}")
    ok &= abs(se["c"]) < 0.1
    r1 = _resample(px, np.random.default_rng([SEED, 0]))
    c3 = len(np.unique(r1["img"])) == len(np.unique(px["img"])) and r1["img"].max() == len(np.unique(px["img"])) - 1
    print("10. patient resample keeps the patient count and relabels duplicates:", c3); ok &= c3
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s0 = sub.add_parser("receipt")
    s0.add_argument("--crops", default=str(CROPS))
    r = sub.add_parser("run")
    r.add_argument("--crops", default=str(CROPS))
    r.add_argument("--boot", type=int, default=200)
    r.add_argument("--jobs", type=int, default=2)
    r.add_argument("--sens", action="store_true")
    r.add_argument("--no-half", action="store_true")
    r.add_argument("--name", default=None)
    r.add_argument("--readers", default=None, help="lo,hi number of marking readers, e.g. 3,4")
    r.add_argument("--slim", action="store_true", help="drop full-grid curves from the draws")
    r.add_argument("--sample", default=None, choices=list(SAMPLES), help="named sample (sets --sens / --readers / --name)")
    r.add_argument("--quick", action="store_true", help="point estimate and 2 draws")
    a = ap.parse_args()
    if a.cmd == "run":
        if a.sample:
            sens, rd_ = SAMPLES[a.sample]
            a.sens = a.sens or sens
            a.readers = a.readers or rd_
            a.name = a.name or f"lidc_{a.sample}"
        if a.quick:
            a.boot = 2
            a.name = (a.name or ("lidc_sens" if a.sens else "lidc_primary")) + "_quick"
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "receipt":
        sys.exit(0 if receipt(a.crops) else 1)
    rd = tuple(int(x) for x in a.readers.split(",")) if a.readers else None
    run(a.crops, a.boot, a.jobs, a.sens, not a.no_half, a.name, rd, a.slim)


if __name__ == "__main__":
    main()
