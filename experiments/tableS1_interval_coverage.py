"""Coverage of the image-bootstrap percentile intervals in the phantom.

  model    80 cells: regime 1.05/0.50 with the first 20 images of each block (arm 0) and regime 0.93/0.66 with all 24
           images (arm 1), seeds 2000, blocks 0-19, curvatures -1.0 and +1.5. Per cell, the cell itself (row 0) and
           200 image resamples, resample b seeded by default_rng([20261207, arm, curvature index, block, b]); per row
           the instrumental estimator, binning on A and on the two-reader mean, and MEM2 nu = 4 and nu = 30 with
           anchor A (A's scale and reader-average scale) -> <cache>/coverage/model/arm<a>_c<ci>_b<k>.npz. Resumable.
  binning  binning-only curves on all 480 realistic cells, 1,000 resamples, resample b seeded by
           default_rng([20261208, regime index, curvature index, block, b]) -> <cache>/coverage/t2_<stem>.npz
  summary  results/coverage.{json,txt} from the model draw files and the binning files present
Inputs: the paper-experiment cells (sizebias/phantom/cells.py) and the truth files of experiments/table2_robust_truth.py truths.
Targets (population, pooled over the other blocks of the regime and curvature): mean truth for nu = 30 and the
instrumental estimator; t-location truth for nu = 4; the instrumental estimator's own mean curve over the other
blocks; the pooled binned curves for binning; for a difference, the pooled binned curve minus the model's truth.
Scores: pointwise coverage of the 95% percentile interval averaged over the supported grid widths of the cell (and by
width tercile), per block the mean over the curvatures, mean over blocks with a block-bootstrap interval (10,000
draws, seed 0).
Check of the coverage code: simulated means of 20 normal clusters (expected about 0.93).
--quick: regime 1.05/0.50, curvature -1.0, blocks 0-1 (the cells of experiments/table2_model_fits.py --quick); model: arm 0,
5 resamples; binning: 50 resamples; files in <cache>/coverage_quick/. Resample seeds are those of the full run.
Usage: python experiments/tableS1_interval_coverage.py model|binning|summary [--jobs N] [--quick]
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import truth as NT  # noqa: E402
from truth import GRID  # noqa: E402
import table2_robust_truth as RT  # noqa: E402
import paths  # noqa: E402
from table2_robust_truth import cf, ci, REAL4, NBOOT, FITS, CACHE  # noqa: E402
from table2_model_fits import REGIMES, CURVS, NBLK  # noqa: E402
from mem_model import MEM2  # noqa: E402

OUT = CACHE / "coverage"
MODEL = OUT / "model"
ARMS = (("1.05/0.50", 20), ("0.93/0.66", 24))
C2, B = ("-1.0", "+1.5"), 200
NT2 = 1000                                  # resamples of the binning-only tier
SEED_MODEL, SEED_BIN = 20261207, 20261208
FULL_REGIMES, FULL_CURVS = list(REGIMES), CURVS     # seed indices always refer to the full design
QUICK = [False]
CUR = ("ti", "cp_A", "cp_mean", "nu4_A", "nu4_avg", "nu30_A", "nu30_avg")
DIFF = {"cpA_minus_nu4": ("cp_A", "nu4_A"), "cpmean_minus_nu4": ("cp_mean", "nu4_avg"), "cpA_minus_nu30": ("cp_A", "nu30_A"),
        "cpmean_minus_nu30": ("cp_mean", "nu30_avg"), "cpA_minus_ti": ("cp_A", "ti")}


def nan_curve(x, y):
    o = np.argsort(x)
    return np.interp(GRID, x[o], y[o], left=np.nan, right=np.nan)


def binned(d, v, x, nb):
    k = NT.qbins(v, nb)
    n = np.bincount(k, None, nb)
    return nan_curve(np.bincount(k, x, nb) / n, np.bincount(k, d, nb) / n)


def bin_curves(px):
    okA, tri = px["oA"] & px["oS"], px["oA"] & px["oB"] & px["oS"]
    mean = 0.5 * (px["A"] + px["B"])
    return {"ti": binned((px["S"] - px["A"])[tri], px["B"][tri], px["A"][tri], 15),
            "cp_A": binned((px["S"] - px["A"])[okA], px["A"][okA], px["A"][okA], 12),
            "cp_mean": binned((px["S"] - mean)[tri], mean[tri], mean[tri], 12)}


def model_curves(px, cls):
    Y = {k: px[k] for k in "ABS"}
    O = {k: px["o" + k] for k in "ABS"}
    out = {}
    for nu in (4, 30):
        m = cls(nu=float(nu)).fit(Y, O, "A")
        out[f"nu{nu}_A"] = NT.on_grid(m.g, m.a["S"])
        out[f"nu{nu}_avg"] = NT.avg_curve(m.g, m.a["S"], m.a["B"])
        out[f"it{nu}"] = m.iters
    return out


def subset(px, kimg):
    m = px["img"] < kimg
    return {k: v[m] for k, v in px.items()}


def resample(px, seed):
    if seed is None:
        return px
    imgs = np.unique(px["img"])
    pick = np.random.default_rng(seed).choice(imgs, len(imgs))
    rows = {i: np.flatnonzero(px["img"] == i) for i in imgs}
    idx = np.concatenate([rows[i] for i in pick])
    return {k: v[idx] for k, v in px.items()}


def set_quick():
    """Smallest setting: the cells of experiments/table2_model_fits.py --quick, arm 0, few resamples."""
    global REGIMES, CURVS, NBLK, REAL4, ARMS, C2, B, NT2, OUT, MODEL
    RT.set_quick()
    OUT = CACHE / "coverage_quick"
    MODEL = OUT / "model"
    REGIMES, CURVS, NBLK, REAL4 = RT.REGIMES, RT.CURVS, RT.NBLK, RT.REAL4
    ARMS, C2, B, NT2 = ARMS[:1], CURVS, 5, 50
    QUICK[0] = True


def _pool(jobs):
    """Worker pool; spawned workers do not inherit the --quick setting, so each repeats it."""
    return Pool(jobs, initializer=set_quick if QUICK[0] else None)


def model_cell(a):
    """Rows 0..B of one model-tier cell: the cell itself and its image resamples, binned and model curves."""
    arm, c, k = a
    r, kimg = ARMS[arm]
    ci = ("-1.0", "+1.5").index(c)
    out = MODEL / f"arm{arm}_c{ci}_b{k}.npz"
    if out.exists() and int(np.load(out)["n_done"]) >= B + 1:
        return out.name
    px0 = subset(NT.cell_points(cf(REGIMES[r], c, k)), kimg)
    A = {q: np.full((B + 1, len(GRID)), np.nan) for q in CUR}
    it = np.zeros((B + 1, 2), int)
    for j in range(B + 1):
        px = resample(px0, None if j == 0 else [SEED_MODEL, arm, ci, k, j - 1])
        cur = {**bin_curves(px), **model_curves(px, MEM2)}
        for q in CUR:
            A[q][j] = cur[q]
        it[j] = cur["it4"], cur["it30"]
    MODEL.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, n_done=np.array(B + 1), iters=it, **A)
    tmp.replace(out)
    return out.name


def t2_cell(a):
    tag, c, b = a
    f = cf(tag, c, b)
    out = OUT / f"t2_{f.stem}.npz"
    if out.exists():
        return
    px0 = NT.cell_points(f)
    keys = ("ti", "cp_A", "cp_mean")
    A = {k: np.empty((NT2 + 1, len(GRID))) for k in keys}
    ri = FULL_REGIMES.index([r for r, t in REGIMES.items() if t == tag][0])
    for j in range(NT2 + 1):
        cur = bin_curves(resample(px0, None if j == 0 else [SEED_BIN, ri, FULL_CURVS.index(c), b, j - 1]))
        for k in keys:
            A[k][j] = cur[k]
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, **{k: v.astype(np.float32) for k, v in A.items()})
    tmp.rename(out)


def cover(est, D, target, sup):
    """Pointwise coverage of one curve in one cell. est (G,), D (B, G), target (G,)."""
    ok = sup & np.isfinite(est) & np.isfinite(target) & (np.isfinite(D).mean(0) >= 0.9)
    if ok.sum() < 3:
        return None
    lo, hi = np.nanpercentile(D[:, ok], [2.5, 97.5], axis=0)
    hit = (target[ok] >= lo) & (target[ok] <= hi)
    t3 = np.array_split(np.arange(ok.sum()), 3)
    return {"point": float(hit.mean()),
            "t1": float(hit[t3[0]].mean()), "t2": float(hit[t3[1]].mean()), "t3": float(hit[t3[2]].mean()),
            "width": float(np.mean(hi - lo)), "n": int(ok.sum())}


def pop_targets(tag, c, b, kimg):
    """Population targets for block b from the other blocks (all their images; binned curves on kimg-image subsets)."""
    oth = [NT.cell_points(cf(tag, c, k)) for k in range(NBLK) if k != b]
    t = np.load(FITS / f"truth_{cf(tag, c, b).stem}.npz")
    pool = {k: np.concatenate([p[k] for p in oth]) for k in oth[0]}
    bc = bin_curves(pool)
    ti_mean = np.nanmean([bin_curves(subset(p, kimg))["ti"] for p in oth], 0)
    T = {"ti": t["A_pop_mean"], "ti_own": ti_mean, "cp_A": bc["cp_A"], "cp_mean": bc["cp_mean"], "nu4_A": t["A_pop_rob"],
         "nu4_avg": t["avg_pop_rob"], "nu30_A": t["A_pop_mean"], "nu30_avg": t["avg_pop_mean"]}
    for d, (p, q) in DIFF.items():
        T[d] = bc[p] - T[q]
    T["cpA_minus_ti_own"] = bc["cp_A"] - ti_mean
    return T


def sim_check():
    rng = np.random.default_rng(0)
    hit = 0
    for _ in range(2000):
        x = rng.normal(0, 1, 20)
        m = x[rng.integers(0, 20, (200, 20))].mean(1)
        lo, hi = np.percentile(m, [2.5, 97.5])
        hit += lo <= 0 <= hi
    return hit / 2000


def summarise(rows, keys, nb):
    idx = np.random.default_rng(0).integers(0, nb, (NBOOT, nb))
    out = {}
    for q in keys:
        v = [r.get(q) for r in rows]
        if any(x is None for x in v):
            continue
        e = {}
        for s in ("point", "t1", "t2", "t3", "width"):
            a = np.array([x[s] for x in v])
            e[s] = float(a.mean())
            if s == "point":
                e["ci95"] = ci(a, idx)
        e["class"] = "close to nominal" if e["point"] >= 0.90 else ("approximate" if e["point"] >= 0.80 else "below 0.80")
        out[q] = e
    return out


def summary():
    sc = sim_check()
    lines = [f"CHECK {'OK' if 0.90 <= sc <= 0.95 else 'FAIL'}: percentile interval for a mean of 20 normal clusters, 200 resamples: coverage {sc:.3f} (expected about 0.93)"]
    res = {"sim_check": sc, "arms": {}, "binning": {}}
    for i, (r, kimg) in enumerate(ARMS):
        rows, caps, caps_model = [], 0, np.zeros(2, int)
        for k in range(NBLK):
            per = []
            for c in C2:
                f = MODEL / f"arm{i}_c{('-1.0', '+1.5').index(c)}_b{k}.npz"
                if not f.exists() or int(np.load(f)["n_done"]) < B + 1:
                    continue
                z = np.load(f)
                px0 = subset(NT.cell_points(cf(REGIMES[r], c, k)), kimg)
                T = pop_targets(REGIMES[r], c, k, kimg)
                supA, supM = NT.support(px0, "A"), NT.support(px0, "avg")
                caps += int((z["iters"] >= 300).sum())
                caps_model += (z["iters"] >= 300).sum(0)
                own = bin_curves(px0)                           # check: row 0 of the draw file is the cell itself
                res.setdefault("row0_check", 0.0)
                res["row0_check"] = max(res["row0_check"], max(float(np.nanmax(np.abs(own[q] - z[q][0]))) for q in own))
                row = {}
                for q in CUR:
                    row[q] = cover(z[q][0], z[q][1:], T[q], supM if q.endswith(("avg", "mean")) else supA)
                row["ti_own"] = cover(z["ti"][0], z["ti"][1:], T["ti_own"], supA)
                for d, (p, q) in DIFF.items():
                    row[d] = cover(z[p][0] - z[q][0], z[p][1:] - z[q][1:], T[d], supM if q.endswith("avg") else supA)
                row["cpA_minus_ti_own"] = cover(z["cp_A"][0] - z["ti"][0], z["cp_A"][1:] - z["ti"][1:], T["cpA_minus_ti_own"], supA)
                per.append(row)
            if len(per) == len(C2) and all(v is not None for p_ in per for v in p_.values()):
                rows.append({q: {s_: float(np.mean([p_[q][s_] for p_ in per])) for s_ in per[0][q]} for q in per[0]})
        if not rows:
            continue
        keys = list(rows[0])
        e = summarise(rows, keys, len(rows))
        e["blocks"], e["images"], e["cap_hits"] = len(rows), kimg, caps
        e["cap_hits_by_model"] = {"nu4": int(caps_model[0]), "nu30": int(caps_model[1])}
        res["arms"][r] = e
        lines.append(f"{r} ({kimg} images, {len(rows)} blocks, curvatures {', '.join(C2)}, {B} resamples; rows at the EM iteration limit {caps}):")
        for q in keys:
            if q in e:
                lines.append(f"    {q:>20}: pointwise {e[q]['point']:.3f} [{e[q]['ci95'][0]:.3f}, {e[q]['ci95'][1]:.3f}] (terciles {e[q]['t1']:.2f} "
                             f"{e[q]['t2']:.2f} {e[q]['t3']:.2f}), mean interval width {e[q]['width']:.3f} px -> {e[q]['class']}")
    if "row0_check" in res:
        lines.append(f"CHECK {'OK' if res['row0_check'] <= 1e-9 else 'FAIL'}: binned curves of row 0 in the model draw files equal the cells' curves (max |diff| {res['row0_check']:.2e})")
    t2 = sorted(OUT.glob("t2_*.npz"))
    if t2:
        for r in REAL4:
            rows = []
            for b in range(NBLK):
                per = []
                for c in CURVS:
                    f = OUT / f"t2_{cf(REGIMES[r], c, b).stem}.npz"
                    if not f.exists():
                        continue
                    z = np.load(f)
                    px0 = NT.cell_points(cf(REGIMES[r], c, b))
                    T = pop_targets(REGIMES[r], c, b, 24)
                    supA, supM = NT.support(px0, "A"), NT.support(px0, "avg")
                    row = {"ti": cover(z["ti"][0], z["ti"][1:], T["ti"], supA), "ti_own": cover(z["ti"][0], z["ti"][1:], T["ti_own"], supA),
                           "cp_A": cover(z["cp_A"][0], z["cp_A"][1:], T["cp_A"], supA), "cp_mean": cover(z["cp_mean"][0], z["cp_mean"][1:], T["cp_mean"], supM),
                           "cpA_minus_ti": cover(z["cp_A"][0] - z["ti"][0], z["cp_A"][1:] - z["ti"][1:], T["cpA_minus_ti"], supA),
                           "cpA_minus_ti_own": cover(z["cp_A"][0] - z["ti"][0], z["cp_A"][1:] - z["ti"][1:], T["cpA_minus_ti_own"], supA)}
                    per.append(row)
                if len(per) == len(CURVS):
                    rows.append({q: {s: float(np.mean([p[q][s] for p in per])) for s in per[0][q]} for q in per[0]})
            if rows:
                e = summarise(rows, list(rows[0]), len(rows))
                e["blocks"] = len(rows)
                res["binning"][r] = e
                lines.append(f"binning {r} ({len(rows)} blocks, {len(CURVS)} curvatures, {NT2} resamples): " + "; ".join(
                    f"{q} {e[q]['point']:.3f} [{e[q]['ci95'][0]:.3f}, {e[q]['ci95'][1]:.3f}]" for q in e if q != "blocks"))
    stem = "coverage_quick" if QUICK[0] else "coverage"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["model", "binning", "summary"])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="regime 1.05/0.50, curvature -1.0, blocks 0-1, few resamples")
    a = ap.parse_args()
    if a.quick:
        set_quick()
    if a.cmd == "model":
        pending = [(arm, c, k) for arm in range(len(ARMS)) for c in C2 for k in range(NBLK)]
        with _pool(a.jobs) as p:
            for j, name in enumerate(p.imap_unordered(model_cell, pending, chunksize=1), 1):
                print(f"model {j}/{len(pending)} {name}", flush=True)
    elif a.cmd == "binning":
        OUT.mkdir(parents=True, exist_ok=True)
        pending = [(REGIMES[r], c, b) for r in REAL4 for c in CURVS for b in range(NBLK)]
        with _pool(a.jobs) as p:
            for j, _ in enumerate(p.imap_unordered(t2_cell, pending, chunksize=2), 1):
                if j % 40 == 0 or j == len(pending):
                    print(f"binning {j}/{len(pending)}", flush=True)
    else:
        summary()


if __name__ == "__main__":
    main()
