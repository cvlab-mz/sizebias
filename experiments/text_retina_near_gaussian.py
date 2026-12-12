"""Near-Gaussian (nu = 30) sensitivity of the retinal gaps between common practice and the model.

Point estimates, segmenter run dice1. The model is refitted with nu = 4 and with nu = 30 with each observer as anchor;
binned curves, grid and supported range as experiments/table7_retina.py. For each difference (common practice minus
model, on the average scale and on each observer's own scale): the largest gap under nu = 4 with its bootstrap
interval from the retinal summary, the gap under nu = 30 at the same width, and the largest gap under nu = 30. A
conclusion changes when the nu = 30 gap at that width has the other sign or lies inside the nearer interval end.
Checks (stop on failure): the nu = 4 refit reproduces the point curves of the retinal summary to 1e-6 px and the
binned curves to 1e-9 px; the largest gap is computed twice.
Inputs: the readings and summaries of experiments/table7_retina.py (run, summary) and the result of
experiments/table7_retina_failed_draws.py.
Output: <results>/retina_near_gaussian.{json,txt}.
Usage: python experiments/text_retina_near_gaussian.py [--sets stare,chasedb1,drive,fovea] [--jobs N] [--quick]
  --jobs 2 fits the nu = 4 and the nu = 30 model of a dataset side by side; the default is one after the other.
  --quick: STARE only, against the --quick summary of table7_retina.py and table7_retina_failed_draws.py.
"""
import argparse, json, pathlib, sys
from multiprocessing import Pool

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import table7_retina as rb  # noqa: E402
from table7_retina_failed_draws import summary_path  # noqa: E402
from mem_model import MEM2  # noqa: E402
import paths  # noqa: E402

DIFFS = {"avg_cp_A": ("cp_A", "avg"), "avg_cp_B": ("cp_B", "avg"), "avg_cp_mean": ("cp_mean", "avg"),
         "own_cp_A": ("cp_A", "own_A"), "own_cp_B": ("cp_B", "own_B")}


def arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def model_curves(px, G, nu):
    Y = {k: px[k] for k in "ABS"}
    O = {k: px["o" + k] for k in "ABS"}
    out = {}
    for anc, oth in (("A", "B"), ("B", "A")):
        m = MEM2(nu=nu).fit(Y, O, anc)
        if anc == "A":
            out["avg"] = np.interp(G, m.g + m.a[oth] / 2, m.a["S"] - m.a[oth] / 2, left=np.nan, right=np.nan)
        out[f"own_{anc}"] = np.interp(G, m.g, m.a["S"], left=np.nan, right=np.nan)
    return out


def _fit(a):
    px, G, nu = a
    return model_curves(px, G, nu)


def largest_gap_loop(c, m, sup):
    """Second computation of the largest absolute gap (loop)."""
    best = 0.0
    for a, b, s in zip(c, m, sup):
        if s and np.isfinite(a - b) and abs(a - b) > best:
            best = abs(a - b)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="stare,chasedb1,drive,fovea")
    ap.add_argument("--jobs", type=int, default=1, help="2 fits the two models of a dataset side by side (twice the memory)")
    ap.add_argument("--quick", action="store_true", help="STARE only, against the quick retinal summary")
    a = ap.parse_args()
    if a.quick:
        a.sets = "stare"
    tag = "_quick" if a.quick else ""
    res, lines = {"sets": {}}, []
    for name in a.sets.split(","):
        fx = summary_path(name, tag)
        if not fx.exists():
            sys.exit(f"{fx} not found. Run first: python experiments/table7_retina.py summary --sets {name}" + (" --quick" if tag else ""))
        X = json.loads(fx.read_text())
        px = rb.load(name)
        G = rb.grid(name)
        lo, hi = rb._support(px)
        sup = (G >= lo) & (G <= hi)
        oA, oB, oS = px["oA"], px["oB"], px["oS"]
        mean = 0.5 * (px["A"] + px["B"])
        cp = {"cp_A": rb.binned_curve((px["S"] - px["A"])[oA & oS], px["A"][oA & oS], G),
              "cp_B": rb.binned_curve((px["S"] - px["B"])[oB & oS], px["B"][oB & oS], G),
              "cp_mean": rb.binned_curve((px["S"] - mean)[oA & oB & oS], mean[oA & oB & oS], G)}
        if a.jobs >= 2:
            with Pool(2) as p:
                m_rob, m_ng = p.map(_fit, [(px, G, 4.0), (px, G, 30.0)])
        else:
            m_rob, m_ng = model_curves(px, G, 4.0), model_curves(px, G, 30.0)
        for k, xk in (("avg", "avg_A"), ("own_A", "own_A"), ("own_B", "own_B")):       # stop: nu = 4 reproduces the summary
            d = np.nanmax(np.abs(m_rob[k] - arr(X["curves"][xk]["est"])))
            if not d < 1e-6:
                sys.exit(f"CHECK FAIL {name} {k}: nu = 4 refit differs from the retinal summary by {d}")
        for k in cp:
            if not np.nanmax(np.abs(cp[k] - arr(X["curves"][k]["est"]))) < 1e-9:
                sys.exit(f"CHECK FAIL {name} {k}: binned curve differs from the retinal summary")
        e = {"supported_px": [lo, hi], "model_shift_max": {k: float(np.nanmax(np.abs(m_ng[k] - m_rob[k])[sup])) for k in m_rob}, "differences": {}}
        for nm, (c, m) in DIFFS.items():
            d_rob, d_ng = cp[c] - m_rob[m], cp[c] - m_ng[m]
            i_rob = int(np.nanargmax(np.where(sup, np.abs(d_rob), -np.inf)))
            i_ng = int(np.nanargmax(np.where(sup, np.abs(d_ng), -np.inf)))
            if abs(largest_gap_loop(cp[c], m_ng[m], sup) - abs(d_ng[i_ng])) > 1e-12:
                sys.exit("CHECK FAIL: largest gap by two computations")
            ci = X["differences"][nm]["interval_at_largest"]
            if abs(G[i_rob] - X["differences"][nm]["at_px"]) > 1e-9:
                sys.exit("CHECK FAIL: width of the largest gap differs from the retinal summary")
            near = min(abs(ci[0]), abs(ci[1]))
            g_at = float(d_ng[i_rob])
            changed = bool(np.sign(g_at) != np.sign(d_rob[i_rob]) or abs(g_at) < near)
            e["differences"][nm] = {"nu4_largest": float(d_rob[i_rob]), "nu4_at_px": float(G[i_rob]), "nu4_interval": ci,
                                    "nu30_at_same_width": g_at, "nu30_largest": float(d_ng[i_ng]), "nu30_at_px": float(G[i_ng]),
                                    "conclusion_changes": changed}
            lines.append(f"{name:>9} {nm:<12} nu4 {d_rob[i_rob]:+.2f} at {G[i_rob]:.2f} px [{ci[0]:+.2f}, {ci[1]:+.2f}] | nu30 same width {g_at:+.2f} | "
                         f"nu30 largest {d_ng[i_ng]:+.2f} at {G[i_ng]:.2f} px | {'CHANGES' if changed else 'holds'}")
        lines.append(f"{name:>9} largest |nu30 - nu4| of the model curve over the supported range: " +
                     ", ".join(f"{k} {v:.3f}" for k, v in e["model_shift_max"].items()) + " px; nu4 refit reproduces the retinal summary (< 1e-6)")
        res["sets"][name] = e
        print("\n".join(lines[-6:]), flush=True)
    paths.results_file(f"retina_near_gaussian{tag}.json").write_text(json.dumps(res, indent=1))
    paths.results_file(f"retina_near_gaussian{tag}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
