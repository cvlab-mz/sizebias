"""Dice overlap of the reported retinal network with each observer on the four datasets.

Inputs: the observers' maps and the masks of the first network trained with the default loss (run dice1,
data/masks/<set>/dice1/<stem>_mask.png), as loaded by real_data.load (native resolution). Dice per image between the
network's mask and each observer's map, and between the two observers; mean over images.
Checks: the Dice of a map with itself is 1; Dice is symmetric.
Output: <results>/retina_dice.{json,txt}.
Usage: python experiments/text_retina_dice.py [--sets stare,chasedb1,drive,fovea] [--jobs N] [--quick]
  --quick: STARE only. --jobs is accepted for a uniform interface; the script runs serially.
"""
import argparse, json, pathlib, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import real_data as RD  # noqa: E402
import paths  # noqa: E402

RUN = "dice1"


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return 2.0 * (a & b).sum() / (a.sum() + b.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="stare,chasedb1,drive,fovea")
    ap.add_argument("--jobs", type=int, default=1, help="accepted for a uniform interface; the script runs serially")
    ap.add_argument("--quick", action="store_true", help="STARE only")
    a = ap.parse_args()
    if a.quick:
        a.sets = "stare"
    res, lines, ok = {}, [], True
    for name in a.sets.split(","):
        items, obs = RD.load(name, False, (RUN,))
        d_first = [dice(S[RUN], A) for _, _, A, B, S in items]
        d_second = [dice(S[RUN], B) for _, _, A, B, S in items]
        d_obs = [dice(A, B) for _, _, A, B, S in items]
        _, _, A, B, S = items[0]
        ok &= dice(A, A) == 1.0 and abs(dice(A, B) - dice(B, A)) < 1e-15
        res[name] = {"images": len(items), "observers": list(obs), "network_vs_first": float(np.mean(d_first)), "network_vs_second": float(np.mean(d_second)),
                     "between_observers": float(np.mean(d_obs))}
        lines.append(f"{name:>8} ({len(items)} images): network against {obs[0]} {np.mean(d_first):.3f}, against {obs[1]} {np.mean(d_second):.3f}; "
                     f"observers against each other {np.mean(d_obs):.3f}")
    lines.append(f"CHECK {'OK' if ok else 'FAIL'}: self-overlap 1, symmetry")
    stem = "retina_dice_quick" if a.quick else "retina_dice"
    paths.results_file(stem + ".json").write_text(json.dumps(res, indent=1))
    paths.results_file(stem + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
