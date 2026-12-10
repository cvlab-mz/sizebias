"""Classical, training-free vessel segmenter (Frangi filter), used as a stand-in or extra segmenter.

frangi_segmenter(img): CLAHE on the green channel, Frangi vesselness (dark ridges, scales 1 to 6 px), Otsu threshold
inside the field of view, objects of fewer than 50 px removed, holes filled.
Run as a script, it writes the masks of one or more retinal datasets to data/masks/<set>/frangi/<stem>_mask.png (0/1),
the layout experiments/table7_retina_ranking.py reads.
Usage: python sizebias/retina/frangi.py [--sets stare,chasedb1,drive,fovea]
"""
import argparse
import pathlib
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import exposure, filters, morphology

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import width as gw  # noqa: E402


def frangi_segmenter(img):
    """Classical, training-free vessel segmenter: CLAHE green channel, Frangi (dark ridges), Otsu in the FOV."""
    g = exposure.equalize_adapthist(img[..., 1] / 255.0, clip_limit=0.01)
    v = filters.frangi(g, sigmas=np.arange(1, 7, 1.0), black_ridges=True)
    fov = gw.fov_mask(img)
    t = filters.threshold_otsu(v[fov])
    m = (v > t) & fov
    m = morphology.remove_small_objects(m, 50)
    return ndi.binary_fill_holes(m)


def main():
    import paths
    from observers import DATASETS, require
    ap = argparse.ArgumentParser(description="Write Frangi masks of the retinal datasets.")
    ap.add_argument("--sets", default="stare,chasedb1,drive,fovea")
    a = ap.parse_args()
    for name in a.sets.split(","):
        require(name)
        ds = DATASETS[name]
        out = paths.DATA / "masks" / name / "frangi"
        out.mkdir(parents=True, exist_ok=True)
        stems = sorted(f.stem for f in ds["dir"].glob(ds["glob"]))
        for stem in stems:
            f = out / f"{stem}_mask.png"
            if not f.exists():
                img = np.array(Image.open(ds["img"](ds["dir"], stem)).convert("RGB"))
                Image.fromarray(frangi_segmenter(img).astype(np.uint8)).save(f)
        print(f"{name}: {len(stems)} masks in {out}")


if __name__ == "__main__":
    main()
