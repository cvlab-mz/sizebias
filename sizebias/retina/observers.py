"""Retinal datasets with two observers: where the images and the two observers' vessel masks are.

DATASETS[name] gives the dataset folder (under the data folder, see configs/paths.py), the image glob, and functions of the
image stem that return the image path and each observer's mask path:
  stare     data/stare/images/im*.ppm, data/stare/labels-ah/<stem>.ah.ppm, data/stare/labels-vk/<stem>.vk.ppm
  chasedb1  data/chasedb1/Image_*.jpg, <stem>_1stHO.png, <stem>_2ndHO.png
  drive     data/drive/test/images/*_test.tif, data/drive/test/1st_manual/<nn>_manual1.gif,
            data/drive/test/2nd_manual/<nn>_manual2.gif
  fovea     data/fovea/FOVEA*_p_img.png, <case>_p_ve_1.png, <case>_p_ve_2.png (preoperative cases)
gray(f) reads a mask file as a boolean array.
"""
import pathlib
import sys

import numpy as np
from PIL import Image

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
import paths  # noqa: E402

DRIVE_TEST = paths.DATA / "drive" / "test"
DATASETS = {   # images, then (observer name, label path) pairs, each a function of the image stem
    "stare": {"dir": paths.DATA / "stare", "glob": "images/im*.ppm", "desc": "STARE, 20 images",
              "img": lambda d, s: d / "images" / f"{s}.ppm",
              "obs": {"ah": lambda d, s: d / "labels-ah" / f"{s}.ah.ppm",
                      "vk": lambda d, s: d / "labels-vk" / f"{s}.vk.ppm"}},
    "chasedb1": {"dir": paths.DATA / "chasedb1", "glob": "Image_*.jpg", "desc": "CHASE_DB1, 28 images",
                 "img": lambda d, s: d / f"{s}.jpg",
                 "obs": {"1stHO": lambda d, s: d / f"{s}_1stHO.png",
                         "2ndHO": lambda d, s: d / f"{s}_2ndHO.png"}},
    "drive": {"dir": DRIVE_TEST, "glob": "images/*_test.tif",
              "desc": "DRIVE test, 20 images", "img": lambda d, s: d / "images" / f"{s}.tif",
              "obs": {"1st": lambda d, s: DRIVE_TEST / "1st_manual" / f"{s[:2]}_manual1.gif",
                      "2nd": lambda d, s: DRIVE_TEST / "2nd_manual" / f"{s[:2]}_manual2.gif"}},
    "fovea": {"dir": paths.DATA / "fovea", "glob": "FOVEA*_p_img.png", "desc": "FOVEA preoperative, 40 images",
              "img": lambda d, s: d / f"{s}.png",
              "obs": {"ve1": lambda d, s: d / f"{s[:8]}_p_ve_1.png",
                      "ve2": lambda d, s: d / f"{s[:8]}_p_ve_2.png"},
              "od": lambda d, s: (d / f"{s[:8]}_p_od_1.png", d / f"{s[:8]}_p_od_2.png")},
}


def require(name):
    """Stop with a download message when the dataset's images are missing."""
    ds = DATASETS[name]
    paths.require(ds["dir"], name, f"{ds['desc']} (images and both observers' masks)")
    if not any(ds["dir"].glob(ds["glob"])):
        paths.require(ds["dir"] / ds["glob"], name, f"{ds['desc']} (files {ds['glob']})")
    if name == "drive":
        paths.require(DRIVE_TEST / "2nd_manual", name, "DRIVE test set, second observer's masks (test/2nd_manual)")


def gray(f):
    a = np.array(Image.open(f))
    return (a[..., 0] if a.ndim == 3 else a).astype(np.uint8) > 0
