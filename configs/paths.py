"""Folders used by the scripts.

Defaults are relative to the repository. Each can be moved with an environment variable:
  SIZEBIAS_CACHE    phantom cells, cached readings and fitted curves   (default: ./cache)
  SIZEBIAS_DATA     the public datasets, laid out as in README.md                  (default: ./data)
  SIZEBIAS_RESULTS  summaries written by the experiment scripts                    (default: ./results)
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = pathlib.Path(os.environ.get("SIZEBIAS_CACHE", ROOT / "cache"))
DATA = pathlib.Path(os.environ.get("SIZEBIAS_DATA", ROOT / "data"))
RESULTS = pathlib.Path(os.environ.get("SIZEBIAS_RESULTS", ROOT / "results"))

SOURCES = {
    "stare": "https://cecas.clemson.edu/~ahoover/stare/",
    "chasedb1": "https://researchdata.kingston.ac.uk/96/",
    "drive": "https://drive.grand-challenge.org/",
    "fovea": "https://doi.org/10.6084/m9.figshare.28329338",
    "lidc": "https://www.cancerimagingarchive.net/collection/lidc-idri/",
    "ct1c": "https://www.cancerimagingarchive.net/collection/qiba-ct-1c/",
}


def results_file(name):
    """Path of a result file in the results folder (created when missing)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS / name


def require(path, dataset, what=None):
    """Stop with a download message when an input is missing."""
    path = pathlib.Path(path)
    if path.exists():
        return path
    sys.exit(f"{what or dataset} not found at {path}.\n"
             f"Download {dataset} from {SOURCES.get(dataset, 'its owner')} and place it there "
             f"(layout in README.md), or set SIZEBIAS_DATA to the folder that holds it.")


def need_packages(*names):
    """Stop with an install message when an optional package of requirements-lidc-ct1c.txt is missing."""
    import importlib.util
    missing = [n for n in names if importlib.util.find_spec(n) is None]
    if missing:
        sys.exit(f"Missing package(s) {', '.join(missing)}: pip install -r requirements-lidc-ct1c.txt")
