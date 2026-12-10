"""QIBA CT-1C (7 human readers, known phantom truth): per-read and per-(lesion, series) tables.

Subcommands (run in order; each skips work already done):
  index   [--dicom DIR] [--work W]     SOP Instance UID -> series folder for every CT/SEG/SR file (headers only)
  reads   [--work W] [--xls F]         parse the 462 SR (reader number, sub-task code "3V1D-1" = reader 3, lesion 1,
                                       site D, arm 1; referenced CT images and SEG; Volume, Pixel Count, Long and Short
                                       Axis), join the reader-results spreadsheet; consistency checks of the reads
  convert [--dicom DIR] [--work W]     each CT series that was read -> W/nii/CT1C_NNN_0000.nii.gz (ct1c_common, LIDC rules)
  masks   [--work W]                   each read's SEG (8-bit, 0/255, sub-region, co-planar) -> boolean mask on its CT grid
  collect [--work W] [--xls F] [--truth F] --pred0 D --pred1 D [--out DIR]
                                       truth mapping (TRUTH below), readings, S0/S1 readings (the segmenter's
                                       predictions of the two LIDC-IDRI folds) by the LIDC rule; writes ct1c_reads.csv,
                                       ct1c_table.csv, ct1c_truth_map.csv, ct1c_checks.txt
  truthmap [--xls F] [--truth F]       the lesion-to-truth mapping from the spreadsheets
  check   [--tmp DIR]                  synthetic end-to-end test (DICOM CT, SEG, SR written here; no data needed)
Inputs (data/ct1c/, from The Cancer Imaging Archive, collection QIBA CT-1C):
  data/ct1c/dicom/<Modality>_<SeriesInstanceUID>/*.dcm   one folder per CT, SEG or SR series
  data/ct1c/ActualResults_20111019_SevenReaders_RepeatsMarked.xls                 reader results
  data/ct1c/StudyDescription_Demonstrator1C_0.3_fulltruthfrom3Afoldedin.xls       phantom truth (PhantomTruthing)
Outputs: work files under W (default <cache>/ct1c); tables in --out (default <results>/ct1c). The segmenter's
predictions (nnU-Net, CT1C_NNN.nii.gz on the converted images) are made outside this repository.
Ranges: 462 reads, 7 readers, 6 lesions, 11 scanner-arms; voxel spacing about 0.6-0.8 mm in-plane, 0.5-1.25 mm slices.
Usage: python data_prep/ct1c_readings.py <cmd> [...]   |   --quick: the synthetic check only
"""
import argparse, json, math, pathlib, re, sys

import numpy as np

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())
sys.path[:0] = [str(ROOT / d) for d in ("sizebias/estimators", "sizebias/phantom", "sizebias/width", "sizebias/lidc", "sizebias/retina",
                                         "sizebias/ct1c", "experiments", "data_prep", "configs")]
from ct1c_common import series_to_nifti, read_nifti, box_around, reading, ved  # noqa: E402
import paths  # noqa: E402

INPUTS = paths.DATA / "ct1c"
DICOM = INPUTS / "dicom"
WORK = paths.CACHE / "ct1c"
XLS = INPUTS / "ActualResults_20111019_SevenReaders_RepeatsMarked.xls"
TRUTH_XLS = INPUTS / "StudyDescription_Demonstrator1C_0.3_fulltruthfrom3Afoldedin.xls"
SUB = re.compile(r"^([1-7])V([1-6])([A-F])-([12])$")
PAD = (5, 10, 10)                                          # slices, rows, columns: the LIDC padding (data_prep/lidc_export.py PAD)
LEVELS = (5.0, 10.0, 20.0)
# truth table: (level, shape) -> PhantomTruthing LesionUIDs (volumes checked against the sheet at run time)
TRUTH = {(5.0, "spherical"): [37], (10.0, "spherical"): [6], (20.0, "spherical"): [9],
         (5.0, "spiculated"): [45, 46], (10.0, "spiculated"): [2], (20.0, "spiculated"): []}
TRUTH_UL = {37: 70.29, 6: 533.69, 9: 4286.76, 45: 69.47, 46: 68.71, 2: 524.67}
NOMINAL_20 = 4188.79


def dvol(v):
    return (6.0 * v / math.pi) ** (1 / 3) if v and v > 0 else float("nan")


# ------------------------------------------------------------------------------------------------- index
def index(dicom, work):
    import pydicom
    work = pathlib.Path(work)
    out = work / "ct1c_index.json"
    if out.exists():
        print(f"index exists: {out}")
        return
    ix, n = {}, 0
    for d in sorted(pathlib.Path(dicom).iterdir()):
        mod = d.name.split("_", 1)[0]
        if not d.is_dir() or mod not in ("CT", "SEG", "SR"):
            continue
        for f in d.glob("*.dcm"):
            h = pydicom.dcmread(str(f), stop_before_pixels=True, specific_tags=["SOPInstanceUID", "SeriesInstanceUID"])
            ix[str(h.SOPInstanceUID)] = [mod, str(h.SeriesInstanceUID), str(f)]
            n += 1
            if n % 10000 == 0:
                print(f"indexed {n} files", flush=True)
    work.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ix))
    by = {}
    for m, _, _ in ix.values():
        by[m] = by.get(m, 0) + 1
    print(f"index: {len(ix)} files ({', '.join(f'{k} {v}' for k, v in sorted(by.items()))}) -> {out}")


# ------------------------------------------------------------------------------------------------- SR
def parse_sr(f):
    """Reader number, sub-task code, CT image and SEG references, Volume / Pixel Count / Long and Short Axis."""
    import pydicom
    ds = pydicom.dcmread(str(f))
    r = {"sr_sop": str(ds.SOPInstanceUID), "reader_id": None, "subtask": None, "ct_refs": set(), "seg_refs": set(),
         "axis_refs": set(),
         "volume": None, "pixel_count": None, "long_axis": None, "short_axis": None, "site_text": None,
         "study_ref": None}
    seg_cls, ct_cls = "1.2.840.10008.5.1.4.1.1.66.4", "1.2.840.10008.5.1.4.1.1.2"

    def walk(seq, in_axis=False):
        for it in seq:
            vt = it.get("ValueType", "")
            cn = it.ConceptNameCodeSequence[0].CodeMeaning if "ConceptNameCodeSequence" in it else ""
            if vt == "TEXT" and cn == "Identifier within Person Observer's Role":
                r["reader_id"] = str(it.TextValue).strip()
            elif vt == "TEXT" and cn == "Worklist Sub-task Name":
                r["subtask"] = str(it.TextValue).strip()
            elif vt == "TEXT" and cn == "Procedure Description":
                r["site_text"] = str(it.TextValue).strip()
            elif vt == "UIDREF" and cn == "Study Instance UID":
                r["study_ref"] = str(it.UID)
            elif vt in ("IMAGE", "COMPOSITE") and "ReferencedSOPSequence" in it:
                for rs in it.ReferencedSOPSequence:
                    cls, uid = str(rs.ReferencedSOPClassUID), str(rs.ReferencedSOPInstanceUID)
                    if cls == seg_cls:
                        r["seg_refs"].add(uid)
                    elif cls.startswith(ct_cls):
                        r["ct_refs"].add(uid)
                        if in_axis:                        # images the long / short axis were measured on
                            r["axis_refs"].add(uid)
            elif vt == "NUM" and "MeasuredValueSequence" in it and len(it.MeasuredValueSequence):
                key = {"Volume": "volume", "Pixel Count": "pixel_count", "Long Axis": "long_axis",
                       "Short Axis": "short_axis"}.get(cn)
                if key and r[key] is None:
                    r[key] = float(it.MeasuredValueSequence[0].NumericValue)
            if "ContentSequence" in it:
                walk(it.ContentSequence, in_axis or (vt == "NUM" and cn in ("Long Axis", "Short Axis")))

    walk(ds.ContentSequence)
    r["ct_refs"], r["seg_refs"], r["axis_refs"] = sorted(r["ct_refs"]), sorted(r["seg_refs"]), sorted(r["axis_refs"])
    return r


def read_xls(f):
    """Reader-results spreadsheet (or a CSV with the same columns, for the synthetic check) -> dict key -> row."""
    import pandas as pd
    a = pd.read_csv(f) if str(f).endswith(".csv") else pd.read_excel(f, header=0)
    a = a.rename(columns={a.columns[7]: "mark"}) if len(a.columns) > 7 else a.assign(mark=None)
    a = a.dropna(subset=["Reader", "Lesion", "Scanner", "Arm"])
    out = {}
    for _, r in a.iterrows():
        k = (int(r.Reader), int(r.Lesion), str(r.Scanner).strip(), int(r.Arm))
        if k in out:
            raise SystemExit(f"STOP: duplicate spreadsheet key {k}")
        out[k] = {"xls_volume": float(r.Volume), "xls_ld": float(r["Volume LD"]), "xls_sd": float(r["Volume SD"]),
                  "repeat": int(str(r.mark).strip().upper() == "REPEAT")}
    return out


def reads(work, xls, expect=462):
    work = pathlib.Path(work)
    out = work / "ct1c_reads.json"
    if out.exists():
        print(f"reads exist: {out}")
        return
    ix = json.loads((work / "ct1c_index.json").read_text())
    srs = [v[2] for v in ix.values() if v[0] == "SR"]
    tab, fails, rows = read_xls(xls), [], []
    for f in sorted(srs):
        r = parse_sr(f)
        m = SUB.match(r["subtask"] or "")
        if not m:
            fails.append(f"no sub-task code in {f}: {r['subtask']}")
            continue
        rd, les, site, arm = int(m[1]), int(m[2]), m[3], int(m[4])
        if r["reader_id"] is not None and r["reader_id"] != str(rd):
            fails.append(f"{r['subtask']}: observer identifier {r['reader_id']} differs from the sub-task reader")
        refs = r["axis_refs"] or r["ct_refs"]               # release notes item 9: the series of the SD/LD images
        ct_series = sorted({ix[u][1] for u in refs if u in ix and ix[u][0] == "CT"})
        n_all = len({ix[u][1] for u in r["ct_refs"] if u in ix and ix[u][0] == "CT"})
        segs = [u for u in r["seg_refs"] if u in ix and ix[u][0] == "SEG"]
        miss = [u for u in refs if u not in ix]
        if len(ct_series) != 1:
            fails.append(f"{r['subtask']}: references CT images of {len(ct_series)} series ({len(miss)} refs not present)")
        if len(segs) != 1:
            fails.append(f"{r['subtask']}: {len(segs)} SEG instances referenced and present (of {len(r['seg_refs'])})")
        x = tab.get((rd, les, site, arm))
        if x is None:
            fails.append(f"{r['subtask']}: key not in the spreadsheet")
        rows.append({"reader": rd, "lesion": les, "site": site, "arm": arm, "subtask": r["subtask"],
                     "sr_sop": r["sr_sop"], "seg_sop": segs[0] if len(segs) == 1 else None,
                     "seg_path": ix[segs[0]][2] if len(segs) == 1 else None,
                     "series_uid": ct_series[0] if len(ct_series) == 1 else None, "n_series_referenced": n_all,
                     "series_from": "axis" if r["axis_refs"] else "library",
                     "sr_volume": r["volume"], "sr_pixel_count": r["pixel_count"], "sr_long_axis": r["long_axis"],
                     "sr_short_axis": r["short_axis"], "site_text": r["site_text"], **(x or {})})
    keys = {(r["reader"], r["lesion"], r["site"], r["arm"]) for r in rows}
    ok = True
    if len(rows) != expect or len(keys) != expect:
        fails.append(f"{len(rows)} SR with a code, {len(keys)} distinct keys; expected {expect}")
    if keys != set(tab):
        fails.append(f"SR keys and spreadsheet keys differ: {len(keys - set(tab))} only in SR, {len(set(tab) - keys)} only in sheet")
    agree = [abs(r["sr_volume"] - r["xls_volume"]) <= 1e-3 * abs(r["xls_volume"])
             for r in rows if r.get("sr_volume") is not None and r.get("xls_volume") is not None]
    share = float(np.mean(agree)) if agree else 0.0
    print(f"SR volume equals spreadsheet volume (rel. diff <= 0.1%) on {sum(agree)} of {len(rows)} reads ({share:.1%})")
    if share < 0.95:
        fails.append(f"SR/spreadsheet volume agreement {share:.1%} < 95%")
    per_arm = {}
    for r in rows:
        per_arm.setdefault((r["site"], r["arm"]), set()).add(r["series_uid"])
    for k, v in sorted(per_arm.items()):
        if len(v) != 1:
            print(f"NOTE scanner-arm {k[0]}{k[1]}: reads on {len(v)} series (tables keyed by lesion and series)")
    print(f"read CT series: {len({r['series_uid'] for r in rows if r['series_uid']})}; scanner-arms {len(per_arm)}")
    for f in fails[:30]:
        print("FAIL", f)
        ok = False
    work.mkdir(parents=True, exist_ok=True)
    if not ok:
        raise SystemExit(f"STOP: {len(fails)} read checks failed ; nothing written")
    out.write_text(json.dumps(rows))
    print(f"reads: {len(rows)} SR parsed, all checks passed -> {out}")


# ------------------------------------------------------------------------------------------------- convert
def convert(dicom, work):
    work = pathlib.Path(work)
    rows = json.loads((work / "ct1c_reads.json").read_text())
    series = sorted({r["series_uid"] for r in rows})
    cases = {u: f"CT1C_{i + 1:03d}" for i, u in enumerate(series)}
    (work / "ct1c_cases.json").write_text(json.dumps(cases, indent=1))
    bad = {}
    for u, c in cases.items():
        files = sorted((pathlib.Path(dicom) / f"CT_{u}").glob("*.dcm"))
        g, why = series_to_nifti(files, work / "nii", c, work / "geom")
        if why:
            bad[u] = why
            print(f"NOT CONVERTED {c} {u}: {why}", flush=True)
        else:
            print(f"{c}: {g['shape']} spacing {[round(s, 3) for s in g['spacing']]} {g['description'][:50]}", flush=True)
    (work / "ct1c_not_converted.json").write_text(json.dumps(bad, indent=1))
    print(f"convert: {len(cases) - len(bad)} of {len(cases)} read series converted")


# ------------------------------------------------------------------------------------------------- SEG
def seg_mask(seg_path, geom):
    """SEG (8-bit fractional or binary, sub-region, co-planar) -> (z0, r0, c0, bool array (nz, nr, nc)) on the CT grid.
    Every frame must sit on a CT slice (|dz| <= 10% of the spacing) and on the pixel grid (offset within 0.05 px)."""
    import pydicom
    ds = pydicom.dcmread(str(seg_path))
    sh = ds.SharedFunctionalGroupsSequence[0]
    ps = [float(x) for x in sh.PixelMeasuresSequence[0].PixelSpacing]
    iop = [float(x) for x in sh.PlaneOrientationSequence[0].ImageOrientationPatient]
    dz, dr, dc = geom["spacing"]
    if abs(ps[0] - dr) > 1e-3 or abs(ps[1] - dc) > 1e-3:
        raise ValueError(f"pixel spacing {ps} differs from CT {dr, dc}")
    if np.abs(np.array(iop) - np.array(geom["iop"])).max() > 1e-3:
        raise ValueError("orientation differs from CT")
    px = ds.pixel_array
    px = px[None] if px.ndim == 2 else px
    if str(getattr(ds, "SegmentationType", "BINARY")) == "FRACTIONAL":
        thr = float(getattr(ds, "MaximumFractionalValue", 255)) / 2
        fr = px > thr
    else:
        fr = px > 0
    zs, x0, y0 = np.array(geom["z"]), geom["ipp0"][0], geom["ipp0"][1]
    ks, rs, cs = [], [], []
    for i, pf in enumerate(ds.PerFrameFunctionalGroupsSequence):
        p = [float(x) for x in pf.PlanePositionSequence[0].ImagePositionPatient]
        k = int(np.argmin(np.abs(zs - p[2])))
        if abs(zs[k] - p[2]) > 0.1 * dz:
            raise ValueError(f"frame {i} z {p[2]} is not on a CT slice")
        cf, rf = (p[0] - x0) / dc, (p[1] - y0) / dr
        if abs(cf - round(cf)) > 0.05 or abs(rf - round(rf)) > 0.05:
            raise ValueError(f"frame {i} is off the pixel grid ({rf:.3f}, {cf:.3f})")
        ks.append(k), rs.append(int(round(rf))), cs.append(int(round(cf)))
    if len(set(rs)) != 1 or len(set(cs)) != 1:
        raise ValueError("frames have different in-plane origins")
    k0, k1 = min(ks), max(ks)
    m = np.zeros((k1 - k0 + 1, fr.shape[1], fr.shape[2]), bool)
    for i, k in enumerate(ks):
        m[k - k0] |= fr[i]
    if not m.any():
        raise ValueError("empty mask")
    return k0, rs[0], cs[0], m


def masks(work):
    work = pathlib.Path(work)
    rows = json.loads((work / "ct1c_reads.json").read_text())
    cases = json.loads((work / "ct1c_cases.json").read_text())
    bad = json.loads((work / "ct1c_not_converted.json").read_text())
    md = work / "masks"
    md.mkdir(exist_ok=True)
    fails = []
    for r in rows:
        f = md / f"{r['subtask']}.npz"
        if f.exists() or r["series_uid"] in bad:
            continue
        geom = json.loads((work / "geom" / f"{cases[r['series_uid']]}.geom.json").read_text())
        try:
            k0, r0, c0, m = seg_mask(r["seg_path"], geom)
        except ValueError as e:
            fails.append(f"{r['subtask']}: {e}")
            continue
        np.savez_compressed(f, origin=np.array([k0, r0, c0]), mask=m)
    for x in fails[:30]:
        print("FAIL", x)
    if fails:
        raise SystemExit(f"STOP: {len(fails)} SEG objects could not be placed on their CT grid")
    print(f"masks: {len(list(md.glob('*.npz')))} reader masks on the CT grid")


# ------------------------------------------------------------------------------------------------- truth mapping
def truth_check(truth_xls):
    """The TRUTH table volumes must equal the PhantomTruthing sheet's values for those LesionUIDs."""
    import pandas as pd
    t = pd.read_excel(truth_xls, sheet_name="PhantomTruthing", header=None).iloc[2:, :6]
    t.columns = ["uid", "ld", "cp", "vol", "shape", "hu"]
    t = t.dropna(subset=["uid"])
    t["uid"] = t.uid.astype(int)
    bad = []
    for uid, v in TRUTH_UL.items():
        row = t[t.uid == uid]
        if len(row) != 1 or abs(float(row.vol.iloc[0]) - v) > 0.005 or int(row.hu.iloc[0]) != -10:
            bad.append(uid)
        shp = str(row["shape"].iloc[0]).strip().lower() if len(row) else ""
        want = "spherical" if uid in (37, 6, 9) else "spiculated"
        if shp != want:
            bad.append(uid)
    if bad:
        raise SystemExit(f"STOP: truth rows {sorted(set(bad))} do not match the TRUTH table")
    return "truth rows 37, 6, 9, 45, 46, 2 match the TRUTH table (volume, -10 HU, shape)"


def truth_map(xls):
    """Lesion-to-truth mapping from the spreadsheet: level by median reported diameter (nearest of 5/10/20 mm, log scale),
    shape by median LD / d within the level (larger = spiculated; < 5% apart = ambiguous)."""
    tab = read_xls(xls)
    per = {}
    for (rd, les, site, arm), x in tab.items():
        d = dvol(x["xls_volume"])
        per.setdefault(les, []).append((d, x["xls_ld"] / d if d > 0 else np.nan))
    out = {}
    for les, v in sorted(per.items()):
        dm = float(np.nanmedian([a for a, _ in v]))
        lvl = min(LEVELS, key=lambda L: abs(math.log(dm / L)))
        out[les] = {"lesion": les, "median_d_reported": round(dm, 3), "level": lvl,
                    "median_ld_over_d": round(float(np.nanmedian([b for _, b in v])), 4)}
    for L in LEVELS:
        ls = [k for k, o in out.items() if o["level"] == L]
        if len(ls) != 2:
            raise SystemExit(f"STOP: level {L} mm has {len(ls)} lesions (expected 2); mapping rule cannot be applied")
        a, b = sorted(ls, key=lambda k: out[k]["median_ld_over_d"])
        ra, rb = out[a]["median_ld_over_d"], out[b]["median_ld_over_d"]
        amb = (rb - ra) / ra < 0.05
        for k, shp in ((a, "spherical"), (b, "spiculated")):
            o = out[k]
            o["shape"], o["shape_ambiguous"] = shp, int(amb)
            cand = [TRUTH[(L, "spherical")], TRUTH[(L, "spiculated")]]
            groups = [TRUTH[(L, shp)]] if not amb else (cand if all(cand) else [])
            uids = [u for g_ in groups for u in g_]
            if uids:                                       # mean within a shape, then (ambiguous) mean of the shapes
                v = float(np.mean([np.mean([TRUTH_UL[u] for u in g_]) for g_ in groups]))
                o.update(truth_uids=" ".join(map(str, uids)), v_true=round(v, 3), d_true=round(dvol(v), 4),
                         truth_status="ambiguous-mean" if amb else "mapped")
            else:
                o.update(truth_uids="", v_true=float("nan"), d_true=float("nan"), truth_status="missing")
            o["v_nominal_sens"] = NOMINAL_20 if (L == 20.0 and o["truth_status"] == "missing") else float("nan")
    return out


# ------------------------------------------------------------------------------------------------- collect
def _place(m, origin, lo, shape):
    """Mask m at origin (scan coordinates) into a zero array of `shape` starting at lo."""
    out = np.zeros(shape, bool)
    a = [o - l for o, l in zip(origin, lo)]
    src = tuple(slice(max(-x, 0), max(min(s, n - x), max(-x, 0))) for x, s, n in zip(a, m.shape, shape))
    if any(sl.stop <= sl.start for sl in src):
        return out                                         # the mask lies outside the box
    dst = tuple(slice(max(x, 0), max(x, 0) + (sl.stop - sl.start)) for x, sl in zip(a, src))
    out[dst] = m[src]
    return out


def collect(work, xls, truth_xls, pred0, pred1, outdir):
    import csv
    work, outdir = pathlib.Path(work), pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    msg = [truth_check(truth_xls)] if truth_xls else ["truth sheet check skipped (synthetic run)"]
    tm = truth_map(xls)
    rows = json.loads((work / "ct1c_reads.json").read_text())
    cases = json.loads((work / "ct1c_cases.json").read_text())
    bad = json.loads((work / "ct1c_not_converted.json").read_text())
    mk = {}
    for r in rows:
        f = work / "masks" / f"{r['subtask']}.npz"
        if f.exists():
            z = np.load(f)
            mk[r["subtask"]] = (tuple(int(x) for x in z["origin"]), z["mask"])
    # per-read table
    geoms = {u: json.loads((work / "geom" / f"{c}.geom.json").read_text()) for u, c in cases.items() if u not in bad}
    for r in rows:
        g = geoms.get(r["series_uid"])
        if g is None or r["subtask"] not in mk:
            r.update(seg_voxels=0, v_seg=float("nan"), d_seg=float("nan"), status="no mask")
            continue
        n = int(mk[r["subtask"]][1].sum())
        v = n * float(np.prod(g["spacing"]))
        r.update(seg_voxels=n, v_seg=v, d_seg=dvol(v), status="ok", case=cases[r["series_uid"]])
        r["d_rep"] = dvol(r.get("xls_volume"))
    rel = np.array([abs(r["d_seg"] - r["d_rep"]) / r["d_rep"] for r in rows if r["status"] == "ok" and r.get("d_rep")])
    pc = [r["seg_voxels"] == int(r["sr_pixel_count"]) for r in rows
          if r["status"] == "ok" and r.get("sr_pixel_count") is not None]
    msg.append(f"SEG voxel count equals SR Pixel Count on {sum(pc)} of {len(pc)} reads")
    big = float(np.mean(rel > 0.25)) if len(rel) else 1.0
    msg.append(f"reader SEG vs reported diameter: |rel. diff| > 25% on {big:.1%} of reads (stop if > 50%)")
    if big > 0.5:
        (outdir / "ct1c_checks.txt").write_text("\n".join(msg) + "\nSTOP\n")
        raise SystemExit("STOP: SEG and reported diameters disagree on most reads: geometry or parsing error")
    cols_r = ["reader", "lesion", "site", "arm", "subtask", "repeat", "series_uid", "case", "status", "seg_voxels",
              "v_seg", "d_seg", "sr_volume", "sr_pixel_count", "sr_long_axis", "sr_short_axis", "xls_volume", "xls_ld",
              "xls_sd", "d_rep", "sr_sop", "seg_sop"]
    with open(outdir / "ct1c_reads.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols_r, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["lesion"], r["site"], r["arm"], r["reader"])))
    # per (lesion, series)
    groups = {}
    for r in rows:
        if r["status"] == "ok":
            groups.setdefault((r["series_uid"], r["lesion"]), []).append(r)
    unions = {}
    for (u, les), rs in groups.items():
        lo = np.min([mk[r["subtask"]][0] for r in rs], 0)
        hi = np.max([np.array(mk[r["subtask"]][0]) + mk[r["subtask"]][1].shape - 1 for r in rs], 0)
        unions[(u, les)] = (lo, hi)
    preds = {0: pathlib.Path(pred0) if pred0 else None, 1: pathlib.Path(pred1) if pred1 else None}
    segcache = {}
    out = []
    for (u, les), rs in sorted(groups.items(), key=lambda kv: (cases[kv[0][0]], kv[0][1])):
        g = geoms[u]
        lo, hi = unions[(u, les)]
        box = box_around(lo, hi, PAD, g["shape"])
        blo = [s.start for s in box]
        bshape = tuple(s.stop - s.start for s in box)
        rm = np.stack([_place(mk[r["subtask"]][1], mk[r["subtask"]][0], blo, bshape) for r in rs])
        union = rm.any(0)
        c50 = rm.mean(0) >= 0.5
        sp = g["spacing"]
        others = []
        for (u2, l2), (lo2, hi2) in unions.items():
            if u2 == u and l2 != les:
                rs2 = groups[(u2, l2)]
                others.append(np.stack([_place(mk[r["subtask"]][1], mk[r["subtask"]][0], blo, bshape) for r in rs2]).any(0))
        t = tm[les]
        row = {"lesion": les, "level": t["level"], "shape": t["shape"], "shape_ambiguous": t["shape_ambiguous"],
               "truth_status": t["truth_status"], "truth_uids": t["truth_uids"], "v_true": t["v_true"],
               "d_true": t["d_true"], "v_nominal_sens": t["v_nominal_sens"], "series_uid": u, "case": cases[u],
               "site": rs[0]["site"], "arms": "".join(sorted({str(r["arm"]) for r in rs})),
               "description": g["description"], "dz": sp[0], "dr": sp[1], "dc": sp[2], "n_readers": len(rs),
               "union_voxels": int(union.sum()), "v_C50": float(c50.sum() * np.prod(sp)), "d_C50": ved(c50, sp)}
        ds_ = []
        for j in range(1, 8):
            rj = [r for r in rs if r["reader"] == j]
            if rj:
                ds_.append(rj[0]["d_seg"])
                row.update({f"v_R{j}": rj[0]["v_seg"], f"d_R{j}": rj[0]["d_seg"], f"drep_R{j}": rj[0]["d_rep"],
                            f"ld_R{j}": rj[0]["xls_ld"], f"sd_R{j}": rj[0]["xls_sd"], f"repeat_R{j}": rj[0]["repeat"]})
            else:
                row.update({f"v_R{j}": np.nan, f"d_R{j}": np.nan, f"drep_R{j}": np.nan, f"ld_R{j}": np.nan,
                            f"sd_R{j}": np.nan, f"repeat_R{j}": 0})
        row["RM"] = float(np.mean(ds_))
        for f, pdir in preds.items():
            if pdir is None:
                continue
            key = (f, u)
            if key not in segcache:
                for k_ in [k_ for k_ in segcache if k_[1] != u]:
                    del segcache[k_]                       # keep both folds of the current series only
                segcache[key] = read_nifti(pdir / f"{cases[u]}.nii.gz") > 0
            seg = segcache[key]
            if seg.shape != tuple(g["shape"]):
                raise SystemExit(f"STOP: prediction {cases[u]} fold {f} has shape {seg.shape}, CT {g['shape']}")
            m, det, tr, shr = reading(seg[box], union, others)
            from scipy import ndimage
            ncomp = int(len(np.unique(ndimage.label(m, np.ones((3, 3, 3), bool))[0])) - 1) if det else 0
            prim = det and not tr and not shr
            row.update({f"S{f}_any": int(det), f"S{f}_trunc": int(tr), f"S{f}_shared": int(shr),
                        f"S{f}_detected": int(prim), f"S{f}_ncomp": ncomp,
                        f"S{f}_v_any": float(m.sum() * np.prod(sp)) if det else np.nan,
                        f"S{f}_d_any": ved(m, sp) if det else np.nan,
                        f"S{f}_d": ved(m, sp) if prim else np.nan})
        out.append(row)
    cols = list(out[0].keys())
    for r in out[1:]:
        cols += [k for k in r if k not in cols]
    with open(outdir / "ct1c_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(out)
    with open(outdir / "ct1c_truth_map.csv", "w", newline="") as fh:
        tc = ["lesion", "median_d_reported", "level", "median_ld_over_d", "shape", "shape_ambiguous", "truth_uids",
              "v_true", "d_true", "truth_status", "v_nominal_sens"]
        w = csv.DictWriter(fh, tc)
        w.writeheader()
        w.writerows([tm[k] for k in sorted(tm)])
    msg.append(f"tables: {len(rows)} reads, {len(out)} (lesion, series) rows, {len({o['series_uid'] for o in out})} series; "
               f"not converted {len(bad)}; reads without mask {sum(r['status'] != 'ok' for r in rows)}")
    for f in (0, 1):
        if preds[f] is not None:
            msg.append(f"S{f}: component over the readers' union on {sum(o.get(f'S{f}_any', 0) for o in out)} of {len(out)}; "
                       f"truncated {sum(o.get(f'S{f}_trunc', 0) for o in out)}, shared {sum(o.get(f'S{f}_shared', 0) for o in out)}")
    msg.append("truth map: " + "; ".join(f"lesion {k} -> {v['level']:.0f} mm {v['shape']}"
                                          f"{' (ambiguous)' if v['shape_ambiguous'] else ''} [{v['truth_status']}]"
                                          for k, v in sorted(tm.items())))
    (outdir / "ct1c_checks.txt").write_text("\n".join(msg) + "\n")
    print("\n".join(msg))
    print(f"collect: wrote ct1c_reads.csv, ct1c_table.csv, ct1c_truth_map.csv, ct1c_checks.txt to {outdir}")


# ------------------------------------------------------------------------------------------------- synthetic check
def _write_ct(d, uid_series, study, n=40, rows=64, cols=64, ps=0.7, dz=1.0, z0=-50.0, spheres=(), shuffle=True):
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    d.mkdir(parents=True, exist_ok=True)
    sops = []
    rng = np.random.default_rng(1)
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(n):
        z = z0 + i * dz
        img = np.full((rows, cols), -1000.0)
        rr, cc = np.mgrid[0:rows, 0:cols]
        for (cr, ccol, cz, rad, hu) in spheres:
            dd = ((rr - cr) * ps) ** 2 + ((cc - ccol) * ps) ** 2 + (z - cz) ** 2
            img[dd <= rad ** 2] = hu
        fm = FileMetaDataset()
        fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        sop = generate_uid()
        fm.MediaStorageSOPInstanceUID = sop
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = fm
        ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = fm.MediaStorageSOPClassUID, sop, "CT"
        ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.SeriesDescription = uid_series, study, "synthetic"
        ds.InstanceNumber = int(order[i]) + 1
        ds.ImagePositionPatient = [-10.0, -20.0, z]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [ps, ps]
        ds.Rows, ds.Columns = rows, cols
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = (img + 1024).astype(np.uint16).tobytes()
        pydicom.dcmwrite(str(d / f"{sop}.dcm"), ds, enforce_file_format=True)
        sops.append((sop, z))
    return sops


def _write_seg(f, study, mask_slices, z_of, r0, c0, ps, uid):
    """mask_slices: list of (z, 2D bool) -> 8-bit FRACTIONAL SEG with per-frame positions (as CT-1C)."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"
    fm.MediaStorageSOPInstanceUID = uid
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = fm
    ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = fm.MediaStorageSOPClassUID, uid, "SEG"
    ds.SeriesInstanceUID, ds.StudyInstanceUID = uid + ".1", study
    ds.SegmentationType, ds.MaximumFractionalValue = "FRACTIONAL", 255
    fr = np.stack([m for _, m in mask_slices]).astype(np.uint8) * 255
    ds.NumberOfFrames, ds.Rows, ds.Columns = fr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    pm, po = Dataset(), Dataset()
    pm.PixelSpacing, pm.SliceThickness = [ps, ps], 1.0
    po.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    sh = Dataset()
    sh.PixelMeasuresSequence, sh.PlaneOrientationSequence = Sequence([pm]), Sequence([po])
    ds.SharedFunctionalGroupsSequence = Sequence([sh])
    pfs = []
    for z, _ in mask_slices:
        pp, pf = Dataset(), Dataset()
        pp.ImagePositionPatient = [-10.0 + c0 * ps, -20.0 + r0 * ps, z]
        pf.PlanePositionSequence = Sequence([pp])
        pfs.append(pf)
    ds.PerFrameFunctionalGroupsSequence = Sequence(pfs)
    ds.PixelData = fr.tobytes()
    pydicom.dcmwrite(str(f), ds, enforce_file_format=True)


def _item(vt, meaning, rel="CONTAINS", **kw):
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence
    it = Dataset()
    it.RelationshipType, it.ValueType = rel, vt
    cn = Dataset()
    cn.CodeValue, cn.CodingSchemeDesignator, cn.CodeMeaning = "X", "99TEST", meaning
    it.ConceptNameCodeSequence = Sequence([cn])
    if vt == "TEXT":
        it.TextValue = kw["text"]
    elif vt == "NUM":
        mv, u = Dataset(), Dataset()
        mv.NumericValue = str(kw["value"])[:16]
        u.CodeValue, u.CodingSchemeDesignator, u.CodeMeaning = "mm3", "UCUM", "mm3"
        mv.MeasurementUnitsCodeSequence = Sequence([u])
        it.MeasuredValueSequence = Sequence([mv])
    elif vt == "IMAGE":
        rs = Dataset()
        rs.ReferencedSOPClassUID, rs.ReferencedSOPInstanceUID = kw["cls"], kw["uid"]
        it.ReferencedSOPSequence = Sequence([rs])
    if "children" in kw:
        it.ContentSequence = Sequence(kw["children"])
    return it


def _write_sr(f, subtask, reader, ct_uid, seg_uid, volume, count):
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.88.33"
    uid = generate_uid()
    fm.MediaStorageSOPInstanceUID, fm.TransferSyntaxUID = uid, ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = fm
    ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = fm.MediaStorageSOPClassUID, uid, "SR"
    ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.StudyDescription = uid + ".1", uid + ".2", subtask
    ds.ValueType = "CONTAINER"
    ct_cls, seg_cls = "1.2.840.10008.5.1.4.1.1.2", "1.2.840.10008.5.1.4.1.1.66.4"
    ds.ContentSequence = Sequence([
        _item("TEXT", "Identifier within Person Observer's Role", "HAS OBS CONTEXT", text=str(reader)),
        _item("CONTAINER", "Image Library", children=[_item("IMAGE", "", cls=ct_cls, uid=ct_uid)]),
        _item("CONTAINER", "Reading Sub-task", children=[
            _item("TEXT", "Worklist Sub-task Name", "HAS OBS CONTEXT", text=subtask)]),
        _item("CONTAINER", "Image Sub-region", children=[
            _item("NUM", "Volume", value=volume), _item("NUM", "Pixel Count", value=count),
            _item("NUM", "Long Axis", value=7.0), _item("NUM", "Short Axis", value=5.0),
            _item("IMAGE", "Region Raster", cls=seg_cls, uid=seg_uid)])])
    pydicom.dcmwrite(str(f), ds, enforce_file_format=True)


def check(tmp):
    """Synthetic test: 2 series x 6 lesions x 2 readers (expect 24 reads), known sphere volumes; SEG placement, SR
    parsing, spreadsheet join, conversion, readings and the S rule are checked against the construction."""
    import csv
    import SimpleITK as sitk
    from pydicom.uid import generate_uid
    import shutil
    tmp = pathlib.Path(tmp)
    shutil.rmtree(tmp, ignore_errors=True)                 # the synthetic series get new UIDs on every run
    dic, work, out = tmp / "dicom", tmp / "work", tmp / "out"
    ps, dz = 0.7, 1.0
    lesions = {1: (16, 16, -38.0, 2.5), 2: (16, 46, -38.0, 5.0), 3: (40, 30, -25.0, 9.5),
               4: (16, 16, -15.0, 2.5), 5: (50, 50, -8.0, 5.0), 6: (40, 30, 2.0, 9.0)}
    sph = [(r, c, z, rad, 0.0) for r, c, z, rad in lesions.values()]
    xrows, truth = [], {}
    for site, arm in (("A", 1), ("B", 2)):
        su, st = generate_uid(), generate_uid()
        sops = _write_ct(dic / f"CT_{su}", su, st, spheres=sph, n=64, z0=-50.0)
        zs = np.array([z for _, z in sops])
        for les, (cr, cc, cz, rad) in lesions.items():
            for rd in (1, 2):
                grow = 0.0 if rd == 1 else 0.7                     # reader 2 marks a larger sphere
                R = rad + grow
                rr, cc_ = np.mgrid[0:64, 0:64]
                slices = []
                for z in zs:
                    m = ((rr - cr) * ps) ** 2 + ((cc_ - cc) * ps) ** 2 + (z - cz) ** 2 <= R ** 2
                    if m.any():
                        slices.append((z, m))
                w = int(2 * R / ps) + 6
                r0, c0 = int(min(max(cr - R / ps - 3, 0), 64 - w)), int(min(max(cc - R / ps - 3, 0), 64 - w))
                sub = [(z, m[r0:r0 + w, c0:c0 + w]) for z, m in slices]
                seg_uid = generate_uid()
                (dic / f"SEG_{seg_uid}.1").mkdir(parents=True, exist_ok=True)
                _write_seg(dic / f"SEG_{seg_uid}.1" / "seg.dcm", st, sub, None, r0, c0, ps, seg_uid)
                n = int(sum(m.sum() for _, m in sub))
                v = n * ps * ps * dz
                truth[(rd, les, site, arm)] = n
                code = f"{rd}V{les}{site}-{arm}"
                (dic / f"SR_{code}").mkdir(parents=True, exist_ok=True)
                _write_sr(dic / f"SR_{code}" / "sr.dcm", code, rd, sops[len(sops) // 2][0], seg_uid, v, n)
                xrows.append({"Reader": rd, "Lesion": les, "Scanner": site, "Arm": arm,
                              "Volume LD": 2 * R * (1.0 if les in (1, 2, 3) else 1.6), "Volume SD": 2 * R,
                              "Volume": v, "mark": "REPEAT" if (rd, les) == (1, 1) else ""})
    xls = tmp / "reads.csv"
    with open(xls, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["Reader", "Lesion", "Scanner", "Arm", "Volume LD", "Volume SD", "Volume", "mark"])
        w.writeheader()
        w.writerows(xrows)
    index(dic, work)
    reads(work, xls, expect=24)
    convert(dic, work)
    masks(work)
    cases = json.loads((work / "ct1c_cases.json").read_text())
    ok = True
    for u, c in cases.items():                              # fake predictions: S = truth spheres, fold 1 misses lesion 1
        img = sitk.ReadImage(str(work / "nii" / f"{c}_0000.nii.gz"))
        a = sitk.GetArrayFromImage(img)
        for f in (0, 1):
            seg = (a > -500).astype(np.uint8)
            if f == 1:
                g = json.loads((work / "geom" / f"{c}.geom.json").read_text())
                k = int(np.argmin(np.abs(np.array(g["z"]) + 38.0)))
                seg[max(k - 4, 0):k + 5, 10:23, 10:23] = 0
            o = sitk.GetImageFromArray(seg)
            o.CopyInformation(img)
            (work / f"pred_f{f}").mkdir(exist_ok=True)
            sitk.WriteImage(o, str(work / f"pred_f{f}" / f"{c}.nii.gz"))
        ok &= bool(a.min() == -1000 and a.max() == 0)
    collect(work, xls, None, work / "pred_f0", work / "pred_f1", out)
    tab = list(csv.DictReader(open(out / "ct1c_table.csv")))
    rds = list(csv.DictReader(open(out / "ct1c_reads.csv")))
    c1 = len(rds) == 24 and all(int(r["seg_voxels"]) == truth[(int(r["reader"]), int(r["lesion"]), r["site"], int(r["arm"]))]
                                for r in rds)
    print("1. 24 reads parsed and joined; every SEG voxel count equals its construction:", c1)
    c2 = len(tab) == 12 and all(int(t["n_readers"]) == 2 for t in tab)
    print("2. 12 (lesion, series) rows, 2 readers each:", c2)
    c3 = all(int(t["S0_detected"]) == 1 for t in tab) and \
        all((int(t["S1_detected"]) == 0) == (t["lesion"] == "1") for t in tab)
    print("3. S0 detects all lesions; S1 misses exactly lesion 1:", c3)
    errs = [abs(float(t["S0_d"]) - 2 * lesions[int(t["lesion"])][3]) for t in tab]
    c4 = max(errs) < 0.5
    print(f"4. S0 diameter close to the sphere's (largest |d - 2r| {max(errs):.3f} mm < 0.5):", c4)
    c5 = all(float(t["d_R2"]) > float(t["d_R1"]) for t in tab) and \
        all(abs(float(t["d_C50"]) - float(t["d_R2"])) < 1e-9 for t in tab)
    print("5. reader 2 larger than reader 1; C50 of two readers = their union = reader 2:", c5)
    tm = {int(r["lesion"]): r for r in csv.DictReader(open(out / "ct1c_truth_map.csv"))}
    c6 = [tm[k]["level"] for k in range(1, 7)] == ["5.0", "10.0", "20.0", "5.0", "10.0", "20.0"] and \
        [tm[k]["shape"] for k in (1, 4)] == ["spherical", "spiculated"] and tm[6]["truth_status"] == "missing" and \
        tm[3]["truth_status"] == "mapped"
    print("6. truth map: levels 5/10/20 x 2; LD/d rule gives the spiculated lesion; 20 mm spiculated has no truth:", c6)
    rep = [r for r in rds if r["repeat"] == "1"]
    c7 = len(rep) == 2 and all(r["reader"] == "1" and r["lesion"] == "1" for r in rep)
    print("7. REPEAT marks carried to the read table:", c7)
    ok &= c1 and c2 and c3 and c4 and c5 and c6 and c7
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index"); a.add_argument("--dicom", default=str(DICOM)); a.add_argument("--work", default=str(WORK))
    b = sub.add_parser("reads"); b.add_argument("--work", default=str(WORK)); b.add_argument("--xls", default=str(XLS))
    c = sub.add_parser("convert"); c.add_argument("--dicom", default=str(DICOM)); c.add_argument("--work", default=str(WORK))
    d = sub.add_parser("masks"); d.add_argument("--work", default=str(WORK))
    e = sub.add_parser("collect"); e.add_argument("--work", default=str(WORK)); e.add_argument("--xls", default=str(XLS))
    e.add_argument("--truth", default=str(TRUTH_XLS)); e.add_argument("--pred0", required=True)
    e.add_argument("--pred1", required=True); e.add_argument("--out", default=str(paths.RESULTS / "ct1c"))
    k = sub.add_parser("check"); k.add_argument("--tmp", default=str(paths.CACHE / "ct1c_check"))
    t = sub.add_parser("truthmap"); t.add_argument("--xls", default=str(XLS)); t.add_argument("--truth", default=str(TRUTH_XLS))
    if sys.argv[1:] == ["--quick"]:
        sys.argv[1:] = ["check"]
    x = ap.parse_args()
    paths.need_packages("pydicom", "SimpleITK", *(["pandas"] if x.cmd in ("reads", "collect", "truthmap", "check") else []),
                        *(["xlrd"] if x.cmd in ("reads", "collect", "truthmap") else []))
    if x.cmd in ("index", "convert"):
        paths.require(x.dicom, "ct1c", "QIBA CT-1C DICOM series (data/ct1c/dicom/<Modality>_<SeriesInstanceUID>/)")
    if x.cmd in ("reads", "masks", "collect"):
        paths.require(x.work, "ct1c", "CT-1C work folder (made by the index command)")
    if x.cmd in ("reads", "collect", "truthmap"):
        paths.require(x.xls, "ct1c", "CT-1C reader-results spreadsheet")
    if x.cmd in ("collect", "truthmap"):
        paths.require(x.truth, "ct1c", "CT-1C truth spreadsheet")
    if x.cmd == "index":
        index(x.dicom, x.work)
    elif x.cmd == "reads":
        reads(x.work, x.xls)
    elif x.cmd == "convert":
        convert(x.dicom, x.work)
    elif x.cmd == "masks":
        masks(x.work)
    elif x.cmd == "collect":
        collect(x.work, x.xls, x.truth, x.pred0, x.pred1, x.out)
    elif x.cmd == "truthmap":
        print(truth_check(x.truth))
        for k, v in truth_map(x.xls).items():
            print(k, v["level"], v["shape"], "ambiguous" if v["shape_ambiguous"] else "", v["truth_status"])
    else:
        sys.exit(0 if check(x.tmp) else 1)


if __name__ == "__main__":
    main()
