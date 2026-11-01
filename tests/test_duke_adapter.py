"""Duke-Breast-Cancer-MRI adapter helpers on synthetic inputs: box and display mapping, slice sampling, legends, the
mapping-table row parser and index, xlsx tables, a tiny synthetic DICOM pre/post pair and both modes end to end."""
import json
import random
import zipfile
from collections import Counter, defaultdict
from xml.sax.saxutils import escape

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import duke_breast_mri as m

H, W, N = 20, 24, 10                     # non-square slices catch row/column swaps
BOX = (5, 8, 15, 20, 2, 5)               # rows 5-8, columns 15-20, slices 2-5 (1-based inclusive)
GE, SIEMENS, MIRRORED = [-1, 0, 0, 0, -1, 0], [1, 0, 0, 0, 1, 0], [-1, 0, 0, 0, 1, 0]
PARAMS = {"image": "post_1", "edge_frac": 0.2, "max_slices": 3, "window_slices": 4,
          "mri_percentiles": [[0.0, 1.0], [99.0, 99.9]], "z_tol_mm": 0.05, "inplane_tol_mm": 0.5,
          "seed_key": "duke_breast_mri"}
SUBTYPE_LEGEND = "{0 = luminal-like,\n1 = ER/PR pos, HER2 pos,\n2 = her2,\n3 = trip neg}"
LABEL_VALUES = {"0": "luminal-like", "1": "ER/PR pos, HER2 pos", "2": "her2", "3": "trip neg"}


# ---- geometry -------------------------------------------------------------------------------------------------------
def test_box_xywh_and_flips_follow_the_pixels():
    r0, r1, c0, c1 = BOX[:4]
    img = np.zeros((H, W), np.uint8)
    img[r0 - 1:r1, c0 - 1:c1] = 1                         # pixel_array[row - 1, column - 1]
    box = m.box_xywh(r0, r1, c0, c1)
    assert box == [14.0, 4.0, 6.0, 4.0]
    for fx in (False, True):
        for fy in (False, True):
            out = m.flip_image(img, fx, fy)
            ys, xs = np.nonzero(out)
            x, y, w, h = m.flip_box(box, (W, H), fx, fy)
            assert (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) == (x, y, w, h)
    assert m.flip_box(box, (W, H), True, True) == [4.0, 12.0, 6.0, 4.0]


def test_display_flips():
    assert m.display_flips(SIEMENS) == (False, False)
    assert m.display_flips(GE) == (True, True)
    assert m.display_flips(MIRRORED) == (True, False)
    assert m.display_flips([0.99932, 0, 0.0366, 0, 1, 0]) == (False, False)       # Siemens, tilted ~2 degrees
    assert m.display_flips([0, 1, 0, 0, 0, -1]) is None                            # sagittal
    assert [m.display_tag(*f) for f in ((False, False), (True, False), (False, True), (True, True))] == \
        ["", "_fx", "_fy", "_rot180"]


def test_pick_slices_and_spread():
    assert m.pick_slices(89, 112, 5, 0.2) == [94, 97, 101, 104, 107]   # 24 slices -> 4 dropped per end -> 93..108
    assert m.pick_slices(2, 5, 3, 0.2) == [2, 4, 5]                    # floor(0.8) = 0 dropped
    assert m.pick_slices(10, 11, 5, 0.2) == [10, 11]                   # short range: every slice
    assert m.pick_slices(1, 21, 1, 0.2) == [11]                        # one slice: the centre
    for a, b, k in ((1, 131, 5), (7, 9, 3), (40, 59, 3)):
        got = m.pick_slices(a, b, k, 0.2)
        assert got == sorted(set(got)) and 1 <= len(got) <= k and all(a <= s <= b for s in got)
    assert m.spread(160, 24)[0] == 1 and m.spread(160, 24)[-1] == 160 and len(m.spread(160, 24)) == 24
    assert m.spread(3, 24) == [1, 2, 3]


def test_volume_window():
    vol = np.zeros((2, 10, 10), np.float32)
    vol[:, 2:8, 2:8] = np.arange(36, dtype=np.float32).reshape(6, 6) + 100
    lo, hi = m.volume_window(vol, "post_1", [[0.0, 1.0], [99.0, 99.9]], random.Random(0))
    assert 100 <= lo < 101 and 134 < hi <= 135                       # air (the minimum) is left out
    lo, hi = m.volume_window(vol - 120, "subtraction", [[0.0, 1.0], [99.0, 99.9]], random.Random(0))
    assert lo == 0.0 and 14 < hi <= 15                               # positive voxels only
    with pytest.raises(ValueError):
        m.volume_window(np.zeros((2, 4, 4), np.float32), "post_1", [[0.0, 1.0], [99.0, 99.9]], random.Random(0))


# ---- tables ---------------------------------------------------------------------------------------------------------
def test_parse_legend():
    assert m.parse_legend(SUBTYPE_LEGEND) == LABEL_VALUES
    assert m.parse_legend("Bilateral breast cancer?\n{ 0=no 1=yes}") == {"0": "no", "1": "yes"}
    assert m.parse_legend("{0 = no, 1 = yes}") == {"0": "no", "1": "yes"}
    assert m.parse_legend("no legend here") == {}


def test_parse_mapping_row():
    sop, uid = "1.2.3.4", "1.3.6.1.4.1.14519.5.2.1.15147"
    orig = "DICOM_Images/Breast_MRI_001/post_1/Breast_MRI_001_post_1_050.dcm"
    classic = f"Duke-Breast-Cancer-MRI/Breast_MRI_001/1.3.6.1.4.1.9/{uid}/1-050.dcm"
    assert m.parse_mapping_row(sop, orig, classic) == ("Breast_MRI_001", "post_1", uid, 50)
    assert m.parse_mapping_row(sop, orig.replace("_050", "_051"), classic) is None      # slice numbers disagree
    assert m.parse_mapping_row(sop, orig.replace("/post_1/", "/pre/"), classic) is None  # role disagrees
    assert m.parse_mapping_row(sop, orig, classic.replace("MRI_001", "MRI_002")) is None
    assert m.parse_mapping_row("", orig, classic) is None


def _col(j: int) -> str:
    s = ""
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


def _xlsx(path, sheets: dict) -> None:
    """Minimal workbook: sheets = {name: {(row, col): value}} (row 1-based, col 0-based); text shared, numbers inline."""
    shared, index = [], {}
    parts = {}
    for k, (name, cells) in enumerate(sheets.items(), 1):
        rows = defaultdict(list)
        for (r, c), v in sorted(cells.items()):
            ref = f"{_col(c)}{r}"
            if isinstance(v, (int, float)):
                rows[r].append(f'<c r="{ref}"><v>{v}</v></c>')
            else:
                if v not in index:
                    index[v] = len(shared)
                    shared.append(v)
                rows[r].append(f'<c r="{ref}" t="s"><v>{index[v]}</v></c>')
        body = "".join(f'<row r="{r}">{"".join(cs)}</row>' for r, cs in sorted(rows.items()))
        parts[f"xl/worksheets/sheet{k}.xml"] = f'<worksheet xmlns="{m._M}"><sheetData>{body}</sheetData></worksheet>'
    parts["xl/workbook.xml"] = (f'<workbook xmlns="{m._M}" xmlns:r="{m._R}"><sheets>'
                                + "".join(f'<sheet name="{escape(n)}" sheetId="{k}" r:id="rId{k}"/>'
                                          for k, n in enumerate(sheets, 1)) + "</sheets></workbook>")
    parts["xl/_rels/workbook.xml.rels"] = (f'<Relationships xmlns="{m._PR}">'
                                           + "".join(f'<Relationship Id="rId{k}" Type="ws" Target="worksheets/sheet{k}.xml"/>'
                                                     for k in range(1, len(sheets) + 1)) + "</Relationships>")
    parts["xl/sharedStrings.xml"] = f'<sst xmlns="{m._M}">' + "".join(f"<si><t>{escape(s)}</t></si>" for s in shared) + "</sst>"
    with zipfile.ZipFile(path, "w") as z:
        for name, xml in parts.items():
            z.writestr(name, xml)


def _boxes_sheet(rows: dict) -> dict:
    cells = {(1, j): h for j, h in enumerate(m.BOX_HEADER)}
    for i, (pid, box) in enumerate(sorted(rows.items()), 2):
        cells[(i, 0)] = pid
        cells.update({(i, j + 1): v for j, v in enumerate(box)})
    return {"Sheet1": cells}


CLIN_COLS = {"subtype": 3, "bilateral": 5, "multifocal": 8, "contralateral": 9}


def _clinical_sheet(rows: dict) -> dict:
    """rows = {patient: (subtype, bilateral, multifocal, contralateral)} -> a 'Data' sheet laid out like the real one."""
    c = {(1, 0): "Patient Information", (2, 0): "Patient ID", (2, 3): "Mol Subtype", (3, 3): SUBTYPE_LEGEND,
         (2, 4): "Mol Subtype (for the other side)", (2, 5): "Bilateral Information",
         (3, 5): "Bilateral breast cancer?\n{ 0=no 1=yes}", (2, 8): "Multicentric/Multifocal", (3, 8): "{0 = no, 1 = yes}",
         (2, 9): "Contralateral Breast Involvement", (3, 9): "{0 = no, 1 = yes}"}
    for i, (pid, vals) in enumerate(sorted(rows.items()), 4):
        c[(i, 0)] = pid
        for key, v in zip(("subtype", "bilateral", "multifocal", "contralateral"), vals):
            c[(i, CLIN_COLS[key])] = v
    return {"Data": c, "Legend": {(1, 0): "x"}}


def test_read_boxes_and_clinical(tmp_path):
    p = tmp_path / "boxes.xlsx"
    _xlsx(p, _boxes_sheet({"Breast_MRI_002": (1, 2, 3, 4, 5, 6), "Breast_MRI_001": BOX}))
    assert m.read_boxes(p) == {"Breast_MRI_001": BOX, "Breast_MRI_002": (1, 2, 3, 4, 5, 6)}
    bad = tmp_path / "bad.xlsx"
    _xlsx(bad, {"Sheet1": {(1, 0): "Patient ID", (1, 1): "Start Column"}})
    with pytest.raises(AdapterError):
        m.read_boxes(bad)
    c = tmp_path / "clinical.xlsx"
    _xlsx(c, _clinical_sheet({"Breast_MRI_001": (0, 0, 0, 0), "Breast_MRI_002": (3, "NC", 1, 0)}))
    rows, legends = m.read_clinical(c, "Data", m.CLINICAL_COLUMNS)
    assert rows["Breast_MRI_001"] == {"subtype": "0", "bilateral": "0", "multifocal": "0", "contralateral": "0"}
    assert rows["Breast_MRI_002"] == {"subtype": "3", "bilateral": "NC", "multifocal": "1", "contralateral": "0"}
    assert m.parse_legend(legends["subtype"]) == LABEL_VALUES
    assert m.single_lesion_context(rows["Breast_MRI_001"]) == (True, "ok")
    assert m.single_lesion_context(rows["Breast_MRI_002"]) == (False, "multicentric_multifocal")
    assert m.single_lesion_context({"multifocal": "0", "contralateral": "0", "bilateral": "1"}) == (False, "bilateral")
    assert m.single_lesion_context({"multifocal": "0", "contralateral": "0", "bilateral": "NC"}) == (True, "ok")
    with pytest.raises(AdapterError):                                # a column name must be unique and present
        m.read_clinical(c, "Data", {"subtype": "Molecular Subtype"})


def _mapping_rows(series: dict) -> list:
    """series = {uid: (patient, role, [sop of slice 1, slice 2, ...])} -> mapping-table rows."""
    rows = []
    for uid, (pid, role, sops) in series.items():
        for n, sop in enumerate(sops, 1):
            rows.append((sop, f"DICOM_Images/{pid}/{role}/{pid}_{role}_{n:03d}.dcm",
                         f"Duke-Breast-Cancer-MRI/{pid}/1.2.826.0.9/{uid}/1-{n:03d}.dcm"))
    return rows


def _mapping_xlsx(path, rows: list) -> None:
    cells = {(1, j): h for j, h in enumerate(m.MAP_HEADER)}
    cells[(1, 3)] = "descriptive_path"
    for i, row in enumerate(rows, 2):
        cells.update({(i, j): v for j, v in enumerate(row)})
    _xlsx(path, {"Breast-Cancer-MRI-filepath_file": cells})


def test_build_mapping_index(tmp_path):
    p = tmp_path / "map.xlsx"
    rows = _mapping_rows({"9.1": ("Breast_MRI_001", "pre", ["a1", "a2"]), "9.2": ("Breast_MRI_001", "post_1", ["b1", "b2"]),
                          "9.3": ("Breast_MRI_001", "post_2", ["c1"])})
    rows.append(("x9", "DICOM_Images/Breast_MRI_001/pre/Breast_MRI_001_pre_003.dcm",
                 "Duke-Breast-Cancer-MRI/Breast_MRI_001/1.2/9.1/1-004.dcm"))          # numbers disagree: dropped
    _mapping_xlsx(p, rows)
    idx, st = m.build_mapping_index(p)
    assert set(idx) == {"9.1", "9.2"}                                                   # pre and post_1 only
    assert idx["9.1"] == {"patient": "Breast_MRI_001", "role": "pre", "slices": {"a1": 1, "a2": 2}}
    assert st["mapping_rows_unparsed"] == 1
    raw = tmp_path / "raw"
    (raw / "_downloads").mkdir(parents=True)
    p.rename(raw / "_downloads" / "map.xlsx")
    st = Counter()
    assert m.mapping_index(raw, "_downloads/map.xlsx", st) == idx and st["mapping_index:built"] == 1
    assert m.mapping_index(raw, "_downloads/map.xlsx", st) == idx and st["mapping_index:cached"] == 1


def test_load_allowlist(tmp_path):
    p = tmp_path / "allow.json"
    p.write_text(json.dumps({"series": [{"uid": "1", "patient": "Breast_MRI_001", "role": "pre"},
                                        {"uid": "2", "patient": "Breast_MRI_001", "role": "post_1"}],
                             "unmatched": [{"patient": "Breast_MRI_004", "descriptions": []}]}))
    assert m.load_allowlist(p) == ({"Breast_MRI_001": {"pre": "1", "post_1": "2"}}, {"Breast_MRI_004"})
    p.write_text(json.dumps({"series": [{"uid": "1", "patient": "Breast_MRI_001", "role": "pre"},
                                        {"uid": "3", "patient": "Breast_MRI_001", "role": "pre"}]}))
    with pytest.raises(AdapterError):
        m.load_allowlist(p)


# ---- synthetic DICOM ------------------------------------------------------------------------------------------------
ORDER = [7, 2, 9, 4, 1, 10, 5, 3, 8, 6]   # on-disk file k holds slice ORDER[k]: names are not the slice order


def _write_series(d, uid, iop, enhance: bool, z0: float = 60.0, tag: str = "9") -> dict:
    """N slices (slice number n at z = z0 - 2 (n - 1), i.e. file-name order head to feet) of H x W: body 100 + 5 x
    column; with `enhance`, the box block (rows 5-8, columns 15-20) is 1000 on slices 2-5. Returns {sop: n}."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage
    d.mkdir(parents=True)
    sops = {}
    r0, r1, c0, c1, s0, s1 = BOX
    for k, n in enumerate(ORDER):
        sop = f"1.2.826.0.1.3680043.8.498.{tag}.{n}"
        sops[sop] = n
        px = np.zeros((H, W), np.uint16)
        px[2:18, 2:22] = 100 + 5 * np.arange(2, 22, dtype=np.uint16)
        if enhance and s0 <= n <= s1:
            px[r0 - 1:r1, c0 - 1:c1] = 1000
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = MRImageStorage, sop
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID, ds.SeriesInstanceUID, ds.Modality = MRImageStorage, sop, uid, "MR"
        ds.ImagePositionPatient, ds.ImageOrientationPatient = [-100.0, -90.0, z0 - 2.0 * (n - 1)], iop
        ds.PixelSpacing, ds.Rows, ds.Columns, ds.InstanceNumber = [0.7, 0.7], H, W, n
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.PixelData = px.tobytes()
        ds.save_as(d / f"{k + 1:08d}.dcm", enforce_file_format=True)
    return sops


def _pair(root, pid: str, iop, pre_z0: float = 60.0) -> dict:
    k = int(pid[-3:])
    uids = {"pre": f"9.{k}.1", "post_1": f"9.{k}.2"}
    dirs = {r: root / pid / u for r, u in uids.items()}
    sops = {"pre": _write_series(dirs["pre"], uids["pre"], iop, False, pre_z0, tag=f"{k}1"),
            "post_1": _write_series(dirs["post_1"], uids["post_1"], iop, True, tag=f"{k}2")}
    for d in dirs.values():
        (d / ".done").write_text("{}")
    return {"uids": uids, "dirs": {r: str(d) for r, d in dirs.items()}, "sops": sops}


def test_index_series_maps_sops_not_file_names(tmp_path):
    d = tmp_path / "s"
    sops = _write_series(d, "9.1.2", SIEMENS, True)
    ix = m.index_series(d, sops)
    assert sorted(ix["slices"]) == list(range(1, N + 1)) and ix["shape"] == (H, W) and ix["instance_mismatch"] == 0
    for k, n in enumerate(ORDER):
        assert ix["slices"][n]["file"] == f"{k + 1:08d}.dcm"
        assert ix["slices"][n]["ipp"][2] == 60.0 - 2.0 * (n - 1)
    shuffled = {sop: (n % N) + 1 for sop, n in sops.items()}           # mapping disagrees with InstanceNumber
    assert m.index_series(d, shuffled)["instance_mismatch"] == N
    assert m.index_series(d, dict(list(sops.items())[1:]))["error"] == "sop_not_in_mapping"
    assert m.index_series(d, {**sops, "1.2.extra": N + 1})["error"] == "incomplete_vs_mapping"


@pytest.mark.parametrize("iop, flips", [(GE, (True, True)), (SIEMENS, (False, False)), (MIRRORED, (True, False))])
def test_process_patient_end_to_end(tmp_path, iop, flips):
    job = {"patient": "Breast_MRI_001", "box": BOX, "params": PARAMS, "out_dir": str(tmp_path / "slices"),
           **_pair(tmp_path / "raw", "Breast_MRI_001", iop)}
    res, st = m.process_patient(job)
    x, y, w, h = m.flip_box(m.box_xywh(*BOX[:4]), (W, H), *flips)
    assert res["box"] == [x, y, w, h] and res["size"] == [W, H]
    assert [s["slice"] for s in res["slices"]] == [2, 4, 5]          # inside slices 2-5, chosen by slice number
    assert st["slice_pngs_written"] == 3 and st["windows_computed"] == 1
    assert st["slice_order:file_names_head_to_feet"] == 1
    for s in res["slices"]:
        img = np.asarray(Image.open(s["image"]))
        assert img.shape == (H, W)
        inside = img[int(y):int(y + h), int(x):int(x + w)]
        outside = img.copy()
        outside[int(y):int(y + h), int(x):int(x + w)] = 0
        assert inside.min() == 255 and outside.max() < 255             # the enhancing block is where the box is
        assert s["image"].endswith(f"_post_1{m.display_tag(*flips)}_{m.render_hash(PARAMS)}.png")
    res2, st2 = m.process_patient(job)                                 # cached: nothing is rendered again
    assert res2 == res and not st2.get("slice_pngs_written") and not st2.get("windows_computed")


def test_process_patient_subtraction_and_pair_checks(tmp_path):
    job = {"patient": "Breast_MRI_002", "box": BOX, "params": {**PARAMS, "image": "subtraction"},
           "out_dir": str(tmp_path / "slices"), **_pair(tmp_path / "raw", "Breast_MRI_002", GE)}
    res, st = m.process_patient(job)
    assert res["window"][0] == 0.0 and all("_subtraction_rot180_" in s["image"] for s in res["slices"])
    x, y, w, h = (int(v) for v in res["box"])
    img = np.asarray(Image.open(res["slices"][0]["image"])).copy()
    assert img[y:y + h, x:x + w].min() > 200                          # enhancement = 1000 - pre body (795-890)
    img[y:y + h, x:x + w] = 0
    assert img.max() == 0                                             # the unenhanced body cancels out
    bad = {"patient": "Breast_MRI_003", "box": BOX, "params": PARAMS, "out_dir": str(tmp_path / "slices"),
           **_pair(tmp_path / "raw", "Breast_MRI_003", GE, pre_z0=61.0)}
    assert m.process_patient(bad) == (None, {"skip:pre_post_slice_positions_differ": 1})
    outside = {**job, "box": (5, 8, 15, 25, 2, 5)}                     # column 25 > 24
    assert m.process_patient(outside)[1]["skip:box_outside_series"] == 1


# ---- both modes end to end ------------------------------------------------------------------------------------------
def _raw(tmp_path) -> tuple:
    raw = tmp_path / "duke_breast_mri"
    root = raw / "_fetch" / "tcia"
    p1, p2 = _pair(root, "Breast_MRI_001", GE), _pair(root, "Breast_MRI_002", SIEMENS)
    (raw / "_downloads").mkdir(parents=True)
    boxes = {f"Breast_MRI_00{k}": BOX for k in range(1, 6)}
    _xlsx(raw / "_downloads" / "boxes.xlsx", _boxes_sheet(boxes))
    _xlsx(raw / "_downloads" / "clinical.xlsx", _clinical_sheet({
        "Breast_MRI_001": (0, 0, 0, 0), "Breast_MRI_002": (3, "NC", 1, 0), "Breast_MRI_003": (2, 0, 0, 0),
        "Breast_MRI_004": (1, 0, 0, 0), "Breast_MRI_005": (0, 1, 0, 0)}))
    series = {}
    for pid, p in (("Breast_MRI_001", p1), ("Breast_MRI_002", p2)):
        for role in m.ROLES:
            by_n = sorted(p["sops"][role], key=p["sops"][role].get)
            series[p["uids"][role]] = (pid, role, by_n)
    _mapping_xlsx(raw / "_downloads" / "map.xlsx", _mapping_rows(series))
    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps({"series": [{"uid": p["uids"][r], "patient": pid, "role": r}
                                            for pid, p in (("Breast_MRI_001", p1), ("Breast_MRI_002", p2))
                                            for r in m.ROLES],
                                 "unmatched": [{"patient": "Breast_MRI_004"}]}))
    args = {"series_allowlist": str(allow), "mapping_table": "_downloads/map.xlsx", "boxes_table": "_downloads/boxes.xlsx",
            "clinical_table": "_downloads/clinical.xlsx", "exclude_patients": ["Breast_MRI_003"], "workers": 1,
            "edge_frac": 0.2, "window_slices": 4, "max_slices": 3}
    return raw, args


def _ctx(raw, entry_id: str, natives: list, args: dict) -> Context:
    entry = {"id": entry_id, "source": {"download_group": "duke_breast_mri"}, "split": {"use": ["train", "val"]},
             "labels": [{"native": n} for n in natives]}
    return Context(entry, raw, raw.parent / "work", args)


def test_iter_records_both_modes(tmp_path):
    raw, args = _raw(tmp_path)
    ctx = _ctx(raw, "duke_breast_mri_tumor", ["tumor"], {**args, "mode": "tumor", "single_lesion_only": True})
    recs = list(m.iter_records(ctx))
    assert {r["group"] for r in recs} == {"Breast_MRI_001"} and len(recs) == 3
    assert all(r["labels"] == ["tumor"] and r["box_labels"] == ["tumor"] and r["detection_ok"] for r in recs)
    assert all(r["boxes"] == [m.flip_box(m.box_xywh(*BOX[:4]), (W, H), True, True)] for r in recs)
    assert all(r["official_split"] == "train" and r["split"] in ("train", "holdout") for r in recs)
    assert recs[0]["relpath"].startswith("_fetch/tcia/Breast_MRI_001/9.1.2/")
    st = ctx.stats
    assert st["skip:excluded_patient"] == 1 and st["skip:not_single_lesion:multicentric_multifocal"] == 1
    assert st["skip:series_not_fetched_unmatched"] == 1 and st["skip:not_single_lesion:bilateral"] == 1
    mol_natives = list(LABEL_VALUES.values())
    ctx2 = _ctx(raw, "duke_breast_mri_molecular_subtype", mol_natives,
                {**args, "mode": "molecular_subtype", "label_values": LABEL_VALUES})
    recs2 = list(m.iter_records(ctx2))
    assert Counter((r["group"], r["labels"][0]) for r in recs2) == {("Breast_MRI_001", "luminal-like"): 3,
                                                                    ("Breast_MRI_002", "trip neg"): 3}
    assert all(not r["boxes"] and r["tumor_box"] for r in recs2)
    assert ctx2.stats["skip:bilateral"] == 1 and ctx2.stats["skip:excluded_patient"] == 1
    same = {r["relpath"]: (r["image"], r["split"]) for r in recs}               # shared PNGs and holdout side
    assert all(same[r["relpath"]] == (r["image"], r["split"]) for r in recs2 if r["relpath"] in same)
    wrong = {**LABEL_VALUES, "3": "triple negative"}
    ctx3 = _ctx(raw, "x", list(wrong.values()), {**args, "mode": "molecular_subtype", "label_values": wrong})
    with pytest.raises(AdapterError):                                          # legend check
        list(m.iter_records(ctx3))
    with pytest.raises(AdapterError):
        list(m.iter_records(_ctx(raw, "x", ["tumor"], {**args, "mode": "nodule"})))
