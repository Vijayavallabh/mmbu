"""Vestibular-Schwannoma-SEG: the split/fetch-list builder (test patients never listed), the TCIA fetcher's workers
setting, contour rasterisation (drawn on the slice planes vs copied between them), the split guard (a test patient's files
are never opened, validation patients tagged official_split 'val') and the registry entry."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from data_engine import fetchers as F
from data_engine.adapters.core import iter_dataset
from data_engine.adapters.custom import vestibular_schwannoma_seg as m
from data_engine.fetch_lists import vestibular_schwannoma_seg_series as S
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "vestibular_schwannoma_seg.yaml").read_text())
LIST = json.loads((m.LISTS / "vestibular_schwannoma_seg_series.json").read_text())


# ---- fetch lists ----------------------------------------------------------------------------------------------------
def test_split_ids_and_builder_exclude_test_patients():
    split = S.parse_split("vs_gk_1,training\nvs_gk_7,validation\nvs_gk_12,test\n")
    assert split == {"VS-SEG-001": "train", "VS-SEG-007": "val", "VS-SEG-012": "test"}
    rows = [{"PatientID": p, "SeriesInstanceUID": f"{p}.{mod}.{d}", "Modality": mod, "SeriesDescription": d,
             "FileSize": "10"}
            for p in split for mod, d in (("MR", "t1_fl3d_tra_gk_v1"), ("MR", "t2_ci3d_tra_1.5mm"), ("RTSTRUCT", None),
                                          ("RTDOSE", None), ("RTPLAN", None))]
    names = [f"{kind}/vs_gk_{n}_t{t}/{f}" for n in (1, 7, 12) for t in (1, 2)
             for kind, f in (("contours", "contours.json"), ("registration_matrices", "x.tfm"))]
    series, members = S.build(rows, split, {"zip": names})
    assert {s["patient"] for s in series["series"]} == {"VS-SEG-001", "VS-SEG-007"}
    assert {s["role"] for s in series["series"]} == {"cet1", "hrt2", "rtstruct"}
    assert series["test_patients"] == ["VS-SEG-012"] and series["patients"] == {"VS-SEG-001": "train", "VS-SEG-007": "val"}
    assert members["n_members"] == 8 and not any("vs_gk_12_" in n for n in members["members"])
    with pytest.raises(ValueError, match="differ"):
        S.build(rows[:-5], split, {"zip": names})                        # a CSV patient missing from the collection
    with pytest.raises(ValueError, match="unexpected case ID"):
        S.parse_split("VS-SEG-001,training\n")


def test_shipped_lists_hold_no_test_patient():
    test = set(LIST["test_patients"])
    assert len(test) == 46 and len(LIST["patients"]) == 196
    assert sorted(set(LIST["patients"].values())) == ["train", "val"]
    assert not {s["patient"] for s in LIST["series"]} & test
    members = json.loads((m.LISTS / "vestibular_schwannoma_seg_members.json").read_text())["members"]
    assert not {f"VS-SEG-{int(n.split('/')[1].split('_')[2]):03d}" for n in members} & test


def test_run_fetcher_passes_tcia_workers(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(F, "load_config", lambda: {"g": {"tcia": {"collection": "C", "workers": 4}}, "h": {}})
    monkeypatch.setattr(F, "tcia_fetch", lambda *a, **k: seen.setdefault("k", k) and [])
    F.run_fetcher("tcia", "https://x/m.tcia", "g", tmp_path, 1.0)
    assert seen.pop("k")["workers"] == 4
    F.run_fetcher("tcia", "https://x/m.tcia", "h", tmp_path, 1.0)
    assert seen["k"]["workers"] == 6                                   # default unchanged


# ---- rasterisation --------------------------------------------------------------------------------------------------
def _geo(nz=6, dz=1.5, ps=0.5):
    return {"pos": np.arange(nz) * dz, "normal": np.array([0.0, 0.0, 1.0]), "ipp": [[0.0, 0.0, k * dz] for k in range(nz)],
            "iop": [1, 0, 0, 0, 1, 0], "row_sp": ps, "col_sp": ps}


def _square(z, x0=2.0, x1=6.0):
    return [[x0, x0, z], [x1, x0, z], [x1, x1, z], [x0, x1, z]]


def test_drawn_contours_fill_their_own_slices():
    masks, how = m.structure_masks([_square(1.5), _square(3.0)], _geo(), (20, 20), 0.15, 0.5)
    assert how == "drawn" and sorted(masks) == [1, 2]
    assert masks[1][4:12, 4:12].all() and masks[1].sum() == 8 * 8         # pixel centres 4..11 inside (2 mm .. 6 mm)


def test_copied_contours_are_interpolated_between_planes():
    regions = [_square(1.5 + 0.6), _square(3.0 + 0.6, 2.0, 8.0)]          # planes at 2.1 and 3.6 mm, between slices
    masks, how = m.structure_masks(regions, _geo(), (24, 24), 0.15, 0.5)
    # slice 1 (1.5 mm) is within half a plane step before the first plane: end cap; slice 2 (3.0 mm) blends the planes
    # at f = 0.6; slice 3 (4.5 mm) is more than half a step beyond the last plane: empty
    assert how == "copied" and sorted(masks) == [1, 2]
    a1, a2 = int(masks[1].sum()), int(masks[2].sum())
    assert a1 == 64 and 64 < a2 < 12 * 12 and masks[2][4:12, 4:12].all()
    assert m.structure_masks([[[0, 0, 0], [5, 0, 0], [5, 5, 2]]], _geo(), (20, 20), 0.15, 0.5) == (None, "not_planar")


# ---- adapter on a synthetic patient set -----------------------------------------------------------------------------
def _write_series(sdir: Path, uid: str, desc: str, nz: int, dz: float, vol: np.ndarray):
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    sdir.mkdir(parents=True)
    for k in range(nz):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.SeriesInstanceUID, ds.SeriesDescription = "MR", uid, desc
        ds.ImagePositionPatient, ds.ImageOrientationPatient, ds.PixelSpacing = [0, 0, k * dz], [1, 0, 0, 0, 1, 0], [0.5, 0.5]
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 24, 24, 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.PixelData = vol[k].astype(np.int16).tobytes()
        pydicom.dcmwrite(sdir / f"{k:04d}.dcm", ds, enforce_file_format=True)
    (sdir / ".done").write_text(json.dumps({"PatientID": sdir.parent.name, "SeriesDescription": desc, "Modality": "MR"}))


def _patient(raw: Path, pid: str, n: int, tumour_name="TV"):
    rng = np.random.default_rng(n)
    for seq, desc, dz, off in (("t1", "t1_fl3d_tra_gk_v1", 1.5, 0.0), ("t2", "t2_ci3d_tra_1.5mm", 1.5, 0.6)):
        uid = f"1.2.3.{n}.{seq[-1]}"
        _write_series(raw / "_fetch/tcia" / pid / uid, uid, desc, 8, 1.5, rng.integers(0, 400, (8, 24, 24)))
        drawn = seq == "t1"
        tv = [_square((k + (0 if drawn else off / 1.5)) * 1.5, 2.0, 7.0) for k in (2, 3, 4)]
        coch = [_square(k * 1.5 + (0 if not drawn else 0.6), 8.5, 10.5) for k in (3, 4)]
        structs = [{"PatientID": pid, "MR_SeriesInstanceUID": uid, "structure_name": tumour_name, "LPS_contour_points": tv,
                    "original_contour_created_on_image_name": "MR T1", "reference_geometry_image_name": f"MR {seq}"},
                   {"PatientID": pid, "MR_SeriesInstanceUID": uid, "structure_name": "Cochlea", "LPS_contour_points": coch,
                    "original_contour_created_on_image_name": "MR T2", "reference_geometry_image_name": f"MR {seq}"},
                   {"PatientID": pid, "MR_SeriesInstanceUID": uid, "structure_name": "Vol 2y", "LPS_contour_points": tv,
                    "original_contour_created_on_image_name": "T1+", "reference_geometry_image_name": f"MR {seq}"}]
        d = raw / "contours" / f"vs_gk_{n}_{seq}"
        d.mkdir(parents=True)
        (d / "contours.json").write_text(json.dumps(structs))


def test_adapter_split_guard_labels_and_sources(tmp_path):
    raw = tmp_path / "raw"
    train = next(p for p, s in LIST["patients"].items() if s == "train")
    val = next(p for p, s in LIST["patients"].items() if s == "val")
    test = LIST["test_patients"][0]
    _patient(raw, train, int(train[-3:]))
    _patient(raw, val, int(val[-3:]), tumour_name="AN")
    (raw / "_fetch/tcia" / test / "1.9").mkdir(parents=True)          # a test patient's folder: never opened
    (raw / "_fetch/tcia" / test / "1.9" / ".done").write_text("not json: reading it would fail")
    e = copy.deepcopy(E)
    e["adapter_args"].update(workers=1, min_px=4, min_area=4, box_min_area=4)
    st = Counter()
    recs = list(iter_dataset(e, raw, tmp_path / "w", st, source="raw"))
    assert st["skipped_split:test"] == 1 and st["structure_ignored:Vol 2y"] == 4
    assert {r["official_split"] for r in recs if r["group"] == val} == {"val"}
    assert {r["official_split"] for r in recs if r["group"] == train} == {"train"}
    assert {r["sequence"] for r in recs} == {"ceT1", "hrT2"} and {r["group"] for r in recs} == {train, val}
    for r in recs:
        assert set(r["labels"]) <= {"TV", "cochlea"} and r["labels"] == r["mask_labels"]
        assert r["detection_ok"] == (r["box_labels"] == ["TV"] and r["labels"] == ["TV"])
        src = r["structure_source"]
        if r["sequence"] == "ceT1":
            assert src.get("TV", "drawn") == "drawn" and src.get("cochlea", "copied") == "copied"
        else:
            assert src.get("TV", "copied") == "copied" and src.get("cochlea", "drawn") == "drawn"
    assert st["structure_drawn:TV:ceT1"] == 2 and st["structure_copied:TV:hrT2"] == 2


def test_registry_entry_agrees_with_the_module():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "vestibular_schwannoma_seg"
    natives = {lab["native"] for lab in E["labels"]}
    assert set(a["structures"].values()) == natives == set(a["mask_values"].values())
    assert E["split"]["use"] == ["train", "val"] and int(a["workers"]) <= m.MAX_WORKERS
