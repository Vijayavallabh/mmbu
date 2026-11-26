"""CAMELYON16 adapter (data_engine/adapters/custom/camelyon16.py) on the synthetic level files, masks and XMLs of the
camelyon17 tests: roles from names, the test-material and role guards, detection only on exhaustive slides, the pcam
group strings (tumor_111 = PCam normal_086) and holdout namespace, and the registry / fetch_config consistency."""
import hashlib
from collections import Counter
from pathlib import Path

import pytest
import yaml

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom import camelyon16 as m
from tests.test_camelyon17_adapter import ARGS as A17, HOLE, TUMOR, _write_mask, _write_slide, _xml

ARGS = {**{k: v for k, v in A17.items() if k not in ("stages_table", "label_values", "group_from")},
        "label_values": {"Tumor": "Tumor", "normal": "normal"}, "group_from": r"re:(?P<g>(?:normal|tumor)_\d{3})",
        "group_prefix": "camelyon16_train_", "group_aliases": {"tumor_111": "normal_086"}, "holdout_namespace": "pcam",
        "non_exhaustive": [], "expected_slides": {"annotated": 1, "negative": 1}}
ENTRY = {"id": "camelyon16_tumor", "source": {"download_group": "camelyon16"}, "split": {"use": ["train"]},
         "labels": [{"native": "Tumor"}, {"native": "normal"}]}


def _dataset(tmp_path, tumor="tumor_001", normal="normal_002") -> Path:
    raw = tmp_path / "camelyon16"
    _write_slide(raw, tumor)
    _write_mask(raw, tumor)
    (raw / "_fetch" / "s3" / f"{tumor}.xml").write_text(_xml([("Tumor", TUMOR), ("Exclusion", HOLE)]))
    _write_slide(raw, normal, tumor=False)
    _write_mask(raw, normal, tumor=False)
    return raw


def _run(raw: Path, **over):
    stats = Counter()
    ctx = Context(ENTRY, raw, raw.parent / "work", {**ARGS, **over}, stats)
    return list(m.iter_records(ctx)), stats


def test_scanner_and_mpp_from_the_converter_xml():
    desc = ('<DataObject><Attribute Name="DICOM_MANUFACTURER" Group="0x0008" PMSVR="IString">3D Histech</Attribute>'
            '<Attribute Name="DICOM_PIXEL_SPACING" PMSVR="IDoubleArray">&quot;0.000243094&quot; &quot;0.000243094&quot;</Attribute>'
            '<Attribute Name="DICOM_PIXEL_SPACING" PMSVR="IDoubleArray">&quot;0.000243902&quot; &quot;0.000243902&quot;</Attribute>'
            '<Attribute Name="PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS" PMSVR="IUInt32">97792</Attribute>'
            '<Attribute Name="DICOM_PIXEL_SPACING" PMSVR="IDoubleArray">&quot;0.000487805&quot; &quot;0.000487805&quot;</Attribute>'
            '<Attribute Name="PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS" PMSVR="IUInt32">49152</Attribute></DataObject>')
    scanner, mpp = m.scanner_and_mpp({"level0": [97792, 221184], "level0_resolution": {}, "level0_description": desc})
    assert scanner == "3D Histech" and mpp == pytest.approx(0.243902)
    assert m.scanner_and_mpp({"level0": [10, 10], "level0_resolution": {"x_resolution": 40000.0, "resolution_unit": 3}}) == (None, 0.25)
    assert m.centre("normal_100") == "RUMC" and m.centre("normal_101") == "UMCU" and m.centre("tumor_071") == "UMCU"
    assert m.centre("tumor_111") == "RUMC"


def test_records_groups_and_pcam_side(tmp_path):
    recs, st = _run(_dataset(tmp_path))
    kinds = Counter(r["kind"] for r in recs)
    assert kinds["tumor"] and kinds["mask"] and kinds["detection"] and kinds["negative"]
    assert {r["official_split"] for r in recs} == {"train"}
    assert {r["group"] for r in recs} == {"camelyon16_train_tumor_001", "camelyon16_train_normal_002"}
    side = Context({"id": "pcam"}, Path("/x"), Path("/x"), {}).assign
    assert all(r["split"] == side(r["group"]) for r in recs)
    assert {r["labels"][0] for r in recs if r["kind"] == "negative"} == {"normal"}
    assert all(r["annotation"] == "exhaustive" and "stage" not in r for r in recs if r["slide"] == "tumor_001")
    assert all(r["centre"] == "RUMC" for r in recs) and st["slides:annotated"] == 1 and st["slides:negative"] == 1


def test_non_exhaustive_slides_give_no_detection(tmp_path):
    recs, _ = _run(_dataset(tmp_path), non_exhaustive=["tumor_001"])
    kinds = Counter(r["kind"] for r in recs)
    assert kinds["tumor"] and kinds["mask"] and not kinds["detection"]
    assert {r["annotation"] for r in recs if r["slide"] == "tumor_001"} == {"non_exhaustive"}


def test_tumor_111_keeps_its_pcam_name(tmp_path):
    recs, _ = _run(_dataset(tmp_path, tumor="tumor_111", normal="normal_101"))
    assert {r["group"] for r in recs if r["slide"] == "tumor_111"} == {"camelyon16_train_normal_086"}
    assert {r["centre"] for r in recs if r["slide"] == "normal_101"} == {"UMCU"}


@pytest.mark.parametrize("breakage", ["test_file", "normal_xml", "tumor_no_xml", "count", "unknown_non_exhaustive"])
def test_guards(tmp_path, breakage):
    raw = _dataset(tmp_path)
    over = {}
    if breakage == "test_file":
        (raw / "_fetch" / "s3" / "test_001.xml").write_text("<x/>")
    elif breakage == "normal_xml":
        (raw / "_fetch" / "s3" / "normal_002.xml").write_text(_xml([("Tumor", TUMOR)]))
    elif breakage == "tumor_no_xml":
        (raw / "_fetch" / "s3" / "tumor_001.xml").unlink()
    elif breakage == "count":
        over = {"expected_slides": {"annotated": 2, "negative": 1}}
    else:
        over = {"non_exhaustive": ["tumor_099"]}
    with pytest.raises(AdapterError):
        _run(raw, **over)


def test_registry_and_fetch_config_agree():
    from data_engine.fetchers import CONFIG
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "camelyon16_tumor.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "camelyon16"
    assert set(a["label_values"].values()) == {lab["native"] for lab in e["labels"]}
    assert a["holdout_namespace"] == "pcam" and a["group_prefix"] == "camelyon16_train_"
    assert a["group_aliases"] == {"tumor_111": "normal_086"} and len(a["non_exhaustive"]) == 20
    assert a["expected_slides"] == {"annotated": 111, "negative": 50} and e["split"]["use"] == ["train"]
    # the 50 normal slides of fetch_config = the first 31 of normal_001-100 and 19 of normal_101-160 in sha1 order
    cfg = yaml.safe_load(CONFIG.read_text())["camelyon16"]["s3"]
    normals = [f"normal_{n:03d}" for n in range(1, 161) if n != 86]
    h = lambda s: hashlib.sha1(f"camelyon16::{s}".encode()).hexdigest()          # noqa: E731
    want = sorted(sorted([s for s in normals if int(s[-3:]) <= 100], key=h)[:31] +
                  sorted([s for s in normals if int(s[-3:]) > 100], key=h)[:19])
    assert sorted(p.rstrip("*") for p in cfg["include"] if p.startswith("normal_")) == want
    assert "tumor_*" in cfg["include"] and cfg["exclude"] == ["test_*"] and cfg["tiff_levels"]["prefix"] == "CAMELYON16/images/"
    ctx = Context(e, Path("/x"), Path("/x"), a)
    assert ctx.group("_fetch/s3/tumor_111.levels.tif") == "tumor_111"
