"""MoNuSeg 2018 adapter: archive listing guard, XML parsing, the unannotated-blob filter for count windows, the shared TCGA
test-patient skip (decided before any member is read), undocumented slides, records end to end and the registry entry."""
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import monuseg as m
from data_engine.adapters.custom.monusac2020 import prepare_nuclei

ROOT = m.ROOT
DOC, UNDOC, TEST = "TCGA-AA-0001-01Z-00-DX1", "TCGA-BB-0002-01A-01-TS1", "TCGA-CC-0003-01Z-00-DX1"


def _listing(stems=(DOC, UNDOC, TEST), extra=()):
    names = [f"{ROOT}/", f"{ROOT}/.DS_Store", f"{ROOT}/Annotations/", f"{ROOT}/Tissue Images/", "__MACOSX/",
             f"__MACOSX/{ROOT}/._.DS_Store"]
    for s in stems:
        names += [f"{ROOT}/Annotations/{s}.xml", f"{ROOT}/Tissue Images/{s}.tif",
                  f"__MACOSX/{ROOT}/Tissue Images/._{s}.tif"]
    return names + list(extra)


def test_check_listing_accepts_the_training_layout():
    assert m.check_listing(_listing(), ROOT, {"images": 3}) == sorted([DOC, UNDOC, TEST])


@pytest.mark.parametrize("extra", [
    [f"{ROOT}/Tissue Images/TCGA-DD-0004-01Z-00-DX1_test.tif"],    # names test material
    ["MoNuSegTestData/TCGA-DD-0004-01Z-00-DX1.tif"],               # outside the root
    [f"{ROOT}/Tissue Images/TCGA-DD-0004-01Z-00-DX1.tif"],         # unpaired image
    [f"{ROOT}/Annotations/notes.txt"],                             # unexpected file
    [f"{ROOT}/Tissue Images/TCGA-DD-0004.tif", f"{ROOT}/Annotations/TCGA-DD-0004.xml"],   # not a slide name
])
def test_check_listing_refuses_anything_else(extra):
    with pytest.raises(AdapterError):
        m.check_listing(_listing(extra=extra), ROOT)


def test_check_listing_enforces_the_expected_count():
    with pytest.raises(AdapterError, match="images"):
        m.check_listing(_listing(), ROOT, {"images": 37})


def _xml(polys, attrs=("Description",), neg=(), empty_layer=False, mpp="0.252000") -> bytes:
    a = "".join(f'<Attribute Name="{n}" Id="0" Value=""/>' for n in attrs)
    regs = "".join(f'<Region Id="{i + 1}" Type="0" NegativeROA="{1 if i in neg else 0}"><Attributes/><Vertices>'
                   + "".join(f'<Vertex X="{x}" Y="{y}"/>' for x, y in p) + "</Vertices></Region>"
                   for i, p in enumerate(polys))
    layer2 = '<Annotation Id="2"><Attributes><Attribute Name="Description" Id="0" Value=""/></Attributes><Regions/></Annotation>' \
        if empty_layer else ""
    mpp_attr = f' MicronsPerPixel="{mpp}"' if mpp else ""
    return (f'<Annotations{mpp_attr}><Annotation Id="1" Name=""><Attributes>{a}</Attributes><Regions>{regs}</Regions>'
            f"</Annotation>{layer2}</Annotations>").encode()


def _square(x, y, s):
    return [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]


def test_parse_regions():
    st = Counter()
    regions, mpp = m.parse_regions(_xml([_square(1, 1, 8), _square(20, 20, 8)], neg={1}, empty_layer=True), st)
    assert mpp == "0.252000" and st["empty_annotation_layer"] == 1
    assert [(lab, neg) for lab, _, neg in regions] == [("nucleus", False), ("nucleus", True)]
    assert regions[0][1].shape == (4, 2)
    regions, mpp = m.parse_regions(_xml([_square(1, 1, 8)], attrs=(), mpp=None))      # undocumented slides: no attribute
    assert len(regions) == 1 and mpp is None
    with pytest.raises(AdapterError, match="attributes"):
        m.parse_regions(_xml([_square(1, 1, 8)], attrs=("Epithelial",)))


def _tissue(size=300, dark=(), pale=180):
    """Pale pink background with dark purple discs (nucleus-like, high hematoxylin optical density)."""
    im = Image.new("RGB", (size, size), (235, 200, 215))
    d = ImageDraw.Draw(im)
    for x, y, r in dark:
        d.ellipse([x - r, y - r, x + r, y + r], fill=(70, 40, 110))
    return im


def test_unannotated_blobs_and_window_filter():
    annotated = [(60, 60, 10), (120, 60, 10), (60, 120, 10)]
    rgb = np.asarray(_tissue(dark=annotated + [(220, 220, 10)]))
    regions = [("nucleus", np.array([(x + 10 * np.cos(t), y + 10 * np.sin(t)) for t in np.linspace(0, 6.2, 24)]), False)
               for x, y, _ in annotated]
    nuclei = prepare_nuclei(regions, 300, 300, 16, 0.8, Counter(), 1.5)
    blobs = m.unannotated_blobs(rgb, nuclei)
    assert len(blobs) == 1
    x0, y0, x1, y1 = blobs[0]
    assert 205 <= x0 <= 212 and 228 <= x1 <= 235 and 205 <= y0 <= 212
    wins = [(0, 0, 150, 150), (150, 150, 150, 150), (200, 0, 100, 100), (215, 200, 60, 60)]
    assert m.free_of(wins, blobs) == [(0, 0, 150, 150), (200, 0, 100, 100)]


def _make_zip(path: Path, size=300):
    path.parent.mkdir(parents=True, exist_ok=True)
    centres = [(40 + 45 * i, 40 + 45 * j) for i in range(5) for j in range(5)]
    polys = [[(x + 9 * np.cos(t), y + 9 * np.sin(t)) for t in np.linspace(0, 6.2, 20)] for x, y in centres]
    with zipfile.ZipFile(path, "w") as z:
        for name in _listing():
            if name.endswith("/"):
                z.writestr(name, b"")
            elif name.endswith(".DS_Store") or "/._" in name:
                z.writestr(name, b"\x00\x05\x16\x07")
        for stem in (DOC, UNDOC):
            buf = io.BytesIO()
            _tissue(size, dark=[(x, y, 9) for x, y in centres]).save(buf, format="TIFF", compression="tiff_lzw")
            z.writestr(f"{ROOT}/Tissue Images/{stem}.tif", buf.getvalue())
            z.writestr(f"{ROOT}/Annotations/{stem}.xml", _xml(polys))
        z.writestr(f"{ROOT}/Tissue Images/{TEST}.tif", b"not a tiff: must never be opened")
        z.writestr(f"{ROOT}/Annotations/{TEST}.xml", b"<not xml")


def entry(lists: Path, **args) -> dict:
    data = json.dumps({"patients": ["TCGA-CC-0003"], "extra_patients": ["TCGA-ZZ-9999"],
                       "universe": {"x": ["TCGA-AA-0001"]}}).encode()
    (lists / "tcga_test_patients.json").write_bytes(data)
    a = {"archive": "_fetch/gdrive/MoNuSeg 2018 Training Data.zip", "root": ROOT, "archive_check": {"images": 3},
         "label": "nucleus", "organ_info": {DOC: ["Breast", "Breast invasive carcinoma"]}, "undocumented_split": "val",
         "test_patients": "tcga_test_patients.json", "test_patients_sha256": hashlib.sha256(data).hexdigest(),
         "min_area": 16, "min_width": 1.5, "dup_frac": 0.8, "mask_tile": 512,
         "count_windows": {"sizes": [64, 96], "stride": 8, "in_frac": 0.7, "out_frac": 0.2, "max_count": 10,
                           "max_per_image": 4, "max_iou": 0.3, "margin": 4, "max_tries": 400},
         "jpeg_quality": 95, "holdout_namespace": "tcga", "holdout_frac": 0.08}
    a.update(args)
    return {"id": "monuseg_nuclei", "adapter": "custom", "adapter_args": a, "source": {"download_group": "monuseg"},
            "split": {"official": {"train": "x"}, "use": ["train"]}, "labels": [{"native": "nucleus"}]}


def test_records_end_to_end(tmp_path, monkeypatch):
    lists = tmp_path / "lists"
    lists.mkdir()
    monkeypatch.setattr(m, "LIST_DIR", lists)
    raw = tmp_path / "raw"
    _make_zip(raw / "_fetch/gdrive/MoNuSeg 2018 Training Data.zip")
    st = Counter()
    recs = list(iter_dataset(entry(lists), raw, tmp_path / "w", st, source="raw"))
    assert st["skip:tcga_test_patient:TCGA-CC-0003"] == 1 and st["skipped_split:val"] == 1 and st["slides"] == 1
    assert {r["group"] for r in recs} == {"TCGA-AA-0001"} and all(r["official_split"] == "train" for r in recs)
    side = Context({"id": "tcga"}, raw, raw, {"holdout_frac": 0.08}).assign("TCGA-AA-0001")
    assert all(r["split"] == side for r in recs)
    masks = [r for r in recs if r["record_kind"] == "mask"]
    counts = [r for r in recs if r["record_kind"] == "count"]
    assert len(masks) == 1 and masks[0]["size"] == [300, 300] and masks[0]["mask_values"] == {"1": "nucleus"}
    lm = np.asarray(Image.open(masks[0]["mask"]))
    assert lm[40, 40] == 1 and lm[0, 0] == 0
    assert counts and all(1 <= r["count"] == len(r["boxes"]) <= 10 and set(r["box_labels"]) == {"nucleus"} for r in counts)
    assert all(r["organ"] == "Breast" and r["mpp"] == 0.252 for r in recs)
    crop = Image.open(counts[0]["image"])
    assert list(crop.size) == counts[0]["size"]


@pytest.mark.parametrize("breakage", ["sha", "namespace", "organ_slide"])
def test_guards(tmp_path, monkeypatch, breakage):
    lists = tmp_path / "lists"
    lists.mkdir()
    monkeypatch.setattr(m, "LIST_DIR", lists)
    raw = tmp_path / "raw"
    _make_zip(raw / "_fetch/gdrive/MoNuSeg 2018 Training Data.zip")
    e = entry(lists)
    if breakage == "sha":
        e["adapter_args"]["test_patients_sha256"] = "0" * 64
    elif breakage == "namespace":
        e["adapter_args"]["holdout_namespace"] = None
    elif breakage == "organ_slide":
        e["adapter_args"]["organ_info"]["TCGA-DD-0004-01Z-00-DX1"] = ["Liver", "x"]
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "monuseg_nuclei.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "monuseg"
    assert [lab["native"] for lab in e["labels"]] == [a["label"]] == ["nucleus"]
    assert len(a["organ_info"]) == 30 and all(m.SLIDE_RE.fullmatch(s) for s in a["organ_info"])
    assert Counter(v[0] for v in a["organ_info"].values()) == {"Breast": 6, "Kidney": 6, "Liver": 6, "Prostate": 6,
                                                               "Bladder": 2, "Colon": 2, "Stomach": 2}   # Kumar 2020 Table II
    lst = Path(m.LIST_DIR) / a["test_patients"]
    assert hashlib.sha256(lst.read_bytes()).hexdigest() == a["test_patients_sha256"]
    assert a["holdout_namespace"] == "tcga" and a["holdout_frac"] == 0.08 and a["archive_check"] == {"images": 37}
    assert a["undocumented_split"] not in e["split"]["use"] and e["split"]["use"] == ["train"]
    assert [t["type"] for t in e["tasks"]] == ["grounded_mask", "detection", "counting"]
    assert a["count_windows"]["max_count"] <= 10 and not str(a["status"]).startswith("PROPOSED")
