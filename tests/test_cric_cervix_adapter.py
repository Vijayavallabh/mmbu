"""CRIC Cervix adapter: the registry entry agrees with the module, a tiny synthetic release (CSV + JSON + catalogue +
PNGs) gives the expected boxes, crops, groups and holdout, and every table check raises on a changed copy. While the
raw download is on disk, the real table is also checked (counts, duplicates, slide codes)."""
import copy
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, get_adapter, iter_dataset
from data_engine.adapters.custom import cric_cervix as m
from data_engine.download import raw_dir

ENTRY = yaml.safe_load((Path(__file__).resolve().parents[1] /
                        "data_engine/registry/datasets/cric_cervix_cells.yaml").read_text())
NILM = "Negative for intraepithelial lesion"
NATIVES = {lab["native"] for lab in ENTRY["labels"]}
DATA_KEYS = ("expected_counts", "slide_groups", "image_size", "point_box", "crop_size", "annotated_width")
NAMES = {1: "a" * 32 + ".png", 2: "b" * 32 + ".png", 3: "c" * 32 + ".png"}
CELLS = [  # image_id, cell_id, class, nucleus_x, nucleus_y (1-based px of a 300 x 200 toy field)
    (1, 1, NILM, 51, 51), (1, 2, "HSIL", 61, 61),        # 10 px apart: inside each other's 40-px box -> both impure
    (1, 3, "LSIL", 201, 101), (1, 4, "LSIL", 201, 101),   # one mark entered twice -> one cell
    (2, 5, "SCC", 150, 100), (2, 6, "SCC", 160, 100),     # same class: both boxes kept, crops overlap
    (3, 7, "ASC-US", 10, 190),                            # corner: box clipped, crop shifted inward
]


def test_registry_entry_matches_the_module():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "cric_cervix"
    assert get_adapter("custom", a, ENTRY) is m.iter_records
    assert set(a["label_values"].values()) == NATIVES and set(a["label_values"]) == NATIVES       # identity map
    assert set(a["expected_counts"]) == NATIVES and sum(a["expected_counts"].values()) == 11_534  # paper Table 2
    slides = m.slide_of_image(a["slide_groups"])
    assert sorted(slides) == list(range(1, 401)) and len(set(slides.values())) == 98
    assert all(s == m.norm_slide(s) for s in a["slide_groups"])
    assert a["expected_header"] == m.HEADER and a["image_size"] == [1376, 1020]
    assert a["crop_size"] <= a["annotated_width"] == 1280 <= a["image_size"][0]
    assert a["holdout_namespace"] == ENTRY["source"]["download_group"] and a["group_from"] == "col:slide_id"
    pngs = [r["filename"] for r in ENTRY["source"]["download"] if r["filename"].endswith(".png")]
    assert len(pngs) == len(set(pngs)) == 400 and all(m.NAME.match(p) for p in pngs)


def test_expand_ids_and_slide_groups():
    assert m.expand_ids("8-9,375") == [8, 9, 375] and m.expand_ids("1") == [1] and m.expand_ids(" 5, 10") == [5, 10]
    for bad in ("9-8", "a", "1-", "1--3", ""):
        with pytest.raises(AdapterError, match="bad image id range"):
            m.expand_ids(bad)
    assert m.slide_of_image({"775": "5,10", "IAG": "398-400"}) == {5: "775", 10: "775", 398: "IAG", 399: "IAG",
                                                                    400: "IAG"}
    with pytest.raises(AdapterError, match="listed under slide codes"):
        m.slide_of_image({"1": "1-3", "2": "3"})
    assert m.norm_slide("3625 ") == "3625" and m.norm_slide(" i ag\t") == "IAG" and m.norm_slide(10) == "10"


def test_geometry_helpers():
    assert m.square(500, 500, 90, 1376, 1020) == [455.0, 455.0, 90.0, 90.0]
    assert m.square(20, 1010, 90, 1376, 1020) == [0.0, 965.0, 65.0, 55.0]
    assert m.crop_window(500.4, 500.6, 256, 1376, 1020) == (372, 373)
    assert m.crop_window(1370, 1015, 256, 1376, 1020) == (1120, 764)          # shifted inward, never padded
    assert m.crop_window(10, 10, 256, 200, 1020) is None
    assert m.iou((0, 0), (0, 0), 256) == 1.0 and m.iou((0, 0), (256, 0), 256) == 0.0
    assert m.iou((0, 0), (128, 0), 256) == pytest.approx(1 / 3)


def test_purity_counts_only_other_classes_centred_inside():
    cells = [m.Cell(100, 100, "LSIL", 1), m.Cell(130, 100, "LSIL", 2), m.Cell(160, 160, "HSIL", 3)]
    assert m.pure(0, cells, 50, 50, 100, 100)          # the other LSIL inside, HSIL at 160 just outside [50, 150)
    assert not m.pure(0, cells, 50, 50, 111, 111)      # HSIL centre inside
    assert m.pure(2, cells, 155, 155, 10, 10)


def test_select_crops_rare_first_quota_and_overlap():
    cells = [m.Cell(100 + 300 * i, 100, NILM, i) for i in range(3)] + [
        m.Cell(100, 850, NILM, 3), m.Cell(160, 900, "ASC-US", 4),      # in each other's window: both impure
        m.Cell(700, 700, "ASC-US", 5), m.Cell(730, 700, "ASC-US", 6)]  # windows overlap by IoU 0.79
    rank = {"ASC-US": 0, NILM: 1}
    st = Counter()
    picks = m.select_crops("f" * 32, cells, 1376, 1020, 256, 2, 0.25, rank, st)
    chosen = [i for i, _ in picks]
    assert cells[chosen[0]].label == "ASC-US" and chosen[0] in (5, 6)  # the rarer class goes first
    assert st["skip:crop_impure"] == 2 and st["skip:crop_overlap"] == 1 and st["skip:crop_quota"] == 1
    assert Counter(cells[i].label for i in chosen) == {"ASC-US": 1, NILM: 2} and set(chosen[1:]) < {0, 1, 2}
    assert picks == m.select_crops("f" * 32, cells, 1376, 1020, 256, 2, 0.25, rank)              # deterministic


def test_select_crops_skips_windows_reaching_the_unannotated_band():
    cells = [m.Cell(1100, 500, NILM, 1), m.Cell(1250, 300, "LSIL", 2), m.Cell(1150, 800, "LSIL", 3)]
    rank = {"LSIL": 0, NILM: 1}
    st = Counter()
    # windows: x0 972 (ends 1228), x0 1120 (shifted in at the image border, ends 1376 > 1280), x0 1022 (ends 1278)
    picks = m.select_crops("f" * 32, cells, 1376, 1020, 256, 3, 0.25, rank, st, annotated_width=1280)
    assert sorted(i for i, _ in picks) == [0, 2] and st["skip:crop_unannotated_band"] == 1
    assert len(m.select_crops("f" * 32, cells, 1376, 1020, 256, 3, 0.25, rank)) == 3            # no limit without it


def _write(raw: Path, cells=CELLS, json_cells=None, catalogue=None, header=None, sizes=None) -> None:
    d = raw / "_downloads"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, name in NAMES.items():
        w, h = (sizes or {}).get(i, (300, 200))
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(d / name)
    doi = {i: f"10.6084/m9.figshare.{12229510 + i}" for i in NAMES}
    with open(d / "classifications.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header or m.HEADER)
        for i, cid, lab, x, y in cells:
            wr.writerow([i, NAMES[i], doi[i], cid, lab, x, y])
    per = {}
    for i, cid, lab, x, y in (json_cells or cells):
        per.setdefault(i, []).append({"cell_id": cid, "bethesda_system": lab, "nucleus_x": x, "nucleus_y": y})
    (d / "classifications.json").write_text(json.dumps(
        [{"image_id": i, "image_doi": doi[i], "image_name": NAMES[i], "classifications": cs} for i, cs in per.items()]))
    cat = catalogue or [{"id": 1, "nome": NAMES[1], "codigo_lamina": "s1 ", "lesao": "x"},
                        {"id": 2, "nome": NAMES[2], "codigo_lamina": "S 1", "lesao": "x"},
                        {"id": 3, "nome": NAMES[3], "codigo_lamina": "iag", "lesao": "x"}]
    (d / "cric_api_v1_imagens.json").write_text(json.dumps(cat))


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"] = {k: v for k, v in e["adapter_args"].items() if k not in DATA_KEYS} | {
        "image_size": [300, 200], "point_box": 40, "crop_size": 64, "slide_groups": {"S1": "1-2", "IAG": "3"},
        "expected_counts": {NILM: 1, "HSIL": 1, "LSIL": 2, "SCC": 2, "ASC-US": 1}} | args
    return e


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    raw = tmp_path / "raw" / "cric_cervix"
    _write(raw)
    return raw


def test_end_to_end_records(toy):
    st = Counter()
    recs = list(iter_dataset(_entry(), toy, stats=st, source="raw"))
    assert st["invalid_records"] == 0 and st["images"] == 3 and st["cells"] == 6
    assert st["duplicate_marks_collapsed"] == 1 and st["skip:box_impure"] == 2
    assert st["table_crosschecked"] == 1 and st["slides_checked_against_catalogue"] == 1
    fields = {r["relpath"]: r for r in recs if r["boxes"]}
    crops = [r for r in recs if not r["boxes"]]
    f1 = fields[f"_downloads/{NAMES[1]}"]
    assert f1["box_labels"] == ["LSIL"] and f1["boxes"] == [[180.5, 80.5, 40.0, 40.0]] and f1["labels"] == []
    assert f1["nuclei_src"] == [[200.5, 100.5]] and f1["cell_ids"] == [3] and f1["src_size"] == [300, 200]
    assert f1["count"] is None and f1["detection_ok"] is False and f1["group"] == "S1" and f1["official_split"] == "train"
    assert f1["image_id"] == 1 and f1["image_doi"] == "10.6084/m9.figshare.12229511" and f1["size"] == [300, 200]
    f2 = fields[f"_downloads/{NAMES[2]}"]
    assert f2["box_labels"] == ["SCC", "SCC"] and f2["cell_ids"] == [5, 6] and f2["group"] == "S1"
    f3 = fields[f"_downloads/{NAMES[3]}"]
    assert f3["boxes"] == [[0.0, 169.5, 29.5, 30.5]] and f3["group"] == "IAG"                    # clipped at the corner
    by_label = Counter(r["labels"][0] for r in crops)
    assert by_label == {"LSIL": 1, "SCC": 1, "ASC-US": 1} and st["skip:crop_impure"] == 2       # NILM / HSIL impure
    assert st["skip:crop_overlap"] == 1 and st["crops_written"] == 3
    asc = next(r for r in crops if r["labels"] == ["ASC-US"])
    assert asc["crop_box"] == [0, 136, 64, 64] and asc["nucleus_xy"] == [9.5, 53.5] and asc["cell_id"] == 7
    assert asc["relpath"] == f"_downloads/{NAMES[3]}#crop64_x0_y136" and asc["group"] == "IAG"
    assert asc["source_image"] == f"_downloads/{NAMES[3]}" and asc["context_override"].startswith("A brightfield image crop")
    assert asc["image"].endswith(f"_derived/crops64_q95/IAG/{'c' * 32}_x0000_y0136.jpg") and asc["size"] == [64, 64]
    with Image.open(asc["image"]) as im:
        assert im.size == (64, 64) and im.format == "JPEG"
    for r in recs:                                    # one slide, one side of the holdout, under the namespace
        assert r["split"] == Context({"id": "cric_cervix"}, toy, toy, {}).assign(r["group"])
    assert len({r["relpath"] for r in recs}) == len(recs)
    st2 = Counter()
    again = list(iter_dataset(_entry(), toy, stats=st2, source="raw"))
    assert st2["crops_written"] == 0 and again == recs                              # crops reused, same records


def test_table_checks_raise(toy, tmp_path):
    def run(raw, **args):
        return list(iter_dataset(_entry(**args), raw, source="raw"))

    with pytest.raises(AdapterError, match="differ from expected_counts"):
        run(toy, expected_counts={NILM: 1, "HSIL": 1, "LSIL": 1, "SCC": 2, "ASC-US": 1})
    with pytest.raises(AdapterError, match="slide_groups and the table disagree"):
        run(toy, slide_groups={"S1": "1-2"})
    with pytest.raises(AdapterError, match="slide_groups and the table disagree"):
        run(toy, slide_groups={"S1": "1-2", "IAG": "3-4"})
    with pytest.raises(AdapterError, match=r"slide_groups differ from cric_api_v1_imagens.json for 1 image ids"):
        run(toy, slide_groups={"S1": "1", "S2": "2", "IAG": "3"})
    cases = {
        "unknown bethesda_system 'NILM'": dict(cells=[c if c[1] != 1 else (1, 1, "NILM", 51, 51) for c in CELLS]),
        "classifications.csv and classifications.json differ": dict(
            json_cells=[c if c[1] != 7 else (3, 7, "ASC-US", 11, 190) for c in CELLS]),
        "header": dict(header=["image_id", "image_name"] + m.HEADER[2:]),
        r"nucleus \(301, 101\) outside": dict(cells=CELLS + [(1, 8, "LSIL", 301, 101)]),
        r"nucleus \(5, 0\) outside": dict(cells=CELLS + [(1, 8, "LSIL", 5, 0)]),
        "cell_id 3 occurs twice": dict(cells=CELLS + [(2, 3, "SCC", 20, 20)]),
        "is 300 x 201, expected 300 x 200": dict(sizes={2: (300, 201)}),
    }
    for k, (msg, kw) in enumerate(cases.items()):
        raw = tmp_path / f"case{k}"
        _write(raw, **kw)
        with pytest.raises(AdapterError, match=msg):
            run(raw, expected_counts=None)
    (toy / "_downloads" / NAMES[2]).unlink()
    with pytest.raises(AdapterError, match="1 images of the table are not in"):
        run(toy)


def test_annotated_width_limits_crops_not_boxes(toy):
    base = list(iter_dataset(_entry(), toy, source="raw"))
    st = Counter()
    recs = list(iter_dataset(_entry(annotated_width=210), toy, stats=st, source="raw"))
    assert st["skip:crop_unannotated_band"] == 1                          # the LSIL cell: window [168, 232)
    assert [r for r in recs if r["boxes"]] == [r for r in base if r["boxes"]]                   # boxes unchanged
    assert Counter(r["labels"][0] for r in recs if not r["boxes"]) == {"SCC": 1, "ASC-US": 1}
    with pytest.raises(AdapterError, match=r"2 marks lie right of annotated_width 200 \(cell_ids \[3, 4\]\)"):
        list(iter_dataset(_entry(annotated_width=200), toy, source="raw"))
    with pytest.raises(AdapterError, match="annotated_width 400 outside crop_size 64 .. image width 300"):
        list(iter_dataset(_entry(annotated_width=400), toy, source="raw"))


def test_without_catalogue_the_embedded_groups_stand_alone(toy):
    (toy / "_downloads" / "cric_api_v1_imagens.json").unlink()
    st = Counter()
    recs = list(iter_dataset(_entry(), toy, stats=st, source="raw"))
    assert recs and "slides_checked_against_catalogue" not in st
    assert {r["group"] for r in recs} == {"S1", "IAG"}


@pytest.mark.skipif(not (raw_dir(ENTRY) / "_downloads" / "classifications.csv").exists(), reason="raw not on disk")
def test_real_table_and_catalogue():
    a, d = ENTRY["adapter_args"], raw_dir(ENTRY) / "_downloads"
    rows = m.read_csv_cells(d / "classifications.csv", m.HEADER)
    m.crosscheck(rows, m.read_json_cells(d / "classifications.json"), "classifications.json")
    st = Counter()
    cells, meta, counts = m.build_cells(rows, a["label_values"], 1376, 1020, st)
    assert dict(counts) == a["expected_counts"] and len(meta) == 400
    assert st["duplicate_marks_collapsed"] == 4 and sum(map(len, cells.values())) == 11_530
    assert max(c.x for cs in cells.values() for c in cs) == 1277.5                 # no mark right of x = 1278
    assert max(r[5] for r in rows) <= a["annotated_width"]                         # the band rule's premise
    if (d / "cric_api_v1_imagens.json").exists():
        assert m.catalogue_slides(d / "cric_api_v1_imagens.json") == m.slide_of_image(a["slide_groups"])
