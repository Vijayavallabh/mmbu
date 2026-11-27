"""HPA subcellular adapter (data_engine/adapters/custom/hpa_public.py): the registered selection on synthetic HPA 26.0
tables (every skip reason), gene groups, the green + blue composite, attribution fields, missing or unreadable channel
files, the expected-count and header guards, and the registry entry (terms unchanged since the ledger approval)."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import hpa_public as m

GENE_HEADER = ["Gene", "Gene name", "Reliability", "Main location", "Additional location", "Extracellular location",
               "Enhanced", "Supported", "Approved", "Uncertain", "Single-cell variation intensity",
               "Single-cell variation spatial", "Cell cycle dependency", "GO id"]
IMAGE_HEADER = ["file_prefix", "cell line", "antibody", "genes", "locations", "umap2d x", "umap2d y", "umap3d x",
                "umap3d y", "umap3d z", "image feature 1", "image feature 2"]
# (Ensembl id, symbol, Reliability, {reliability column: locations})
GENES = [("ENSG00000000001", "AAA", "Enhanced", {"Enhanced": "Nucleoplasm"}),
         ("ENSG00000000002", "BBB", "Supported", {"Supported": "Nucleoplasm"}),
         ("ENSG00000000003", "CCC", "Supported", {"Supported": "Mitochondria"}),
         ("ENSG00000000004", "DDD", "Approved", {"Supported": "Mitochondria"}),     # column decides, not 'Reliability'
         ("ENSG00000000005", "EEE", "Approved", {"Approved": "Cytosol"}),
         ("ENSG00000000006", "FFF", "Supported", {"Supported": "Nucleoplasm;Cytosol"}),
         ("ENSG00000000007", "GGG", "Enhanced", {"Enhanced": "Vesicles"}),
         ("ENSG00000000008", "HHH", "Enhanced", {"Enhanced": "Nucleoplasm"}),
         ("ENSG00000000009", "HHH", "Supported", {"Supported": "Cytosol"}),          # symbol twice: ambiguous
         ("ENSG00000000010", "JJJ", "Supported", {"Supported": "Golgi apparatus"}),
         ("ENSG00000000011", "KKK", "Enhanced", {"Enhanced": "Golgi apparatus"}),
         ("ENSG00000000012", "LLL", "Enhanced", {"Enhanced": "Nucleoplasm", "Uncertain": "Cytosol"})]
# (file_prefix, cell line, antibody, genes, locations, expected outcome)
ROWS = [("https:/images/1/10_A1_1", "U2OS", "HPA000001", "AAA", "Nucleoplasm", "keep"),
        ("https:/images/1/10_A1_2", "U2OS", "HPA000001", "AAA", "Nucleoplasm", "keep"),
        ("https:/images/2/11_B2_1", "A-431", "HPA000002", "BBB", "Nucleoplasm", "keep"),
        ("https:/images/3/12_C3_1", "U-251MG", "CAB000003", "CCC", "Mitochondria", "keep"),
        ("https:/images/4/13_D4_1", "U2OS", "HPA000004", "DDD", "Mitochondria", "keep"),
        ("https:/images/4/13_D4_2", "MCF-7", "HPA000004", "DDD", "Mitochondria", "cell_line"),
        ("https:/images/1/10_A1_3_cr5ba3755c8130f", "U2OS", "HPA000001", "AAA", "Nucleoplasm", "nonstandard_field"),
        ("https:/images/14/23_E2_1", "U2OS", "HPA000013", "AAA", "Nucleoplasm", "antibody_number_mismatch"),
        ("https:/images/9/18_A9_1", "U2OS", "HPA000009", "AAA,BBB", "Nucleoplasm", "multi_gene_antibody"),
        ("https:/images/15/24_F3_1", "U2OS", "HPA000015", "AAA", "Nucleoplasm", "multi_gene_antibody"),
        ("https:/images/15/24_F3_2", "U2OS", "HPA000015", "BBB", "Nucleoplasm", "multi_gene_antibody"),
        ("https:/images/8/17_H8_1", "U2OS", "HPA000008", "HHH", "Nucleoplasm", "ambiguous_gene_symbol"),
        ("https:/images/12/21_D12_1", "U2OS", "HPA000012", "ZZZ", "Nucleoplasm", "gene_not_in_gene_table"),
        ("https:/images/1/10_A1_4", "U2OS", "HPA000001", "AAA", "Nucleoplasm,Cytosol", "image_not_single_location"),
        ("https:/images/6/15_F6_1", "U2OS", "HPA000006", "FFF", "Nucleoplasm", "gene_not_single_location"),
        ("https:/images/16/25_G4_1", "U2OS", "HPA000016", "LLL", "Nucleoplasm", "gene_not_single_location"),
        ("https:/images/2/11_B2_2", "A-431", "HPA000002", "BBB", "Cytosol", "image_location_differs_from_gene"),
        ("https:/images/5/14_E5_1", "U2OS", "HPA000005", "EEE", "Cytosol", "gene_reliability"),
        ("https:/images/7/16_G7_1", "U2OS", "HPA000007", "GGG", "Vesicles", "class_below_2_genes:Vesicles"),
        ("https:/images/10/19_B10_1", "U2OS", "HPA000010", "JJJ", "Golgi apparatus",
         "location_not_in_registry:Golgi apparatus"),
        ("https:/images/11/20_C11_1", "U2OS", "HPA000011", "KKK", "Golgi apparatus",
         "location_not_in_registry:Golgi apparatus")]
KEPT = [r[0].removeprefix("https:/images/") for r in ROWS if r[5] == "keep"]
SELECTION = {"cell_lines": ["U2OS", "A-431", "U-251MG"], "one_gene_per_antibody": True, "image_single_location": True,
             "gene_single_location": True, "reliability": ["Enhanced", "Supported"], "min_genes_per_class": 2,
             "standard_fields_only": True}
NATIVES = ["Nucleoplasm", "Mitochondria", "Vesicles", "Cytosol"]


def _channel_jpg(path: Path, plane: int, seed: int, size: int = 40) -> np.ndarray:
    """An HPA-style channel JPEG: RGB with a smooth signal in its own colour plane only."""
    y, x = np.mgrid[0:size, 0:size]
    a = np.zeros((size, size, 3), np.uint8)
    a[..., plane] = (120 + 100 * np.sin(x / 6.0 + seed) * np.cos(y / 9.0 + 0.5 * seed)).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=95, subsampling=0)
    return np.asarray(Image.open(path))[..., plane]


def make_raw(tmp: Path) -> Path:
    raw = tmp / "raw"
    raw.mkdir()
    lines = ["\t".join(GENE_HEADER)]
    for ensg, sym, rel, cols in GENES:
        locs = sorted({x for v in cols.values() for x in v.split(";")})
        row = dict.fromkeys(GENE_HEADER, "")
        row.update({"Gene": ensg, "Gene name": sym, "Reliability": rel, "Main location": ";".join(locs), **cols})
        lines.append("\t".join(row[h] for h in GENE_HEADER))
    (raw / "subcellular_location.tsv").write_text("\n".join(lines) + "\n")
    lines = ["\t".join(IMAGE_HEADER)]
    for fp, cl, ab, genes, locs, _ in ROWS:
        lines.append("\t".join([fp, cl, ab, genes, locs, "0.1", "0.2", "0.3", "0.4", "0.5", "0.123", "0.456"]))
    (raw / "subcell_image_umap_features.tsv").write_text("\n".join(lines) + "\n")
    for i, prefix in enumerate(KEPT):
        _channel_jpg(raw / "images" / f"{prefix}_green.jpg", 1, 2 * i)
        _channel_jpg(raw / "images" / f"{prefix}_blue.jpg", 2, 2 * i + 1)
    return raw


def entry(**args) -> dict:
    a = {"release": "26.0", "tables": dict(m.DEFAULT_TABLES), "selection": dict(SELECTION)}
    a.update(args)
    return {"id": "hpa_public_subcellular", "adapter": "custom", "adapter_args": a,
            "source": {"download_group": "hpa_public"}, "split": {"official": "none", "use": ["train"]},
            "labels": [{"native": n} for n in NATIVES]}


def test_selection_counts_every_skip_reason(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    fields = m.load_selection(raw, entry()["adapter_args"], set(NATIVES), stats)
    assert [f.prefix for f in fields] == KEPT
    want = Counter(f"skip:{r[5]}" for r in ROWS if r[5] != "keep")
    assert {k: v for k, v in stats.items() if k.startswith("skip:")} == dict(want)
    assert stats["table_rows"] == len(ROWS)
    by = {f.prefix: f for f in fields}
    assert by["1/10_A1_1"].gene == "ENSG00000000001" and by["1/10_A1_1"].gene_name == "AAA"
    assert by["3/12_C3_1"].antibody == "CAB000003" and by["3/12_C3_1"].cell_line == "U-251MG"
    assert by["4/13_D4_1"].location == "Mitochondria"           # 'Reliability' Approved, location in 'Supported'
    assert m.summarize(fields) == {"fields": 5, "genes": 4, "antibodies": 4,
                                   "cell_line_fields": {"A-431": 1, "U-251MG": 1, "U2OS": 3},
                                   "per_class": {"Mitochondria": {"genes": 2, "fields": 2},
                                                 "Nucleoplasm": {"genes": 2, "fields": 3}}}


def test_records_groups_attribution_and_composite(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", stats, source="raw"))
    assert [r["relpath"] for r in recs] == [f"images/{p}" for p in KEPT]
    assert {r["official_split"] for r in recs} == {"train"}
    by = {r["relpath"]: r for r in recs}
    r = by["images/1/10_A1_1"]
    assert r["labels"] == ["Nucleoplasm"] and r["group"] == "ENSG00000000001" == r["gene"]
    assert by["images/1/10_A1_2"]["group"] == r["group"]          # two fields of one gene: one group
    assert r["image_url"] == "https://images.proteinatlas.org/1/10_A1_1_green.jpg"
    assert r["channel_urls"] == {"green": r["image_url"], "blue": "https://images.proteinatlas.org/1/10_A1_1_blue.jpg"}
    assert r["gene_url"] == "https://v26.proteinatlas.org/ENSG00000000001/subcellular"
    assert (r["gene_name"], r["antibody"], r["cell_line"], r["hpa_version"]) == ("AAA", "HPA000001", "U2OS", "26.0")
    assert r["image"] == str(raw / "_derived" / m.RENDER_VERSION / "1" / "10_A1_1.jpg") and r["size"] == [40, 40]
    ctx = Context(entry(), raw, raw, entry()["adapter_args"])
    for rec in recs:                                               # one side of the holdout per gene
        assert rec["split"] == ctx.assign(rec["gene"])
    rgb = np.asarray(Image.open(r["image"]))
    green = np.asarray(Image.open(raw / "images" / "1" / "10_A1_1_green.jpg"))[..., 1].astype(float)
    blue = np.asarray(Image.open(raw / "images" / "1" / "10_A1_1_blue.jpg"))[..., 2].astype(float)
    assert rgb.shape == (40, 40, 3) and rgb[..., 0].mean() < 2     # red stays empty (JPEG rounding only)
    assert np.abs(rgb[..., 1] - green).mean() < 3 and np.abs(rgb[..., 2] - blue).mean() < 3
    assert stats["fields:U2OS"] == 3 and stats["records"] == 5


def test_missing_and_unreadable_channel_files_are_counted(tmp_path):
    raw = make_raw(tmp_path)
    (raw / "images" / "4" / "13_D4_1_blue.jpg").unlink()
    (raw / "images" / "3" / "12_C3_1_green.jpg").write_bytes(b"\xff\xd8 truncated")
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", stats, source="raw"))
    assert len(recs) == 3
    assert stats["skip:channel_file_missing"] == 1 and stats["skip:channel_file_unreadable"] == 1


def test_composite_downscales_and_is_written_once(tmp_path):
    g = _channel_jpg(tmp_path / "x_green.jpg", 1, 0, size=96)
    _channel_jpg(tmp_path / "x_blue.jpg", 2, 1, size=96)
    dst = tmp_path / "out" / "x.jpg"
    assert m.composite(tmp_path / "x_green.jpg", tmp_path / "x_blue.jpg", dst, max_side=48) == (48, 48)
    first = dst.stat().st_mtime_ns
    assert m.composite(tmp_path / "x_green.jpg", tmp_path / "x_blue.jpg", dst, max_side=48) == (48, 48)
    assert dst.stat().st_mtime_ns == first and not list(dst.parent.glob(".*tmp*"))
    small = np.asarray(Image.fromarray(g).resize((48, 48), Image.LANCZOS)).astype(float)
    assert np.abs(np.asarray(Image.open(dst))[..., 1] - small).mean() < 3
    _channel_jpg(tmp_path / "y_green.jpg", 1, 0, size=96)
    _channel_jpg(tmp_path / "y_blue.jpg", 2, 1, size=64)
    with pytest.raises(AdapterError, match="sizes differ"):
        m.composite(tmp_path / "y_green.jpg", tmp_path / "y_blue.jpg", tmp_path / "out" / "y.jpg")


def test_read_channel_takes_the_named_plane_of_rgb_files(tmp_path):
    a = np.zeros((8, 8, 3), np.uint8)
    a[..., 1], a[..., 0] = 200, 30
    Image.fromarray(a).save(tmp_path / "c.png")
    assert int(m.read_channel(tmp_path / "c.png", "green").mean()) == 200
    Image.fromarray(np.full((8, 8), 77, np.uint8)).save(tmp_path / "g.png")
    assert int(m.read_channel(tmp_path / "g.png", "blue").mean()) == 77


def test_guards(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(AdapterError, match="expected_selection"):
        list(iter_dataset(entry(expected_selection={"fields": 6}), raw, tmp_path / "w", Counter(), source="raw"))
    ok = m.summarize(m.load_selection(raw, entry()["adapter_args"], set(NATIVES), Counter()))
    assert len(list(iter_dataset(entry(expected_selection=ok), raw, tmp_path / "w", Counter(), source="raw"))) == 5
    with pytest.raises(AdapterError, match="registered selection"):
        list(iter_dataset(entry(selection={**SELECTION, "standard_fields_only": False}), raw, tmp_path / "w",
                          Counter(), source="raw"))
    tsv = raw / "subcell_image_umap_features.tsv"
    tsv.write_text(tsv.read_text().replace("cell line", "tissue", 1))
    with pytest.raises(AdapterError, match="first columns"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))


def test_split_list_and_field_key():
    assert m.split_list("Cell Junctions,Plasma membrane") == ["Cell Junctions", "Plasma membrane"]
    assert m.split_list("Nucleoli; Nucleoplasm ") == ["Nucleoli", "Nucleoplasm"] and m.split_list("") == []
    keys = ["30741/800_A6_10", "30741/800_A6_2", "115/646_E2_1", "30741/800_A12_1"]
    assert sorted(keys, key=m.field_key) == ["115/646_E2_1", "30741/800_A6_2", "30741/800_A6_10", "30741/800_A12_1"]
    with pytest.raises(AdapterError):
        m.field_key("277/1898_A3_3_cr5ba3755c8130f")


def test_registry_entry_agrees_with_the_module():
    from data_engine.compact import MAX_SIDE
    from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
    e = yaml.safe_load((DATASETS / "hpa_public_subcellular.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "hpa_public"
    assert "PROPOSED" not in str(a["status"]) and a["release"] == m.RELEASE
    assert {k: a["tables"][k] for k in m.DEFAULT_TABLES} == m.DEFAULT_TABLES
    sel = a["selection"]
    assert sel["cell_lines"] == ["U2OS", "A-431", "U-251MG"] and sel["reliability"] == ["Enhanced", "Supported"]
    assert sel["min_genes_per_class"] == 5 and sel["standard_fields_only"] is True
    natives = {lab["native"] for lab in e["labels"]}
    assert natives == set(a["expected_selection"]["per_class"])
    assert all(v["genes"] >= sel["min_genes_per_class"] for v in a["expected_selection"]["per_class"].values())
    assert e["split"]["official"] == "none" and e["split"]["use"] == ["train"] and e["split"]["group_key"] == "gene"
    assert [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    assert m.MAX_SIDE == MAX_SIDE
    assert "https://images.proteinatlas.org/" in [r["ref"] for r in e["source"]["download"]]
    row = load_ledger()["hpa_public_subcellular"]                 # license block and download list unchanged
    assert row["status"] == "approved" and row["terms_hash"] == terms_hash(e)
