"""HBFMID (hbfmid_fracture): registry entry, ledger row, the committed allow-list (training files only, with Mendeley's sizes and
sha256), the manual-drop member rules, and the adapter on a synthetic release: the intake gates (modality review, data.yaml
names), size / sha256 checks, YOLO boxes and polygons, MRI-source drop and Roboflow source groups. The real-data test runs
once the training files are extracted after the stamp."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset, raw_available
from data_engine.adapters.custom import hbfmid as m
from data_engine.download import _excluded, _extract_cfg, download_dataset, raw_dir
from data_engine.fetch_lists import hbfmid_files as hf
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

ENTRY = yaml.safe_load((DATASETS / "hbfmid_fracture.yaml").read_text())
ROOT = "Bone Fractures Detection"


def test_registry_entry():
    assert validate_entry(ENTRY, "hbfmid_fracture") == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "hbfmid"
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    # the user's decision of 2026-12-13: reject (option (b)), recorded by the user's stamp batch 2026-12-13a the same day
    assert lic["needs_human"].startswith("(0) LEDGER ROW PENDING, FOR THE USER'S REJECTION")
    assert "'hbfmid_fracture - " in lic["needs_human"]
    assert "USER DECISION 2026-12-13 (chat): REJECT, option (b) below." in " ".join(lic["needs_human"].split())
    # chain of title (verification of 2026-12-04, fix round 2026-12-05): the record names no image source, and the article
    # cites a Kaggle set with licence Unknown and a Roboflow Universe project; the stamp line says so plainly (tier C under
    # docs/compliance.md section 5 unless the user rules otherwise at the stamp)
    nh, ev = (" ".join(lic[k].split()) for k in ("needs_human", "evidence"))
    stamp = nh.split("Stamp line: ", 1)[1].split("' (1)", 1)[0]
    assert all(t in stamp for t in ("CHAIN OF TITLE IS UNCLEAR", "licence Unknown", "vuppalaadithyasairam/bone-fracture-"
                                    "detection-using-xrays", "fyp-l87nq/bone-fracture-detection-rkuqr", "section 5",
                                    "tier C unless the user rules otherwise"))
    assert all(t in ev for t in ("README.roboflow.txt", "b365cb65", "further permission may be required", "[39]", "[40]"))
    assert "not stated; nothing restricts training use" not in ev
    # follow-up of 2026-12-06: the third-party sentence is Mendeley Data's standard CC BY 4.0 notice (boilerplate, same
    # licence id and text on unrelated records); the article also cites the GRAZPEDWRI-DX data descriptor [35]; the stamp
    # line keeps the user's three options
    assert all(t in ev for t in ("boilerplate", "01d9c749-3c4d-4431-9df3-620b2dcfe144", "[35]", "doi:10.1038/s41597-022-01328-z"))
    assert all(t in stamp for t in ("boilerplate", "GRAZPEDWRI-DX data descriptor [35]", "doi:10.1038/s41597-022-01328-z",
                                    "(a) tier A on the record's CC BY 4.0", "(b) reject the row",
                                    "(c) re-register it as tier C"))
    assert "warns that third" not in nh and "cites two image collections" not in ev
    # prestamp fixes of 2026-12-07: needs_human (1) names [39] and [40] as the image collections and does not present the
    # GRAZPEDWRI-DX data descriptor [35] as an image source (the citing sentences were not read)
    one = nh.split("(1) Licence and chain of title", 1)[1].split("(2) Split", 1)[0]
    assert "[35]" in one and "[39]" in one and "[40]" in one
    assert "[40] (terms not read), both image collections, and the GRAZPEDWRI-DX data descriptor [35]" in one
    assert "a paper on another dataset that nothing read so far shows to be a source of these images" in one
    assert "(terms not read) as image collections" not in one and "If they come from [39] or [40]" in one
    # nits of 2026-12-07: the stamp line's chain-of-title sentence and license.evidence follow (1): [39] and [40] are the
    # image collections (the plausible sources); [35] is a paper on another dataset, not shown to be a source, and is
    # named apart from them
    chain = stamp.split("CHAIN OF TITLE IS UNCLEAR: ", 1)[1].split("; it also cites ", 1)
    assert len(chain) == 2 and "[39]" in chain[0] and "[40]" in chain[0] and "[35]" not in chain[0]
    assert "a Roboflow Universe project [40] whose terms were not read (fyp-l87nq/bone-fracture-detection-rkuqr), both " \
           "image collections" in chain[0] and "besides" not in stamp
    assert chain[1].startswith("the GRAZPEDWRI-DX data descriptor [35] (Nagy et al., Sci Data 2022, "
                               "doi:10.1038/s41597-022-01328-z), a paper on another dataset not shown to be a source of "
                               "these images. Under docs/compliance.md section 5 the unclear chain of title is tier C "
                               "unless the user rules otherwise.")
    cited = ev.split("its reference list (Crossref, read 2026-12-04) cites, among others, ", 1)[1]
    sources, rest = cited.split("These two are image collections and plausible sources of the images;", 1)
    assert "[39]" in sources and "[40]" in sources and "[35]" not in sources
    assert rest.startswith(" whether all, some or none of the images come from them is not established, as the citing "
                           "sentences were not read. The list also cites the GRAZPEDWRI-DX data descriptor [35]")
    assert rest.endswith("a paper on another dataset that nothing read so far shows to be a source of these images (it "
                         "may be cited as related work).")
    assert "These are plausible sources" not in ev and "whether [35] is cited as an image source" not in ev
    (ref,) = ENTRY["source"]["download"]
    assert ref["method"] == "manual" and "xwfs6xbk47" in ref["ref"]
    a = ENTRY["adapter_args"]
    assert a["modality_reviewed"] is False and a["mri_sources"] == []            # intake not done: the adapter refuses
    assert a["names"] == [lab["native"] for lab in ENTRY["labels"]]
    assert split_phrase(ENTRY) == "official training split; holdout by source image (the Roboflow source stem before " \
                                  "'.rf.<hash>')"
    assert m.FILES == hf.OUT and m.FILES.is_file()                     # the adapter reads the committed allow-list


def test_ledger_row_pending_or_human_decided():
    """The user rejected the row on 2026-12-13 (stamp batch 2026-12-13a, written by the user with --write); a decision
    row carries the decider and the date whether it approves or rejects."""
    row = load_ledger()["hbfmid_fracture"]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "rejected")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] != "pending")
    if row["status"] == "rejected":
        with pytest.raises(ComplianceError):
            assert_dataset_approved("hbfmid_fracture")


def test_allow_list_is_training_only():
    files = hf.load()
    assert len(files) == 2696 and set(files) == set(m.load_files())
    assert sum(1 for p in files if "/train/images/" in p) == sum(1 for p in files if "/train/labels/" in p) == 1347
    assert not [p for p in files if "/valid/" in p or "/test/" in p]
    assert {f"{ROOT}/data.yaml", f"{ROOT}/README.roboflow.txt"} <= set(files)
    data = json.loads(hf.OUT.read_text())
    assert data["counts"]["valid/images"] == 128 and data["counts"]["test/images"] == 64 and data["dataset_files"] == 3080


def test_member_rules_and_no_server_fetch(tmp_path):
    cfg = _extract_cfg("hbfmid")
    assert cfg["manual_reviewed"] is False
    for name in (f"{ROOT}/valid/images/a.jpg", f"{ROOT}/test/labels/a.txt", "x/__MACOSX/y"):
        assert _excluded(name, cfg["exclude"]), name
    assert not [p for p in hf.load() if _excluded(p, cfg["exclude"])]
    log = download_dataset("hbfmid_fracture", raw_root=tmp_path, dry_run=True)
    assert not log.get("files")


# ---- synthetic release ---------------------------------------------------------------------------------------------------
NAMES = ["elbow positive", "wrist positive"]


def make_raw(tmp: Path, stems=("1_jpg", "2_jpg"), lines="0 0.5 0.5 0.2 0.1\n1 0.1 0.1 0.3 0.1 0.3 0.3\n"):
    raw = tmp / "raw"
    for d in ("images", "labels"):
        (raw / ROOT / "train" / d).mkdir(parents=True, exist_ok=True)
    (raw / ROOT / "data.yaml").write_text(yaml.safe_dump({"names": NAMES, "nc": 2}))
    (raw / ROOT / "README.roboflow.txt").write_text("export\n")
    for i, stem in enumerate(stems):
        for k in range(2):
            name = f"{stem}.rf.{hashlib.md5(f'{stem}{k}{i}'.encode()).hexdigest()}"
            Image.new("RGB", (64, 32), (90, 90, 90)).save(raw / ROOT / "train" / "images" / f"{name}.jpg")
            (raw / ROOT / "train" / "labels" / f"{name}.txt").write_text(lines)
    listed = {}
    for p in sorted((raw / ROOT).rglob("*")):
        if p.is_file():
            listed[p.relative_to(raw).as_posix()] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
    lst = tmp / "files.json"
    lst.write_text(json.dumps({"files": [f"{s} {n} {r}" for r, (n, s) in listed.items()]}))
    return raw, lst


def run(raw, lst, monkeypatch, **args):
    e = copy.deepcopy(ENTRY)
    e["labels"] = [{"native": n, "target": n, "provenance": "test"} for n in NAMES]
    e["adapter_args"].update({"names": NAMES, "modality_reviewed": True, **args})
    monkeypatch.setattr(m, "FILES", lst)
    stats = Counter()
    return list(iter_dataset(e, raw, raw.parent / "work", stats, source="raw")), stats


def test_records_and_groups(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path)
    recs, st = run(raw, lst, monkeypatch, mri_sources=["2_jpg"])
    assert len(recs) == 2 and {r["group"] for r in recs} == {"1_jpg"} and st["skip:mri_source"] == 2
    r = recs[0]
    assert r["box_labels"] == ["elbow positive", "wrist positive"] and r["count"] == 2
    assert r["boxes"][0] == pytest.approx([25.6, 14.4, 12.8, 3.2]) and r["boxes"][1] == pytest.approx([6.4, 3.2, 12.8, 6.4])


def test_intake_gates(tmp_path, monkeypatch):
    raw, lst = make_raw(tmp_path)
    with pytest.raises(AdapterError):                                  # modality not reviewed (the registered state)
        run(raw, lst, monkeypatch, modality_reviewed=False)
    with pytest.raises(AdapterError):                                  # provisional names differ from data.yaml
        run(raw, lst, monkeypatch, names=ENTRY["adapter_args"]["names"])


@pytest.mark.parametrize("problem", ["sha", "extra", "line", "valid_dir"])
def test_drift_raises(tmp_path, monkeypatch, problem):
    raw, lst = make_raw(tmp_path, lines="5 0.5 0.5 0.2 0.1\n" if problem == "line" else "0 0.5 0.5 0.2 0.1\n")
    img = sorted((raw / ROOT / "train" / "images").iterdir())[0]
    if problem == "sha":
        Image.new("RGB", (64, 32), (1, 2, 3)).save(img)
    if problem == "extra":
        (raw / ROOT / "train" / "images" / "stray.jpg").write_bytes(b"x")
    if problem == "valid_dir":
        (raw / ROOT / "valid").mkdir()
    with pytest.raises(AdapterError):
        run(raw, lst, monkeypatch)


REAL = raw_dir(ENTRY)


@pytest.mark.skipif(not raw_available(REAL) or not (REAL / ROOT / "train").is_dir(), reason="HBFMID raw not on disk")
def test_real_files():
    m.check_files(REAL, m.load_files())
