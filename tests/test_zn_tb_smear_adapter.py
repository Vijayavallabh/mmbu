"""Ziehl-Neelsen sputum smears (zn_tb_sputum_bacilli): registry entry, ledger row and gate, the committed member list
(fetch_lists/zn_tb_smear_members.json: kept training stems only, the current image of each stem) and training_exclude
list (zn_tb_smear_training_exclude.json: version-9 training stems whose image was a validation or test image of an
earlier version, plus the Roboflow project's own split of 2026-12-14: its 'project_split' block), the list rules on
synthetic central directories (leftover images, val / test members, cross-version exclusion and its completeness
checks), the guarded read of the export's central directory and the project-split rules on synthetic listings, the range
fetch route, and the adapter on a synthetic release: only listed training files may be on disk, and records are the
generic yolo adapter's."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine import fetchers
from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.build_shards import apply_exclusions
from data_engine.download import _excluded, _extract_cfg, download_dataset, include_names
from data_engine.fetch_lists import zn_tb_smear_members as zn
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import EXCLUSION, split_phrase

EID = "zn_tb_sputum_bacilli"
ENTRY = yaml.safe_load((DATASETS / f"{EID}.yaml").read_text())
LISTING = zn.load()
EXCLUDE = json.loads(zn.EXCLUDE_OUT.read_text())
NATIVE = "Mycobacterium tuberculosis"
ROBOFLOW = "https://universe.roboflow.com/achuka/detection-of-tuberculosis-from-phone-camera-images"


def test_registry_entry():
    assert validate_entry(ENTRY, EID) == []
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "zn_tb_smear"
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["adapter_args"]["holdout_frac"] == 0
    lic = ENTRY["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"Stamp line: '{EID} - " in lic["needs_human"]
    assert "619 kept training images" in lic["needs_human"] and "(c) skip" in lic["needs_human"]
    ref, manual = ENTRY["source"]["download"]
    assert ref["method"] == "http" and ref["ref"] == zn.ARCHIVE["url"] and ref["filename"] == zn.ARCHIVE["name"]
    assert ref["bytes"] == zn.ARCHIVE["bytes"] and ref["sha256"] == zn.ARCHIVE["sha256"]
    # amendment of 2026-12-13: the user's export of the Roboflow project, after the stamp, for its split only
    assert manual["method"] == "manual" and manual["ref"] == ROBOFLOW
    assert manual["needs_human"].startswith("AFTER THE LEDGER STAMP ONLY") and "central directory" in manual["needs_human"]
    assert [lab["native"] for lab in ENTRY["labels"]] == [NATIVE] == ENTRY["adapter_args"]["names"]
    assert split_phrase(ENTRY) == f"official training split; no holdout; {EXCLUSION}"
    te = ENTRY["training_exclude"]
    assert te["ids_file"] == zn.EXCLUDE_OUT.name and te["since"] == "2026-12-05"
    # the training_hold of 2026-12-13 (the Roboflow project's split, needs_human (8)) was lifted on 2026-12-14 under its
    # own text, once the project's valid / test exclusion was in training_exclude (test_project_split_committed)
    reason = " ".join(te["reason"].split())
    assert "training_hold" not in ENTRY and "Added 2026-12-14" in reason and "so the file holds 748 ids" in reason
    notes = " ".join(ENTRY["notes"].split())
    assert "HOLD LIFTED 2026-12-14 06:46 CET" in notes and "this follows the approved rule and is not a new decision" in notes
    assert "2bb42dd5e422c32599696217a151b8b9600e0f75e009cda2982c06c53aa671a9" in notes
    assert "eb3393e3dda668b94aa0efde7527c8c1745196ac2cb2d5a57465f53db6a6af20" in notes
    assert EXCLUDE["project_split"]["export"]["listing_sha256"] in notes
    vc = ENTRY["adapter_args"]["verified_counts"]
    assert vc["records"] == {"train": 400} and vc["images"] == {"train": len(LISTING["pairs"])} == {"train": 401}
    assert vc["images"]["train"] - vc["skipped"]["no_annotations"] == vc["records"]["train"]
    assert "Tier-A sheet viewed 2026-12-14" in notes


def test_ruling_and_section_4_line_recorded():
    """The user ruled option (a) on 2026-12-06 and approved its docs/compliance.md section 4 line the same day. The stamp
    line, needs_human (0) and (2), the training_exclude reason, the split notes, the notes and the member-list builder
    record both and no longer call them pending; the Roboflow-origin question (needs_human (7)) was answered on
    2026-12-13 (test_roboflow_answer_of_2026_12_13)."""
    compliance = " ".join((Path(__file__).resolve().parents[1] / "docs" / "compliance.md").read_text().split())
    line = compliance.split("Added 2026-12-06 (user approval): the Ziehl-Neelsen sputum smear set (`zn_tb_sputum_bacilli`, "
                            "Mendeley Data 34gymtj5yc version 9)", 1)
    assert len(line) == 2 and "so 619 training images remain (600 with at least one box)" in line[1]
    # the addendum the user approved on 2026-12-13 (the Roboflow project's valid and test images on top), right after it
    add = line[1].split("Added 2026-12-13 (user approval): 1,200 of the 1,338 images of versions 1-5 of the "
                        "Ziehl-Neelsen sputum smear set (`zn_tb_sputum_bacilli`) are Roboflow export copies", 1)
    assert len(add) == 2 and "- **Training splits" not in add[0]
    assert "Every kept training image whose project copy is in valid or test is excluded by stem (`training_exclude`), " \
           "on top of the exclusion of 2026-12-06, and the entry keeps a training_hold until then." in add[1]
    nh = " ".join(ENTRY["license"]["needs_human"].split())
    reason = " ".join(ENTRY["training_exclude"]["reason"].split())
    split_notes = " ".join(ENTRY["split"]["notes"].split())
    notes = " ".join(ENTRY["notes"].split())
    builder = " ".join(zn.__doc__.split())
    for text in (nh, reason, split_notes, notes, builder):
        assert "pending the user's ruling" not in text and "RULING WITH THE STAMP" not in text
        assert "section 4 addition proposed" not in text and "the user's ruling with the stamp" not in text
        assert "default (a)" not in text and "same section 4 addition" not in text
    stamp = nh.split("Stamp line: '", 1)[1].split("no holdout.'", 1)[0]
    assert "option (a) of (2), the user's ruling of 2026-12-06; docs/compliance.md section 4, user approval " \
           "2026-12-06)" in stamp
    zero = nh.split("(1) Leftovers", 1)[0]
    assert "The user ruled option (a) on 2026-12-06 and approved its docs/compliance.md section 4 line the same day " \
           "('Added 2026-12-06 (user approval): the Ziehl-Neelsen sputum smear set')" in zero
    assert "the provenance question of (7) was answered on 2026-12-13" in zero and "stays open" not in zero
    two = nh.split("(2) ", 1)[1].split("(3) Optional", 1)[0]
    assert two.startswith("USER RULING 2026-12-06: option (a) (docs/compliance.md section 4, its line of 2026-12-06 "
                          "approved by the user). Cross-version splits:")
    assert "train on 619 (training_exclude, zn_tb_smear_training_exclude.json; never fetched), CHOSEN on 2026-12-06" in two
    assert "train on 855" in two and "not chosen; (c) skip the entry (reject the row), not chosen." in two
    assert "(7) PROVENANCE, CHECK BEFORE THE STAMP" not in nh and "(7) PROVENANCE, ANSWERED 2026-12-13." in nh
    assert reason.startswith("Cross-version split overlap (needs_human (2)): option (a), the user's ruling of 2026-12-06, "
                             "recorded in docs/compliance.md section 4 by the line of 2026-12-06 that the user approved: "
                             "the 530 version-9 training stems")
    assert "(docs/compliance.md section 4: the RAM line of 2026-11-28 and this set's line of 2026-12-06, user approval; " \
           "option (a), the user's ruling of 2026-12-06, needs_human (2))" in split_notes
    assert "(2026-12-05; option (a), the user's ruling of 2026-12-06): 619" in notes and "(b), not chosen" in notes
    assert "Default: option (a) of the registry's needs_human (2), the user's ruling of 2026-12-06 (docs/compliance.md " \
           "section 4, its line of 2026-12-06 approved by the user;" in builder


def test_roboflow_answer_of_2026_12_13():
    """The user checked the Roboflow Universe project page (licence CC BY 4.0) and the record is treated as that project's
    export (2026-12-13). The registration credits the record, the project (achuka) and the Makerere AI Lab release whose
    file names the project's images carry; the stamp line keeps option (a) and adds the project's own split (RAM
    precedent), read from the user's export after the stamp, with a training_hold until then; the MMBU-source check stays
    possible_source; the question context no longer names a camera."""
    lic = ENTRY["license"]
    nh, terms, ev, attr = (" ".join(lic[k].split()) for k in ("needs_human", "terms", "evidence", "attribution"))
    stamp = nh.split("Stamp line: '", 1)[1].split("no holdout.'", 1)[0]
    assert all(s in stamp for s in (
        "Roboflow Universe project Detection of Tuberculosis from phone Camera Images (user achuka; licence CC BY 4.0, "
        "the user's check of 2026-12-13)", "Makerere AI Lab's 2016 tuberculosis-phonecamera release",
        "all three are credited", "619 kept training images",
        "every kept image in the project's own valid or test split is excluded (RAM precedent; (8))",
        "training_hold", "possible_source"))
    seven = nh.split("(7) PROVENANCE, ANSWERED 2026-12-13.", 1)[1].split("(8) ", 1)[0]
    assert "reports its licence, CC BY 4.0 (chat, 2026-12-13)" in seven and "(by name; no image bytes were compared)" in seven
    assert "497 are such Roboflow copies (all in version 1's train folder), 44 Screenshot_*, 10 frame* and 68 images " \
           "first added in version 6" in seven and 497 + 44 + 10 + 68 == LISTING["counts"]["train_pairs_before_project_split"]
    eight = nh.split("(8) THE PROJECT'S OWN SPLIT", 1)[1].split("(9) ", 1)[0]
    assert "the project's valid and test images are never used" in eight and "central directory" in eight
    assert "(54 images remain), or the row is rejected" in eight
    assert terms.startswith("CC BY 4.0") and "user achuka; the user's check of 2026-12-13" in terms and "Makerere" in terms
    assert "the user's check of 2026-12-13 (chat)" in ev and "tuberculosis-phonecamera.zip" in ev
    assert ROBOFLOW in attr and "Quinn JA" in attr and attr.startswith("Yuniarti H")
    assert ENTRY["mmbu_source_risk"] == "possible_source" and "camera" not in ENTRY["question"]["context"]
    assert "Roboflow project's own valid or test split" in " ".join(ENTRY["split"]["official"]["train"].split())


def test_ledger_row_and_gate(tmp_path):
    row = load_ledger()[EID]
    assert row["terms_hash"] == terms_hash(ENTRY) and row["tier"] == "A" and row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    if row["status"] == "approved":
        log = download_dataset(EID, raw_root=tmp_path, dry_run=True)
        assert [Path(f["out"]).name for f in log["files"]] == [zn.ARCHIVE["name"]]
    else:
        with pytest.raises(ComplianceError, match="ledger row is pending"):
            download_dataset(EID, raw_root=tmp_path, dry_run=True)
    assert not any(tmp_path.rglob("*.zip"))


def test_committed_list():
    pairs, c = LISTING["pairs"], LISTING["counts"]
    assert c["v9_train_pairs"] == 1149 and c["drop"] == "val_and_test"
    assert c["train_pairs_if_val_and_test_dropped"] == c["train_pairs_before_project_split"] == 619
    assert c["excluded"] == c["earlier_val_or_test"] == 530
    # the Roboflow project's own split on top (2026-12-14; docs/compliance.md section 4, addendum of 2026-12-13)
    assert c["project_split_excluded"] == 218 and len(pairs) == c["train_pairs"] == 619 - 218 == 401
    assert c["earlier_test"] == 294 and c["earlier_test_in_versions_6_7"] == 113
    assert c["earlier_test_in_versions_1_5"] == 216
    assert c["train_pairs_if_only_test_dropped"] == 855 and c["without_an_earlier_copy"] == 0
    assert c["v9_train_by_versions_6_7_partition"] == {"train": 918, "val": 118, "test": 113}
    assert c["empty_label_files"] == 1 and c["train_image_formats"] == {"jpg": 357, "png": 44}
    assert len(LISTING["leftovers"]) == c["leftover_images_never_listed"] == 212
    assert c["leftovers_byte_identical_to_a_current_image"] == c["leftovers_of_another_stem"] == 212
    assert c["leftovers_in_another_split_folder"] == 67
    assert not set(LISTING["leftovers"]) & set(LISTING["members"])
    members = sorted([p["image"] for p in pairs] + [p["label"] for p in pairs])
    assert members == LISTING["members"] and len(members) == 802
    assert hashlib.sha256("\n".join(members).encode()).hexdigest() == LISTING["sha256_of_names"]
    assert all(m.split("/")[1] == "train" for m in members)
    assert all(Path(p["image"]).stem == Path(p["label"]).stem for p in pairs)
    # every earlier raw archive is fully accounted for by byte identity; the CIELAB ones mirror their Hayear archive
    arcs = LISTING["earlier_archives"]
    assert [(a["versions"], a["name"]) for a in arcs] == [(a["versions"], a["name"]) for a in zn.EARLIER]
    for a in arcs:
        if a["kind"] == "raw":
            assert a["byte_identical_to_a_current_v9_image"] == sum(a["images"].values())
        else:
            assert a["byte_identical_to_a_current_v9_image"] == 0 and a["names_splits_and_label_files_of"]


def test_training_exclude_list():
    ids = EXCLUDE["ids"]
    assert len(ids) == len(set(ids)) == EXCLUDE["counts"]["ids"] == 530 + 218 and EXCLUDE["drop"] == "val_and_test"
    assert EXCLUDE["counts"]["cross_version_ids"] == 530 and EXCLUDE["counts"]["project_split_ids"] == 218
    assert set(ids) == set(EXCLUDE["provenance"]) and LISTING["training_exclude"] == zn.EXCLUDE_OUT.name
    kept = {Path(p["label"]).stem for p in LISTING["pairs"]}
    assert not kept & set(ids) and len(kept | set(ids)) == 1149
    project = set(EXCLUDE["project_split"]["ids"])
    assert len(project) == 218 and project <= set(ids)
    for stem, prov in EXCLUDE["provenance"].items():
        assert prov["image"].startswith(f"images/train/{stem}.")
        if stem in project:
            assert prov["decision"] == "excluded" and prov["export"].startswith(zn.RF_EXPORT["repo"] + "@"), stem
        else:
            assert any(e.split()[1] in ("val", "test") for e in prov["earlier"]), stem
    assert sum(any(e.split()[1] == "test" for e in p["earlier"])
               for s, p in EXCLUDE["provenance"].items() if s not in project) == 294
    # the registry pattern finds exactly these stems in record paths, so the shard build drops them again
    recs = [{"group": f"train/{s}.jpg", "relpath": f"train/{s}.jpg"} for s in sorted(kept | set(ids))]
    stats = Counter()
    left = apply_exclusions(ENTRY, recs, stats)
    assert {Path(r["relpath"]).stem for r in left} == kept and stats["training_exclude:records"] == 748


def test_project_split_committed():
    """The Roboflow project's own split, read on 2026-12-14 from the central directory of the user's export (names,
    sizes and CRC-32 only): every kept training image whose project copy is in valid or test, every Roboflow copy the
    export does not place and, since the export's images are not byte copies of the record's, every image first added
    in version 6 left training (docs/compliance.md section 4, addendum of 2026-12-13)."""
    b = EXCLUDE["project_split"]
    ex = b["export"]
    assert {k: ex[k] for k in ("repo", "revision", "name", "bytes", "sha256")} == \
        {k: zn.RF_EXPORT[k] for k in ("repo", "revision", "name", "bytes", "sha256")}
    assert ex["project"] == ROBOFLOW and ex["project_version"] == 1 and len(ex["listing_sha256"]) == 64
    lay = b["export_layout"]
    assert lay["images_per_split"] == {"train": 861, "valid": 244, "test": 119} and lay["images"] == 1224
    assert lay["distinct_source_names"] == 1224 and lay["max_images_per_source_name"] == 1
    assert lay["source_name_kinds"] == {"tuberculosis-phone-<n>_jpg": 1224}
    assert sorted(lay["other_members"]) == ["README.dataset.txt", "README.roboflow.txt", "test/_annotations.coco.json",
                                            "train/_annotations.coco.json", "valid/_annotations.coco.json"]
    rv = b["record_roboflow_copies_vs_export"]
    assert rv["record_v1_roboflow_copies"] == 1200 and rv["named_in_export"] == 1160
    assert rv["byte_identical_to_the_named_copy"] == rv["with_a_byte_copy_anywhere_in_export"] == 0
    assert rv["export_images_byte_identical"] is False
    c = b["counts"]
    assert c["kept_pairs_before"] == 619 and c["excluded"] == 218 and c["kept_after"] == 401 and c["ambiguous"] == 0
    assert c["by_reason"] == {"project_valid": 92, "project_test": 40, "roboflow_copy_not_in_export": 18,
                              "version6_addition_unverified": 68, "project_train": 347, "not_a_project_image": 54}
    assert c["by_kind"]["screenshot"] == {"not_a_project_image": 44} and c["by_kind"]["frame"] == {"not_a_project_image": 10}
    for s in b["ids"]:
        p = EXCLUDE["provenance"][s]
        if p["reason"] in ("project_valid", "project_test"):
            assert p["kind"] == "roboflow_copy" and p["match"] == "source_name"
            assert p["project_copy"].startswith(p["reason"].split("_", 1)[1] + "/")
            assert p["project_copy"].split("/", 1)[1].split(".rf.")[0] == \
                p["record_v1"].rsplit("/", 1)[1].split(".rf.")[0]
        elif p["reason"] == "roboflow_copy_not_in_export":
            assert p["kind"] == "roboflow_copy" and p["match"] is None and ".rf." in p["record_v1"]
        else:
            assert p["reason"] == "version6_addition_unverified" and p["kind"] == "version6_addition"
            assert p["record_v1"] is None
    assert not {f"images/train/{s}" for s in b["ids"]} & {m.rsplit(".", 1)[0] for m in LISTING["members"]}


def _zip_bytes(members: dict[str, bytes], comment: bytes = b"") -> bytes:
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
        z.comment = comment
    return buf.getvalue()


def _source(data: bytes, calls: list | None = None, sha: str | None = None):
    def source(repo, name, revision):
        def fetch(start, end):
            if calls is not None:
                calls.append((start, end))
            return data[start:end + 1]
        return fetch, len(data), {"sha256": sha or hashlib.sha256(data).hexdigest(), "commit": revision}
    return source


H32 = "0123456789abcdef0123456789abcdef"
EXPORT_MEMBERS = {f"train/tuberculosis-phone-0001_jpg.rf.{H32}.jpg": b"a" * 3000,
                  f"valid/tuberculosis-phone-0002_jpg.rf.{H32}.jpg": b"b" * 2000,
                  f"test/tuberculosis-phone-0003_jpg.rf.{H32}.jpg": b"c" * 1000,
                  "train/_annotations.coco.json": b"{}", "README.roboflow.txt": b"x"}


def test_export_central_directory_reads_only_the_central_directory():
    import io
    import zipfile
    data = _zip_bytes(EXPORT_MEMBERS)
    calls = []
    export = {**zn.RF_EXPORT, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    cd = zn.export_central_directory(export, source=_source(data, calls))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        want = [{"name": i.filename, "size": i.file_size, "crc": f"{i.CRC:08x}"} for i in z.infolist()]
        last_member_end = max(i.header_offset for i in z.infolist()) + 30
    assert cd["members"] == want and cd["central_directory"]["entries"] == len(EXPORT_MEMBERS)
    start = cd["central_directory"]["offset"]
    assert start > last_member_end and calls and [list(c) for c in calls] == cd["reads"]
    assert all(start <= s <= e < len(data) for s, e in calls)           # nothing before the central directory
    assert cd["bytes_read"] == sum(e - s + 1 for s, e in calls) and cd["resolved"]["sha256"] == export["sha256"]


def test_export_central_directory_refuses_other_files_and_comments():
    data = _zip_bytes(EXPORT_MEMBERS)
    calls = []
    with pytest.raises(zn.ListError, match="not read"):           # the pinned bytes / sha256 differ: no byte is read
        zn.export_central_directory({**zn.RF_EXPORT, "bytes": len(data)}, source=_source(data, calls))
    assert calls == []
    commented = _zip_bytes(EXPORT_MEMBERS, comment=b"made elsewhere")
    export = {**zn.RF_EXPORT, "bytes": len(commented), "sha256": hashlib.sha256(commented).hexdigest()}
    with pytest.raises(zn.ListError, match="not a plain end record"):
        zn.export_central_directory(export, source=_source(commented, calls))
    assert calls == [(len(commented) - 22, len(commented) - 1)]     # only the last 22 bytes were requested


def test_export_central_directory_needs_the_ledger_gate():
    data = _zip_bytes(EXPORT_MEMBERS)
    export = {**zn.RF_EXPORT, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    calls = []
    pending = {EID: {**load_ledger()[EID], "status": "pending", "approved_by": "", "approved_date": ""}}
    with pytest.raises(ComplianceError, match="pending"):
        zn.export_central_directory(export, source=_source(data, calls), ledger=pending)
    assert calls == []


def _pair(stem: str, size: int, crc: str, ext: str = "jpg") -> dict:
    return {"image": f"images/train/{stem}.{ext}", "label": f"labels/train/{stem}.txt", "image_bytes": size,
            "image_crc32": crc, "label_bytes": 10, "label_crc32": "00000001"}


def _v1(images: dict) -> dict:
    return {"images": {f"images/{split}/{base}": {"split": split, "size": size, "crc": crc}
                       for base, (split, size, crc) in images.items()}, "labels": {}}


def _export(images: dict) -> list[dict]:
    return [{"name": n, "size": size, "crc": crc} for n, (size, crc) in images.items()] + \
           [{"name": "valid/_annotations.coco.json", "size": 5, "crc": "0000000f"}]


def _rf(n: int, h: str = H32) -> str:
    return f"tuberculosis-phone-{n:04d}_jpg.rf.{h}.jpg"


def test_project_split_rules_on_synthetic_listings():
    other = "fedcba9876543210fedcba9876543210"
    v1 = _v1({_rf(1): ("train", 101, "a1"), _rf(2): ("train", 102, "a2"), _rf(3): ("val", 103, "a3"),
              _rf(4): ("test", 104, "a4"), "Screenshot_7.png": ("train", 107, "a7"), "frame8.jpg": ("train", 108, "a8"),
              "Screenshot_9.png": ("train", 109, "a9")})
    pairs = [_pair("sputum_train_0001", 101, "a1"), _pair("sputum_train_0002", 102, "a2"),
             _pair("sputum_train_0003", 103, "a3"), _pair("sputum_train_0004", 104, "a4"),
             _pair("sputum_train_0007", 107, "a7", "png"), _pair("sputum_train_0008", 108, "a8"),
             _pair("sputum_train_0009", 109, "a9", "png"), _pair("sputum_train_0010", 110, "b0")]   # 10: version 6
    # re-encoded export (no byte copies): 1 train, 2 valid, 3 test by name, 4 absent, Screenshot_9 named in test
    ex = _export({f"train/{_rf(1, other)}": (11, "e1"), f"valid/{_rf(2, other)}": (12, "e2"),
                  f"test/{_rf(3, other)}": (13, "e3"), f"test/Screenshot_9_png.rf.{other}.jpg": (19, "e9")})
    block, prov = zn.project_split(pairs, v1, ex, listing_sha256="0" * 64)
    assert block["ids"] == ["sputum_train_0002", "sputum_train_0003", "sputum_train_0004", "sputum_train_0009",
                            "sputum_train_0010"] == list(prov)
    assert {s: p["reason"] for s, p in prov.items()} == {
        "sputum_train_0002": "project_valid", "sputum_train_0003": "project_test",
        "sputum_train_0004": "roboflow_copy_not_in_export", "sputum_train_0009": "project_test",
        "sputum_train_0010": "version6_addition_unverified"}
    assert prov["sputum_train_0002"]["project_copy"] == f"valid/{_rf(2, other)}"
    assert prov["sputum_train_0002"]["match"] == "source_name"
    assert block["counts"]["by_reason"]["project_train"] == 1
    assert block["counts"]["by_reason"]["not_a_project_image"] == 2
    assert block["record_roboflow_copies_vs_export"]["export_images_byte_identical"] is False
    # byte-identical export: the byte match wins over names; a version-6 image whose bytes are a project test image
    # leaves, and one without a byte copy is not a project image and stays
    ex2 = _export({f"train/{_rf(1)}": (101, "a1"), f"valid/{_rf(2)}": (102, "a2"), f"train/{_rf(3)}": (103, "a3"),
                   f"test/{_rf(4)}": (104, "a4"), f"test/tuberculosis-phone-1300_jpg.rf.{H32}.jpg": (110, "b0")})
    block2, prov2 = zn.project_split(pairs, v1, ex2)
    assert block2["record_roboflow_copies_vs_export"]["export_images_byte_identical"] is True
    assert {s: p["reason"] for s, p in prov2.items()} == {
        "sputum_train_0002": "project_valid", "sputum_train_0004": "project_test", "sputum_train_0010": "project_test"}
    assert prov2["sputum_train_0010"]["match"] == "size_and_crc32"
    block3, prov3 = zn.project_split(pairs[:-1] + [_pair("sputum_train_0011", 111, "b1")], v1, ex2)
    assert "sputum_train_0011" not in prov3 and block3["counts"]["by_reason"]["not_a_project_image"] == 4
    # two candidate copies of one source are ambiguous: excluded, and more than max_ambiguous stop the build
    ex3 = _export({f"train/{_rf(1, other)}": (11, "e1"), f"valid/{_rf(1, H32)}": (21, "f1")})
    _, prov4 = zn.project_split(pairs[:1], v1, ex3)
    assert prov4["sputum_train_0001"]["reason"] == "ambiguous_project_copy"
    with pytest.raises(zn.ListError, match="ambiguous"):
        zn.project_split(pairs[:1], v1, ex3, max_ambiguous=0)
    with pytest.raises(zn.ListError, match="outside the Roboflow COCO export layout"):
        zn.project_split(pairs, v1, ex + [{"name": "train/labels.txt", "size": 1, "crc": "1"}])


def test_apply_project_split_on_top_of_the_cross_version_lists():
    pairs = [_pair(f"sputum_train_{i:04d}", 100 + i, f"c{i}") for i in (1, 2, 3)]
    members = sorted([p["image"] for p in pairs] + [p["label"] for p in pairs])
    listing = {"rule": "r", "counts": {"train_pairs": 3, "excluded": 1}, "pairs": pairs, "members": members,
               "sha256_of_names": "x"}
    exclude = {"rule": "r", "counts": {"ids": 1}, "ids": ["sputum_train_0009"],
               "provenance": {"sputum_train_0009": {"image": "images/train/sputum_train_0009.jpg", "earlier": []}}}
    prov = {"sputum_train_0002": {"image": "images/train/sputum_train_0002.jpg", "image_bytes": 102,
                                  "image_crc32": "c2", "reason": "project_test"}}
    block = {"ids": ["sputum_train_0002"], "counts": {}}
    lst, exc = zn.apply_project_split(listing, exclude, block, prov)
    assert [p["image"] for p in lst["pairs"]] == ["images/train/sputum_train_0001.jpg",
                                                  "images/train/sputum_train_0003.jpg"]
    assert "images/train/sputum_train_0002.jpg" not in lst["members"] and len(lst["members"]) == 4
    assert lst["sha256_of_names"] == hashlib.sha256("\n".join(lst["members"]).encode()).hexdigest()
    assert lst["counts"]["train_pairs"] == 2 and lst["counts"]["project_split_excluded"] == 1
    assert exc["ids"] == ["sputum_train_0002", "sputum_train_0009"] and exc["counts"]["ids"] == 2
    assert exc["counts"]["cross_version_ids"] == 1 and exc["project_split"] is block
    with pytest.raises(zn.ListError, match="not kept training pairs"):            # applied twice, or another --drop
        zn.apply_project_split(lst, exc, block, prov)
    bad = {"sputum_train_0002": {**prov["sputum_train_0002"], "image_crc32": "ff"}}
    with pytest.raises(zn.ListError, match="differs"):
        zn.apply_project_split(listing, exclude, block, bad)


def test_extract_rules_and_range_route():
    cfg = _extract_cfg("zn_tb_smear")
    assert include_names(cfg) == frozenset(LISTING["members"])
    assert cfg["range_members"] is True and cfg["range_workers"] == 1
    for name in ("images/val/sputum_val_0001.jpg", "labels/test/sputum_test_0001.txt", "images/test/x.png",
                 "__MACOSX/x", "images/train/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name
    assert not any(_excluded(m, cfg["exclude"]) for m in LISTING["members"])
    assert fetchers.MENDELEY_FILE.match(zn.ARCHIVE["url"])           # remote_zip_members follows only Mendeley's bucket
    assert all(fetchers.MENDELEY_FILE.match(zn.FILE_URL.format(a["file"])) for a in zn.EARLIER)


def _cd_entry(name: str, date: str, size: int = 10, crc: str | None = None) -> dict:
    return {"name": name, "size": size, "crc": crc or hashlib.sha1(name.encode()).hexdigest()[:8], "date": date}


def test_list_rules_on_a_synthetic_directory(monkeypatch):
    new, old = "2026-05-07", "2026-04-26"
    cd = [_cd_entry("images/", new), _cd_entry("labels/", new)]
    for split, n in (("train", 3), ("val", 1), ("test", 1)):
        for i in range(1, n + 1):
            stem = f"sputum_{split}_{i:04d}"
            cd.append(_cd_entry(f"labels/{split}/{stem}.txt", new))
            cd.append(_cd_entry(f"images/{split}/{stem}.jpg", new))
    # leftover of an earlier version: a byte copy of the current test image, filed under a training stem
    cd.append(_cd_entry("images/train/sputum_train_0002.png", old, crc=cd[-1]["crc"]))
    monkeypatch.setattr(zn, "EXPECTED", {"entries": len(cd), "labels": {"train": 3, "val": 1, "test": 1},
                                         "images": {"train": 4, "val": 1, "test": 1},
                                         "two_images": {"train": 1}})
    out = zn.select(cd)
    assert [p["image"] for p in out["pairs"]] == [f"images/train/sputum_train_{i:04d}.jpg" for i in (1, 2, 3)]
    assert out["leftovers"] == ["images/train/sputum_train_0002.png"]
    assert out["leftover_copies"] == {"byte_identical_to_a_current_image": 1, "of_another_stem": 1,
                                      "in_another_split_folder": 1}
    assert len(out["current"]) == 5
    cd[-1]["date"] = new                                                  # two images with the label's timestamp
    with pytest.raises(zn.ListError, match="share the label file's timestamp"):
        zn.select(cd)


# ---- cross-version exclusion on synthetic archives ------------------------------------------------------------------
NEW = "2026-05-07"
V9_KEYS = {"train/sputum_train_0001": (101, "000000a1"), "train/sputum_train_0002": (102, "000000a2"),
           "train/sputum_train_0003": (103, "000000a3"), "val/sputum_val_0001": (104, "000000a4"),
           "test/sputum_test_0001": (105, "000000a5")}
# the earlier raw archive's own split of the same five images: train_0002 was a test image, train_0003 a val image
EARLY = {"train/x1.jpg": V9_KEYS["train/sputum_train_0001"], "test/x2.jpg": V9_KEYS["train/sputum_train_0002"],
         "val/x3.jpg": V9_KEYS["train/sputum_train_0003"], "train/x4.jpg": V9_KEYS["val/sputum_val_0001"],
         "train/x5.jpg": V9_KEYS["test/sputum_test_0001"]}


def _v9() -> list[dict]:
    cd = []
    for rel, (size, crc) in V9_KEYS.items():
        cd.append(_cd_entry(f"labels/{rel}.txt", NEW))
        cd.append(_cd_entry(f"images/{rel}.jpg", NEW, size=size, crc=crc))
    return cd


def _earlier(root: str, images: dict, label_tag: str = "") -> list[dict]:
    cd = [_cd_entry(root, "2026-02-19"), _cd_entry(f"{root}labels/train.cache", "2026-02-19")]
    for rel, (size, crc) in images.items():
        cd.append(_cd_entry(f"{root}images/{rel}", "2026-02-19", size=size, crc=crc))
        lab = f"labels/{rel.rsplit('.', 1)[0]}.txt"
        cd.append(_cd_entry(f"{root}{lab}", "2026-02-19", crc=hashlib.sha1((lab + label_tag).encode()).hexdigest()[:8]))
    return cd


@pytest.fixture
def synthetic(monkeypatch):
    v9 = _v9()
    raw = _earlier("R/", EARLY)
    enh = _earlier("C/", {rel: (size + 1000, f"0000fff{i}") for i, (rel, (size, _)) in enumerate(EARLY.items())})
    monkeypatch.setattr(zn, "EXPECTED", {"entries": len(v9), "labels": {"train": 3, "val": 1, "test": 1},
                                         "images": {"train": 3, "val": 1, "test": 1}, "two_images": {}})
    split = {"train": 3, "val": 1, "test": 1}
    monkeypatch.setattr(zn, "EARLIER", (
        {"versions": "1", "name": "R.zip", "file": "r", "bytes": 1, "sha256": "x", "root": "R/", "kind": "raw",
         "entries": len(raw), "images": split},
        {"versions": "1", "name": "C.zip", "file": "c", "bytes": 1, "sha256": "y", "root": "C/", "kind": "enhanced",
         "entries": len(enh), "images": split}))
    return v9, raw, enh


def test_cross_version_drops_earlier_validation_and_test_images(synthetic):
    v9, raw, enh = synthetic
    listing, exclude = zn.build(v9, [raw, enh])
    assert [p["image"] for p in listing["pairs"]] == ["images/train/sputum_train_0001.jpg"]
    assert exclude["ids"] == ["sputum_train_0002", "sputum_train_0003"]
    assert exclude["provenance"]["sputum_train_0002"]["earlier"] == ["v1 test R/images/test/x2.jpg"]
    assert exclude["provenance"]["sputum_train_0003"]["earlier"] == ["v1 val R/images/val/x3.jpg"]
    assert listing["counts"]["train_pairs_if_only_test_dropped"] == 2 and listing["counts"]["earlier_test"] == 1
    assert not [m for m in listing["members"] if "/val/" in m or "/test/" in m or "0002" in m or "0003" in m]
    test_only, ex2 = zn.build(v9, [raw, enh], drop="test")
    assert ex2["ids"] == ["sputum_train_0002"] and len(test_only["pairs"]) == 2


def test_cross_version_refuses_an_earlier_image_without_a_version9_copy(synthetic):
    v9, raw, enh = synthetic
    for m in raw:
        if m["name"] == "R/images/val/x3.jpg":
            m["crc"] = "0badc0de"                       # re-encoded: byte identity no longer accounts for it
    with pytest.raises(zn.ListError, match="byte identity does not account for every earlier image"):
        zn.build(v9, [raw, enh])


def test_cross_version_refuses_an_enhanced_archive_that_does_not_mirror_its_raw_archive(synthetic):
    v9, raw, _ = synthetic
    enh = _earlier("C/", {rel: (size + 1000, f"0000fff{i}") for i, (rel, (size, _)) in enumerate(EARLY.items())},
                   label_tag="changed")
    with pytest.raises(zn.ListError, match="label file differs"):
        zn.build(v9, [raw, enh])


# ---- adapter on a synthetic release -------------------------------------------------------------------------------
def _release(tmp: Path) -> tuple[Path, Path]:
    raw = tmp / "raw"
    files = {"sputum_train_0001": ("jpg", "0 0.5 0.5 0.1 0.2\n0 0.2 0.3 0.05 0.05\n"),
             "sputum_train_0002": ("png", "0 0.7 0.7 0.1 0.1\n"),
             "sputum_train_0003": ("jpg", "")}                            # an image without bacilli
    pairs = []
    for stem, (ext, lines) in files.items():
        img, lab = raw / "images" / "train" / f"{stem}.{ext}", raw / "labels" / "train" / f"{stem}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lab.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 100), (210, 190, 120)).save(img)
        lab.write_text(lines)
        pairs.append({"image": img.relative_to(raw).as_posix(), "label": lab.relative_to(raw).as_posix(),
                      "image_bytes": img.stat().st_size, "label_bytes": lab.stat().st_size})
    listing = tmp / "list.json"
    listing.write_text(json.dumps({"pairs": pairs}))
    return raw, listing


def _entry(listing: Path) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"]["member_list"] = str(listing)
    return e


def test_adapter_records(tmp_path):
    raw, listing = _release(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(_entry(listing), raw, tmp_path / "w", stats, source="raw"))
    assert [Path(r["relpath"]).name for r in recs] == ["sputum_train_0001.jpg", "sputum_train_0002.png"]
    assert recs[0]["box_labels"] == [NATIVE, NATIVE] and recs[0]["count"] == 2
    assert recs[0]["boxes"][0] == pytest.approx([90.0, 40.0, 20.0, 20.0])
    assert {r["official_split"] for r in recs} == {"train"} and {r["split"] for r in recs} == {"train"}
    assert stats["skip:no_annotations"] == 1


@pytest.mark.parametrize("extra", ["images/train/sputum_train_0002.jpg",      # a leftover beside the current image
                                   "images/train/sputum_train_0004.jpg",      # an excluded (unlisted) training image
                                   "images/val/sputum_val_0001.jpg", "labels/test/sputum_test_0001.txt"])
def test_adapter_refuses_unlisted_files(tmp_path, extra):
    raw, listing = _release(tmp_path)
    p = raw / extra
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    with pytest.raises(AdapterError, match="not listed training members"):
        list(iter_dataset(_entry(listing), raw, tmp_path / "w", Counter(), source="raw"))


def test_real_layout():
    raw = Path("/home/prachh/work/mmbu/raw/zn_tb_smear")
    if not (raw / "images" / "train").is_dir():
        pytest.skip("ZN TB raw not on disk (ledger row pending)")
    stats = Counter()
    recs = list(iter_dataset(ENTRY, raw, raw.parent / "zn_tb_smear__work", stats, source="raw"))
    assert len(recs) == len(LISTING["pairs"]) - LISTING["counts"]["empty_label_files"]
    assert not stats["invalid_records"]
