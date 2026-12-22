"""Arvaniti member-list builder (data_engine/fetch_lists/arvaniti_members.py): the selection rules (training-TMA masks
and images only; ZT76 / ZT80 masks left out and recorded; layout drift raises), the tar listing (names only), the
one-archive-at-a-time flow with data_engine.download.extract (pass 1 writes nothing; later passes write exactly the
listed members, never a validation mask), the refusals, the ledger gate, and the fetch_config block handed to the
integration worktree. Synthetic tar.gz archives only."""
import copy
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import pytest
import yaml

from data_engine.adapters.custom import arvaniti as adapter
from data_engine.download import _excluded, _extract_cfg, extract, extract_dest
from data_engine.fetch_lists import arvaniti_members as m
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS

E = yaml.safe_load((DATASETS / "arvaniti_tma_gleason.yaml").read_text())
A = E["adapter_args"]
MASKS = m.MASK_ARCHIVE
# The block handed to the integration worktree (scratch/v96_prep/fetch_blocks/arvaniti_tma_gleason.yaml), extract part.
FETCH_BLOCK = {
    "include_from": "fetch_lists/arvaniti_members.json",
    "into_stem": True,
    "exclude": ["*ZT76*", "*ZT80*", "*zt76*", "*zt80*", "*TMA76*", "*TMA80*", "*TMA_76*", "*TMA_80*", "*[Tt]est*",
                "*TEST*", "*[Vv]alidation*", "*VALIDATION*", "*pathologist2*", "__MACOSX", "*/.DS_Store", ".DS_Store",
                "*/._*", "._*", "*/Thumbs.db", "Thumbs.db"]}
XCFG = copy.deepcopy(FETCH_BLOCK)
REAL_LIST = Path(m.__file__).with_name("arvaniti_members.json")


@pytest.fixture(autouse=True)
def _real_list_untouched():
    """No test may write the real member list (it is built only after the ledger stamp)."""
    before = REAL_LIST.read_bytes() if REAL_LIST.exists() else None
    yield
    assert (REAL_LIST.read_bytes() if REAL_LIST.exists() else None) == before, "a test wrote the real member list"


def _sel(archive, names, args=A, exclude=()):
    return m.select_members(archive, [(n, "dir" if n.endswith("/") else "file") for n in names], args, exclude)


# ---- selection ------------------------------------------------------------------------------------------------------
def test_mask_archive_lists_training_masks_and_leaves_validation_and_test_out():
    names = ["Gleason_masks_train/", "Gleason_masks_train/mask_ZT111_4_A_1_1.png", "Gleason_masks_train/mask_ZT199_1_B_3_4.png",
             "Gleason_masks_train/mask_ZT204_6_A_10_2.png", "Gleason_masks_train/mask_ZT76_39_A_1_1.png",
             "Gleason_masks_train/mask_ZT76_39_B_2_2.png", "Gleason_masks_train/mask_ZT80_38_C_1_1.png",
             "__MACOSX/Gleason_masks_train/._mask_ZT111_4_A_1_1.png", "Gleason_masks_train/.DS_Store"]
    got = _sel(MASKS, names)
    assert got["role"] == "masks" and got["selected"] == names[1:4]
    assert got["left_out"] == {"val": names[4:6], "test": [names[6]]}
    assert got["spots"] == {"ZT111_4_A_1_1": names[1], "ZT199_1_B_3_4": names[2], "ZT204_6_A_10_2": names[3]}
    assert got["counts"] == {"file_members": 8, "folders": 1, "os_metadata": 2, "left_out:test:ZT80": 1,
                             "left_out:val:ZT76": 2, "selected:ZT111": 1, "selected:ZT199": 1, "selected:ZT204": 1}


def test_image_archive_lists_its_own_training_spots():
    got = _sel("ZT199_1_A.tar.gz", ["ZT199_1_A/", "ZT199_1_A/ZT199_1_A_1_1.jpg", "ZT199_1_A/ZT199_1_A_12_7.JPG"])
    assert got["role"] == "images" and got["selected"] == sorted(["ZT199_1_A/ZT199_1_A_1_1.jpg", "ZT199_1_A/ZT199_1_A_12_7.JPG"])
    assert got["left_out"] == {}
    with pytest.raises(ValueError, match="not the archive's ZT199"):
        _sel("ZT199_1_A.tar.gz", ["ZT199_1_A/ZT199_1_A_1_1.jpg", "ZT199_1_A/ZT111_4_A_1_1.jpg"])
    with pytest.raises(ValueError, match="not the archive's ZT199"):
        _sel("ZT199_1_A.tar.gz", ["ZT199_1_A/ZT199_1_A_1_1.jpg", "ZT199_1_A/ZT76_39_A_1_1.jpg"])


def test_archive_roles():
    assert m.archive_role(MASKS, A) == ("masks", None) and m.archive_role("ZT204_6_B.tar.gz", A) == ("images", "ZT204")
    for bad in ("ZT76_39_A.tar.gz", "ZT80_38_A.tar.gz", "Gleason_masks_test_pathologist1.tar.gz", "ZT111_4_A.zip"):
        with pytest.raises(ValueError):
            m.archive_role(bad, A)


@pytest.mark.parametrize("names, match", [
    (["Gleason_masks_train/readme.txt"], "unexpected member"),
    (["Gleason_masks_train/mask_ZT111_4_A_1_1.jpg"], "unexpected member"),            # a lossy mask
    (["Gleason_masks_train/mask_ZT999_1_A_1_1.png"], "does not list"),                # a TMA outside Table 1
    (["Gleason_masks_train/mask_ZT111_4_A_1_1.png", "x/mask_ZT111_4_A_1_1.tif"], "two members of spot"),
    (["Gleason_masks_train/mask_ZT76_39_A_1_1.png"], "no member selected"),           # nothing to extract
    (["../mask_ZT111_4_A_1_1.png"], "unsafe member name"),
])
def test_mask_archive_layout_drift_raises(names, match):
    with pytest.raises(ValueError, match=match):
        _sel(MASKS, names)


def test_links_and_excluded_training_members_raise():
    with pytest.raises(ValueError, match="neither a regular file"):
        m.select_members(MASKS, [("Gleason_masks_train/mask_ZT111_4_A_1_1.png", "other")], A)
    with pytest.raises(ValueError, match="matches fetch_config arvaniti.extract.exclude"):
        _sel(MASKS, ["Gleason_masks_train/mask_ZT111_4_A_1_1_test.png"], exclude=FETCH_BLOCK["exclude"])


# ---- tar listing ----------------------------------------------------------------------------------------------------
def _tar(path: Path, names: list[str], symlink: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as t:
        for n in names:
            info = tarfile.TarInfo(n.rstrip("/"))
            if n.endswith("/"):
                info.type = tarfile.DIRTYPE
                t.addfile(info)
                continue
            data = hashlib.sha256(n.encode()).digest() * 4          # arbitrary bytes: the builder never reads them
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink)
            info.type, info.linkname = tarfile.SYMTYPE, "elsewhere"
            t.addfile(info)
    return path


def test_list_tar_reads_header_names_only(tmp_path, monkeypatch):
    p = _tar(tmp_path / "a.tar.gz", ["d/", "d/x.png", "y.jpg"], symlink="d/link.png")

    def never(*a, **k):
        raise AssertionError("a member was read")
    monkeypatch.setattr(tarfile.TarFile, "extractfile", never)
    assert m.list_tar(p) == [("d", "dir"), ("d/x.png", "file"), ("y.jpg", "file"), ("d/link.png", "other")]


# ---- the one-archive-at-a-time flow ---------------------------------------------------------------------------------
MASK_NAMES = ["Gleason_masks_train/", "Gleason_masks_train/mask_ZT111_4_A_1_1.png",
              "Gleason_masks_train/mask_ZT111_4_A_1_2.png", "Gleason_masks_train/mask_ZT199_1_A_1_1.png",
              "Gleason_masks_train/mask_ZT204_6_A_1_1.png", "Gleason_masks_train/mask_ZT76_39_A_1_1.png",
              "Gleason_masks_train/mask_ZT76_39_B_2_2.png", "__MACOSX/Gleason_masks_train/._mask_ZT76_39_A_1_1.png"]
IMAGES = {"ZT111_4_A.tar.gz": ["ZT111_4_A/", "ZT111_4_A/ZT111_4_A_1_1.jpg", "ZT111_4_A/ZT111_4_A_1_2.jpg",
                               "ZT111_4_A/ZT111_4_A_5_5.jpg"],
          "ZT199_1_A.tar.gz": ["ZT199_1_A/ZT199_1_A_1_1.jpg"], "ZT204_6_A.tar.gz": ["ZT204_6_A/ZT204_6_A_1_1.jpg"]}
SIZES = {MASKS: 0.001, "ZT111_4_A.tar.gz": 0.002, "ZT199_1_A.tar.gz": 0.003, "ZT204_6_A.tar.gz": 0.004}


def _stage(raw: Path, archive: str) -> Path:
    return _tar(raw / "_downloads" / archive, MASK_NAMES if archive == MASKS else IMAGES[archive])


def _entry(raw: Path) -> dict:
    """The real entry with refs for the synthetic archives (bytes and md5 of the archives built in the order below)."""
    e = copy.deepcopy(E)
    refs = []
    for a in SIZES:
        p = _stage(raw / "_build", a) if not (raw / "_build" / "_downloads" / a).exists() else \
            raw / "_build" / "_downloads" / a
        refs.append({"method": "http", "ref": f"https://dataverse.harvard.edu/api/access/datafile/{len(refs)}",
                     "filename": a, "bytes": p.stat().st_size, "md5": hashlib.md5(p.read_bytes()).hexdigest(),
                     "size_gb": SIZES[a]})
    e["source"]["download"] = refs
    return e


def _place(raw: Path, archive: str) -> Path:
    """The downloader's fetch: the archive (identical bytes to the ref's) lands in _downloads/ and is kept."""
    dst = raw / "_downloads" / archive
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes((raw / "_build" / "_downloads" / archive).read_bytes())
    return dst


def _extract_pass(raw: Path, archive: str, doc: dict) -> dict:
    """data_engine.download's extraction of a kept archive with the current list, then its deletion and done marker."""
    path = raw / "_downloads" / archive
    counts: dict = {}
    assert extract(path, extract_dest(raw, archive, XCFG), XCFG["exclude"], frozenset(doc["members"]), counts)
    rec = {"ref": "x", "file": archive, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "extracted": True,
           "include_from": XCFG["include_from"], "members": counts["members"], "written": counts["written"],
           "time": "2026-12-22T00:00:00"}
    path.unlink()
    path.with_name(archive + ".done").write_text(json.dumps(rec))
    return counts


def test_build_one_archive_at_a_time_with_the_downloader(tmp_path):
    raw = tmp_path / "raw"
    e = _entry(raw)
    doc = m.init_doc()
    assert doc["members"] == [] and not doc["complete"]
    kept = _place(raw, MASKS)                                     # pass 1: fetched and kept; nothing is written
    counts: dict = {}
    extract(kept, extract_dest(raw, MASKS, XCFG), XCFG["exclude"], frozenset(doc["members"]), counts)
    assert counts == {"members": 7, "written": 0} and not (raw / "Gleason_masks_train").exists()
    doc = m.build(e, XCFG, raw, doc)
    assert doc["archives"][MASKS]["state"] == "listed" and doc["archives"]["ZT111_4_A.tar.gz"]["state"] == "not_fetched"
    assert not doc["complete"] and doc["into"][MASKS] == "Gleason_masks_train"
    assert doc["by_archive"] == {MASKS: MASK_NAMES[1:5]} and doc["members"] == MASK_NAMES[1:5]
    assert doc["left_out_members"] == {MASKS: {"val": MASK_NAMES[5:7]}} and doc["left_out_counts"] == {"val:ZT76": 2}
    assert doc["sha256_of_names"] == m.names_sha256(MASK_NAMES[1:5]) and doc["n_members"] == 4
    assert _extract_pass(raw, MASKS, doc) == {"members": 7, "written": 4}           # pass 2: exactly the listed masks
    written = sorted(p.relative_to(raw).as_posix() for p in (raw / "Gleason_masks_train").rglob("*") if p.is_file())
    assert written == [f"Gleason_masks_train/{n}" for n in MASK_NAMES[1:5]]          # no ZT76 mask on disk
    _place(raw, "ZT111_4_A.tar.gz")
    doc = m.build(e, XCFG, raw, doc)
    assert doc["archives"][MASKS]["state"] == "extracted" and doc["archives"][MASKS]["extracted"]["written"] == 4
    assert doc["archives"]["ZT111_4_A.tar.gz"]["state"] == "listed" and not doc["complete"]
    assert doc["left_out_members"] == {MASKS: {"val": MASK_NAMES[5:7]}}           # kept from the earlier pass
    assert _extract_pass(raw, "ZT111_4_A.tar.gz", doc)["written"] == 3
    _place(raw, "ZT199_1_A.tar.gz")
    _place(raw, "ZT204_6_A.tar.gz")                               # two kept archives are listed in one build
    doc = m.build(e, XCFG, raw, doc)
    assert doc["complete"] and doc["n_members"] == 4 + 3 + 1 + 1
    assert doc["spots"] == {"paired": 4, "paired_per_tma": {"ZT111": 2, "ZT199": 1, "ZT204": 1},
                            "paper_table1": {"ZT111": 227, "ZT199": 176, "ZT204": 105}, "matches_table1": False,
                            "masks_without_image": [], "images_without_mask": 1,
                            "images_without_mask_examples": ["ZT111_4_A_5_5"]}
    pairs = adapter.pair_spots(doc, A, Counter())                 # the adapter reads this list as built
    assert [(p["spot"], p["image"], p["mask"]) for p in pairs][0] == \
        ("ZT111_4_A_1_1", "ZT111_4_A/ZT111_4_A/ZT111_4_A_1_1.jpg", "Gleason_masks_train/Gleason_masks_train/mask_ZT111_4_A_1_1.png")
    assert {p["split"] for p in pairs} == {"train"} and len(pairs) == 4
    for a in ("ZT199_1_A.tar.gz", "ZT204_6_A.tar.gz"):
        _extract_pass(raw, a, doc)
    again = m.build(e, XCFG, raw, doc)
    assert all(v["state"] == "extracted" for v in again["archives"].values()) and again["members"] == doc["members"]
    assert m.status(e, raw, again)[-1] == "list: complete, 9 members"


def test_build_refusals(tmp_path):
    raw = tmp_path / "raw"
    e = _entry(raw)
    bad = copy.deepcopy(e)
    bad["source"]["download"][0]["md5"] = "0" * 32
    _place(raw, MASKS)
    with pytest.raises(ValueError, match="the registry ref declares"):
        m.build(bad, XCFG, raw, m.init_doc())
    doc = m.build(e, XCFG, raw, m.init_doc())
    _extract_pass(raw, MASKS, doc)
    with pytest.raises(ValueError, match="does not record its members"):
        m.build(e, XCFG, raw, m.init_doc())                      # extracted, but the list lost it
    with pytest.raises(ValueError, match="selects 3 through"):
        m.build(e, XCFG, raw, {**doc, "by_archive": {MASKS: doc["by_archive"][MASKS][:3]}})
    (raw / "_downloads" / (MASKS + ".done")).unlink()
    with pytest.raises(ValueError, match="neither kept in _downloads nor extracted"):
        m.build(e, XCFG, raw, doc)
    for cfg, match in (({**XCFG, "into_stem": False}, "into_stem must be true"),
                       ({**XCFG, "include_from": "fetch_lists/other.json"}, "must both be")):
        with pytest.raises(ValueError, match=match):
            m.build(e, cfg, raw, doc)
    late = copy.deepcopy(e)
    late["source"]["download"][0]["size_gb"] = 1.0                # the mask archive would no longer come first
    with pytest.raises(ValueError, match="must be the smallest ref"):
        m.refs_in_order(late)


def test_build_refuses_one_spot_in_two_image_archives(tmp_path):
    raw = tmp_path / "raw"
    e = _entry(raw)
    twin = "ZT111_4_B.tar.gz"
    p = _tar(raw / "_build" / "_downloads" / twin, ["ZT111_4_B/ZT111_4_A_1_1.jpg"])
    e["source"]["download"].append({"method": "http", "ref": "https://dataverse.harvard.edu/api/access/datafile/9",
                                    "filename": twin, "bytes": p.stat().st_size,
                                    "md5": hashlib.md5(p.read_bytes()).hexdigest(), "size_gb": 0.005})
    for a in (MASKS, "ZT111_4_A.tar.gz", twin):
        _place(raw, a)
    with pytest.raises(ValueError, match="has images in ZT111_4_A.tar.gz and ZT111_4_B.tar.gz"):
        m.build(e, XCFG, raw, m.init_doc())


def test_main_runs_the_ledger_gate_first(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    e = _entry(raw)
    monkeypatch.setattr(m, "_context", lambda: (e, XCFG, raw))
    monkeypatch.setattr(m, "OUT", tmp_path / "arvaniti_members.json")

    def refuse():
        raise ComplianceError("arvaniti_tma_gleason: ledger row is pending; a human must approve it")
    monkeypatch.setattr(m, "_gate", refuse)
    for cmd in (["init"], [], ["build"]):
        with pytest.raises(ComplianceError, match="pending"):
            m.main(cmd)
    assert not m.OUT.exists()
    assert m.main(["status"]) == 0                                # status reads local markers only
    monkeypatch.setattr(m, "_gate", lambda: None)
    assert m.main(["init"]) == 0 and json.loads(m.OUT.read_text())["members"] == []
    with pytest.raises(SystemExit, match="exists"):
        m.main(["init"])
    _place(raw, MASKS)
    assert m.main([]) == 0 and json.loads(m.OUT.read_text())["n_members"] == 4


# ---- the fetch_config block -----------------------------------------------------------------------------------------
def test_fetch_block_guards_and_keeps_the_training_names():
    ex = FETCH_BLOCK["exclude"]
    for name in ("Gleason_masks_train/mask_ZT76_39_A_1_1.png", "ZT80_38_A/ZT80_38_A_1_1.jpg", "masks/TMA76_1.png",
                 "Gleason_masks_test_pathologist1/mask_ZT80_38_A_1_1.png", "validation/x.png", "__MACOSX/._a.png",
                 "Gleason_masks_train/._mask_ZT111_4_A_1_1.png", "x/.DS_Store", "Gleason_masks_test_pathologist2/a.png"):
        assert _excluded(name, ex), name
    for name in MASK_NAMES[1:5] + [n for v in IMAGES.values() for n in v if not n.endswith("/")]:
        assert not _excluded(name, ex), name
    assert FETCH_BLOCK["include_from"] == m.REL == A["members_list"]


def test_fetch_config_block_once_integrated():
    cfg = _extract_cfg("arvaniti")
    if not cfg:
        pytest.skip("the arvaniti block is added to data_engine/fetch_config.yaml in the newdata-v96 worktree")
    assert cfg == FETCH_BLOCK
