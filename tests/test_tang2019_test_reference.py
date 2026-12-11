"""Tang 2019 official hold-out tiles as the reference set tang2019_test (user ruling 2026-12-04 'Exclude 2 slides +
hash'): the member selection (the 10,873 hold-out tiles, never tiles/hold-out.csv or a training / validation member), the
ledger gate before any network use, the range fetch into the reference-only folder (no byte of an unselected member is
requested), the folder lying outside the adapter's root, the staging spec and its TEST_SPLIT_SETS entry (registered
2026-12-10, once the npz was installed), and the registry's holds on both Tang and Wong, lifted with that install."""
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml

import data_engine.decontam.build_reference_hashes as B
from data_engine.fetch_lists import tang2019_test_reference as F
from data_engine.fetchers import member_spans
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger

URL = "https://zenodo.org/api/records/1470797/files/Tiles.zip/content"
E = yaml.safe_load((DATASETS / "tang2019_amyloid_plaques.yaml").read_text())
TRAIN_W, VAL_W = "NA4009-02_AB", "NA_4933_02_AB17-24"


def _names(holdout: dict | None = None, extra: tuple = ()) -> list[str]:
    """A Tiles.zip-like member list: tables, one training and one validation WSI, and the hold-out WSIs with
    `holdout` tiles each (default HOLDOUT_TILES)."""
    out = ["tiles/", "tiles/hold-out.csv", "tiles/train.csv", "tiles/validation.csv", "tiles/hold-out/",
           "tiles/validation/", "tiles/train/", f"tiles/train/{TRAIN_W}/", f"tiles/train/{TRAIN_W}/{TRAIN_W}_8_20_6.jpg",
           f"tiles/train/{TRAIN_W}/neg_{TRAIN_W}_1_2_3.jpg", f"tiles/validation/{VAL_W}/",
           f"tiles/validation/{VAL_W}/neg_{VAL_W}_6_1_4.jpg"]
    for wsi, n in (holdout or F.HOLDOUT_TILES).items():
        out.append(f"tiles/hold-out/{wsi}/")
        out += [f"tiles/hold-out/{wsi}/{wsi}_{k // 7}_{k % 7}.jpg_{k}.jpg" for k in range(n)]
    return out + list(extra)


def _expected(names: list[str]) -> dict:
    tiles = sorted(n for n in names if F.HOLDOUT_TILE.match(n))
    return {"name": F.SET_NAME, "tiles": len(tiles), "names_sha256": hashlib.sha256("\n".join(tiles).encode()).hexdigest()}


# ---- member selection -----------------------------------------------------------------------------------------------
def test_holdout_tiles_are_the_10873_hold_out_images_only():
    names = _names()
    got = F.holdout_tiles(names, _expected(names))
    assert len(got) == 10873 == sum(F.HOLDOUT_TILES.values()) and got == sorted(got)
    assert all(n.startswith("tiles/hold-out/") and n.endswith(".jpg") for n in got)
    assert not [n for n in got if n.endswith(".csv") or "/train" in n or "/validation" in n]
    assert dict(Counter(n.split("/")[2] for n in got)) == F.HOLDOUT_TILES


@pytest.mark.parametrize("problem", ["missing_tile", "extra_tile", "odd_holdout_name", "layout", "digest"])
def test_holdout_tiles_refuse_drift(problem):
    names = _names()
    expected = _expected(names)
    if problem == "missing_tile":
        names = [n for n in names if n != "tiles/hold-out/NA4974-02_AB17-24/NA4974-02_AB17-24_0_0.jpg_0.jpg"]
    elif problem == "extra_tile":
        names.append("tiles/hold-out/NA4974-02_AB17-24/NA4974-02_AB17-24_99_9.jpg_999.jpg")
    elif problem == "odd_holdout_name":
        names.append("tiles/hold-out/NA4974-02_AB17-24/labels.txt")
    elif problem == "layout":
        names.append("tiles/other/x.jpg")
    else:
        expected = dict(expected, names_sha256="0" * 64)
    with pytest.raises(ValueError):
        F.holdout_tiles(names, expected)


def test_registry_counts_equal_the_module_and_the_listing():
    ref = E["adapter_args"]["reference_test_set"]
    assert ref["name"] == F.SET_NAME and ref["tiles"] == sum(F.HOLDOUT_TILES.values()) == 10873 and len(F.HOLDOUT_TILES) == 10
    assert len(ref["names_sha256"]) == 64 and F.registered_set() == ref
    assert F.registered_ref() == (URL, 3266211240)


# ---- the ledger gate comes before any network use ----------------------------------------------------------------------
def test_listing_is_refused_while_the_row_is_not_approved(monkeypatch):
    if load_ledger().get(F.ENTRY, {}).get("status") == "approved":
        pytest.skip("tang2019_amyloid_plaques is stamped")
    import data_engine.fetchers as fetchers
    monkeypatch.setattr(fetchers, "_http_size", lambda url: pytest.fail("network used before the ledger gate"))
    with pytest.raises(ComplianceError):
        F.listing(fetch=lambda s, e: pytest.fail("range request before the ledger gate"))


# ---- range fetch on a synthetic archive -------------------------------------------------------------------------------
SMALL = {"NA4053-02_AB": 3, "NA4974-02_AB17-24": 2}


def _payload(name: str) -> bytes:
    return (name * 3).encode()


def _zip(names: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.writestr(n, b"" if n.endswith("/") else _payload(n))
    return buf.getvalue()


def test_fetch_tiles_requests_only_the_hold_out_tiles(tmp_path, monkeypatch):
    import data_engine.registry.ledger as ledger
    names = _names(SMALL)
    data = _zip(names)
    asked, gate = [], []

    def fetch(start: int, end: int) -> bytes:
        asked.append((start, end))
        return data[start:end + 1]

    monkeypatch.setattr(F, "HOLDOUT_TILES", SMALL)
    monkeypatch.setattr(F, "registered_ref", lambda entries=None: (URL, len(data)))
    monkeypatch.setattr(F, "registered_set", lambda entries=None: _expected(names))
    monkeypatch.setattr(ledger, "assert_download_allowed", lambda ds, url, *a, **k: gate.append((ds, url)))
    ref, group = tmp_path / "group" / "_reference_only" / F.SET_NAME, tmp_path / "group"
    live = tmp_path / "live"                       # a reference folder without tang2019_test.npz (nothing installed)
    line = F.fetch_tiles(ref, group, fetch=fetch, size=len(data), check_disk=False, out_dir=live)
    assert gate == [(F.ENTRY, URL)]
    want = sorted(n for n in names if F.HOLDOUT_TILE.match(n))
    assert len(want) == 5 and F.tiles_on_disk(ref) == want and all((ref / n).read_bytes() == _payload(n) for n in want)
    assert sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()) == sorted(want + [F.STATE])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        spans, start_dir = member_spans(z.infolist(), z.start_dir), z.start_dir
    for name, (lo, hi) in spans.items():                      # no byte of the label CSV or a training / validation member
        if name not in set(want):
            assert not [(s, e) for s, e in asked if s <= hi and e >= lo], name
    assert line["event"] == "reference_only_fetch" and line["tiles_on_disk"] == 5 and line["files"][0]["fetched"] == 5
    assert line["counts"] == SMALL and line["dataset_id"] == F.ENTRY
    logged = [json.loads(x) for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert logged[-1]["names_sha256"] == line["names_sha256"] == _expected(names)["names_sha256"]
    asked.clear()
    again = F.fetch_tiles(ref, group, fetch=fetch, size=len(data), check_disk=False, out_dir=live)  # resumable
    assert again["files"][0]["already"] == 5 and again["files"][0]["fetched"] == 0
    assert asked and min(s for s, _ in asked) >= start_dir                         # only the directory and end records


def test_fetch_tiles_refuses_an_installed_set_before_any_network_use(tmp_path, monkeypatch):
    """As the Tryp receiver: once tang2019_test.npz is installed, a fetch (the CLI without --list) would request the
    10,873 hold-out tiles again; it is refused before the ledger gate, the size request or any range request, and
    nothing is written."""
    import data_engine.fetchers as fetchers
    import data_engine.registry.ledger as ledger
    monkeypatch.setattr(ledger, "assert_download_allowed", lambda *a, **k: pytest.fail("ledger gate reached"))
    monkeypatch.setattr(fetchers, "_http_size", lambda url: pytest.fail("size request sent"))
    live = tmp_path / "live"
    live.mkdir()
    (live / f"{F.SET_NAME}.npz").write_bytes(b"")
    ref, group = tmp_path / "group" / "_reference_only" / F.SET_NAME, tmp_path / "group"
    with pytest.raises(SystemExit, match="installed already"):
        F.fetch_tiles(ref, group, fetch=lambda s, e: pytest.fail("range request sent"), size=1, check_disk=False,
                      out_dir=live)
    assert not group.exists()
    assert F.installed(live) and not F.installed(tmp_path / "nothing_installed")


def test_cli_fetch_is_refused_now_that_the_set_is_installed(monkeypatch):
    """The live reference folder holds tang2019_test.npz since 2026-12-10, so the CLI's fetch stops before listing."""
    if not (B.OUT_DIR / f"{F.SET_NAME}.npz").is_file():
        pytest.skip("tang2019_test.npz is not installed on this machine")
    monkeypatch.setattr(F, "listing", lambda *a, **k: pytest.fail("listing (network) reached"))
    with pytest.raises(SystemExit, match="installed already"):
        F.main([])


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    ref, group = tmp_path / "g" / "_reference_only" / F.SET_NAME, tmp_path / "g"
    tile = ref / "tiles" / "hold-out" / "NA4053-02_AB" / "NA4053-02_AB_1_2.jpg_3.jpg"
    tile.parent.mkdir(parents=True)
    tile.write_bytes(b"x")
    with pytest.raises(SystemExit, match="left"):
        F.confirm_deleted(ref, group, entries=())
    tile.unlink()
    line = F.confirm_deleted(ref, group, entries=())
    assert line["event"] == "reference_only_deleted" and line["files_left"] == 0
    events = [json.loads(x)["event"] for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert events == ["reference_only_files_left", "reference_only_deleted"]


# ---- folder, spec and the later TEST_SPLIT_SETS entry ------------------------------------------------------------------
def test_reference_only_folder_is_outside_the_adapter_root(tmp_path):
    assert E["source"]["download_group"] == F.GROUP_DIR.name
    assert not F.REF_DIR.is_relative_to(F.GROUP_DIR / E["adapter_args"]["root"])
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts == ("_reference_only", F.SET_NAME)
    tile = tmp_path / "tiles" / "hold-out" / "NA4053-02_AB" / "NA4053-02_AB_1_2.jpg_3.jpg"
    tile.parent.mkdir(parents=True)
    tile.write_bytes(b"x")
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.glob(F.TILE_GLOB)] == [
        "tiles/hold-out/NA4053-02_AB/NA4053-02_AB_1_2.jpg_3.jpg"]


def test_spec_and_entry_code():
    assert F.SPEC == ("images", "tang2019_amyloid_plaques", str(F.REF_DIR), F.TILE_GLOB)
    ns: dict = {}
    exec("SETS = {\n" + F.ENTRY_CODE + "\n}", ns)                      # the line added when the npz is installed
    assert ns["SETS"] == {F.SET_NAME: F.SPEC}
    if F.SET_NAME in B.TEST_SPLIT_SETS:                                # registered only once its npz is installed
        assert B.TEST_SPLIT_SETS[F.SET_NAME] == F.SPEC and (B.OUT_DIR / f"{F.SET_NAME}.npz").is_file()


def test_both_holds_are_lifted_once_the_set_is_installed():
    """Both entries were held (since 2026-12-05) until tang2019_test was installed and registered, and tang2019 also until
    Wong's training folds placed NA42. Lifted 2026-12-10: the npz is in reference_hashes/ and registered with this
    module's spec (so build_shards, build_msv and train.prepare_data require it), the wong2022 manifest counted NA42 in its
    training folds (no exclusion), and the notes record the checks and build_shards' counts against the set."""
    from data_engine.build_shards import required_reference_sets
    assert B.TEST_SPLIT_SETS[F.SET_NAME] == F.SPEC and F.SET_NAME in required_reference_sets()
    assert (B.OUT_DIR / f"{F.SET_NAME}.npz").is_file()
    for eid in ("tang2019_amyloid_plaques", "wong2022_amyloid_consensus"):
        e = yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())
        assert "training_hold" not in e
        lift = " ".join(e["notes"].split()).split("TRAINING HOLD LIFTED 2026-12-10", 1)[1]
        assert "5917679213719760c4517eeb1dcb1b92f83c0bd5bdb5bcd0526974505c6e3d66" in lift and "stage_tang2019_test left" in lift
        assert "tang_case_slide:NA42:in_training_folds" in lift
    lift = " ".join(E["notes"].split()).split("TRAINING HOLD LIFTED 2026-12-10", 1)[1]
    assert "WSI NA5002_2AB stays" in lift and "conditional_exclusion of wong2022_tang_holdout_overlap.json is not applied" in lift
    assert "training_exclude" not in E


def test_needs_human_describes_the_ruling():
    for eid in ("tang2019_amyloid_plaques", "wong2022_amyloid_consensus"):
        text = yaml.safe_load((DATASETS / f"{eid}.yaml").read_text())["license"]["needs_human"]
        assert "Exclude 2 slides + hash" in text and "tang2019_test" in text
        assert all(k in text for k in ("(a) ", "(b) ", "(c) ", "NA6", "NA21", "NA42", "10,873"))
