"""Tryp official test frames as the reference set tryp_test (docs/compliance.md section 4, the Tryp line of 2026-12-06,
user approval; user ruling 2026-12-04 'Hash test frames'): the member selection (the 612 test frames only, never a label
file, test.json or a training / validation / negative / video member), the ledger gate of BOTH Tryp rows before any
network use (and the plan / CLI refusal while they are pending), the range fetch of a synthetic Tryp.zip served from a
local file (no byte of an unselected member is requested), the reference-only folder lying outside every adapter path,
the hashes built by the stager from the received frames, and the deletion of the frames after an exact re-hash."""
import copy
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_tryp_test as S
from data_engine.fetch_lists import reference_only as R
from data_engine.fetch_lists import tryp_members as tm
from data_engine.fetch_lists import tryp_test_reference as F
from data_engine.fetchers import member_spans
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger
from tests.test_arcade_test_reference import texture

URL = "https://ndownloader.figshare.com/files/42415056"
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in F.ENTRIES}


def frame(v: int, k: int) -> str:
    return f"positive_video_{v:03d}_{k:08d}"


def _names(n_test: int = 612, n_train: int = 1893, extra: tuple = ()) -> list[str]:
    """A Tryp.zip-like member list: every partition with its images, YOLO label files and json, plus negatives and
    videos (folder entries included)."""
    out = ["Tryp/", "Tryp/positive_images/", "Tryp/negative_images/", "Tryp/videos/"]
    for part, n, offset in (("train", n_train, 0), ("validation", 3, 50_000), ("test", n_test, 90_000)):
        base = f"Tryp/positive_images/{part}/"
        out += [base, base + "images/", base + "labels/"]
        stems = [frame(1 + (i % 88), offset + i) for i in range(n)]
        out += [f"{base}images/{s}.jpg" for s in stems] + [f"{base}labels/{s}.txt" for s in stems]
        out.append(f"{base}{part}.json")
    out += ["Tryp/negative_images/negative_video_009_00000051.jpg", "Tryp/videos/positive/positive_video_001.MOV"]
    return out + list(extra)


# ---- member selection -----------------------------------------------------------------------------------------------
def test_test_images_are_the_612_test_frames_only():
    got = F.test_images(_names())
    assert len(got) == 612 == F.EXPECTED_IMAGES and got == sorted(got)
    assert all(F.TEST_IMAGE.match(n) and n.startswith("Tryp/positive_images/test/images/") for n in got)
    assert not [n for n in got if n.endswith((".txt", ".json")) or "/train/" in n or "/validation/" in n]
    assert F.TEST_JSON not in got


@pytest.mark.parametrize("problem", ["missing_label", "missing_frame", "extra_member", "no_json", "duplicate",
                                     "odd_name", "train_drift"])
def test_test_images_refuse_drift(problem):
    names = _names()
    test_imgs = [n for n in names if F.TEST_IMAGE.match(n)]
    if problem == "missing_label":
        names.remove(test_imgs[0].replace("/images/", "/labels/").replace(".jpg", ".txt"))
    elif problem == "missing_frame":
        names.remove(test_imgs[-1])
    elif problem == "extra_member":
        names.append("Tryp/positive_images/test/readme.txt")
    elif problem == "no_json":
        names.remove(F.TEST_JSON)
    elif problem == "duplicate":
        names.append(test_imgs[3])
    elif problem == "odd_name":
        names.append("Tryp/positive_images/test/images/positive_video_001_x.jpg")
    else:
        names.append("Tryp/positive_images/train/images/odd.png")
    with pytest.raises(ValueError):
        F.test_images(names)


def test_registered_ref_is_the_one_archive_of_both_entries():
    assert F.registered_ref() == (URL, 4649777630)
    other = copy.deepcopy({i: ENTRIES[i] for i in F.ENTRIES})
    other["tryp_trypanosome_phase"]["source"]["download"][0]["bytes"] = 1
    with pytest.raises(ValueError, match="different download refs"):
        F.registered_ref(other)


# ---- the ledger gate of both rows comes before any network use --------------------------------------------------------
def approved_ledger(ids=F.ENTRIES) -> dict:
    """The real ledger with the given rows stamped (synthetic, in memory only)."""
    led = copy.deepcopy(load_ledger())
    for eid in ids:
        led[eid] = dict(led[eid], status="approved", approved_by="test", approved_date="2026-12-07")
    return led


def pending_ledger(ids=F.ENTRIES) -> dict:
    """The real ledger with the given rows unstamped (synthetic, in memory only), whatever the real rows say."""
    led = copy.deepcopy(load_ledger())
    for eid in ids:
        led[eid] = dict(led[eid], status="pending", approved_by="", approved_date="")
    return led


def _no_network(monkeypatch):
    import data_engine.fetchers as fetchers
    monkeypatch.setattr(fetchers, "figshare_file_source", lambda *a, **k: pytest.fail("network used before the gate"))
    monkeypatch.setattr(fetchers, "_http_size", lambda *a, **k: pytest.fail("network used before the gate"))
    return lambda s, e: pytest.fail("range request before the ledger gate")


def test_listing_and_fetch_are_refused_while_a_row_is_pending(tmp_path, monkeypatch):
    import data_engine.registry.ledger as L
    monkeypatch.setattr(L, "load_ledger", lambda *a, **k: pending_ledger())       # the state before the stamp
    no_fetch = _no_network(monkeypatch)
    with pytest.raises(ComplianceError, match="refused before any network use"):
        F.listing(fetch=no_fetch)
    with pytest.raises(ComplianceError, match="nothing was fetched"):
        F.fetch_images(tmp_path / "ref", tmp_path / "g", fetch=no_fetch, check_disk=False, out_dir=tmp_path)
    with pytest.raises(ComplianceError):
        S.build(tmp_path / "staging", 1, tmp_path / "ref", tmp_path / "g")
    assert not (tmp_path / "ref").exists() and not (tmp_path / "g").exists() and not (tmp_path / "staging").exists()


def test_one_stamped_row_is_not_enough(monkeypatch):
    no_fetch = _no_network(monkeypatch)
    led = approved_ledger(("tryp_trypanosome_dic",))
    led["tryp_trypanosome_phase"] = dict(led["tryp_trypanosome_phase"], status="pending", approved_by="",
                                         approved_date="")
    with pytest.raises(ComplianceError) as e:
        F.listing(fetch=no_fetch, ledger=led)
    assert "tryp_trypanosome_phase" in str(e.value) and "tryp_trypanosome_dic:" not in str(e.value)
    st = F.gate_status(URL, led)
    assert st["tryp_trypanosome_dic"] is None and "pending" in st["tryp_trypanosome_phase"]
    F.gate(URL, approved_ledger())                                       # both stamped: the gate passes


def test_plan_and_cli_report_the_refusal_without_network(tmp_path, monkeypatch, capsys):
    import data_engine.registry.ledger as L
    monkeypatch.setattr(L, "load_ledger", lambda *a, **k: pending_ledger())       # the state before the stamp
    _no_network(monkeypatch)
    p = F.plan(ref_dir=tmp_path / "ref", group_dir=tmp_path / "g", out_dir=tmp_path / "live", staging=tmp_path / "st")
    assert p["blocked"] and p["next"].startswith("REFUSED") and p["frames_on_disk"] == 0
    assert set(p["gate"]) == set(F.ENTRIES) and all("pending" in v for v in p["gate"].values())
    assert p["spec"] == list(F.SPEC) and p["archive"] == URL and p["frames_expected"] == 612
    assert F.main(["--list"]) == 2
    assert "refused: tryp_test: refused before any network use" in capsys.readouterr().err
    assert S.main(["build", "--staging", str(tmp_path / "st")]) == 2
    assert "refused" in capsys.readouterr().err and not (tmp_path / "st").exists()


# ---- range fetch of a synthetic Tryp.zip served from a local file -----------------------------------------------------
N_TRAIN, N_TEST = 2, 4


def _jpeg(seed: int) -> bytes:
    buf = io.BytesIO()
    texture(seed, size=(96, 72)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _payload(name: str) -> bytes:
    if name.endswith(".jpg"):
        return _jpeg(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16))
    return f"0 0.5 0.5 0.1 0.1  # {name}\n".encode()                  # label files, json, videos: text only


def _zip_file(tmp_path: Path) -> tuple[Path, list[str]]:
    names = _names(N_TEST, N_TRAIN)
    path = tmp_path / "srv" / "Tryp.zip"
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:      # JPEGs: stored, as in the release
        for n in names:
            z.writestr(n, b"" if n.endswith("/") else _payload(n))
    return path, names


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """A small synthetic Tryp.zip served from a local file by a fake range reader, both rows stamped in memory."""
    monkeypatch.setattr(tm, "EXPECTED_FRAMES", N_TRAIN)
    monkeypatch.setattr(F, "EXPECTED_IMAGES", N_TEST)
    path, names = _zip_file(tmp_path)
    asked = []

    def fetch(start: int, end: int) -> bytes:
        asked.append((start, end))
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(end - start + 1)

    monkeypatch.setattr(F, "registered_ref", lambda entries=None: (URL, path.stat().st_size))
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))     # confirm_deleted looks for no real cache
    ref, group = tmp_path / "raw" / "tryp" / "_reference_only" / F.SET_NAME, tmp_path / "raw" / "tryp"
    return {"path": path, "names": names, "fetch": fetch, "asked": asked, "ref": ref, "group": group,
            "ledger": approved_ledger(), "size": path.stat().st_size, "live": tmp_path / "live"}


def _fetch(sy: dict) -> dict:
    return F.fetch_images(sy["ref"], sy["group"], fetch=sy["fetch"], size=sy["size"], check_disk=False,
                          ledger=sy["ledger"], out_dir=sy["live"])


def test_fetch_requests_only_the_test_frames(synthetic):
    sy = synthetic
    line = _fetch(sy)
    want = sorted(n for n in sy["names"] if F.TEST_IMAGE.match(n))
    assert len(want) == N_TEST and F.images_on_disk(sy["ref"]) == want
    assert all((sy["ref"] / n).read_bytes() == _payload(n) for n in want)
    assert sorted(p.relative_to(sy["ref"]).as_posix() for p in sy["ref"].rglob("*") if p.is_file()) == sorted(
        want + [F.STATE])                                            # no label file, json or other member on disk
    with zipfile.ZipFile(sy["path"]) as z:
        spans, start_dir = member_spans(z.infolist(), z.start_dir), z.start_dir
    for name, (lo, hi) in spans.items():                             # no byte of any unselected member was requested
        if name not in set(want):
            assert not [(s, e) for s, e in sy["asked"] if s <= hi and e >= lo], name
    assert line["event"] == "reference_only_fetch" and line["images_on_disk"] == N_TEST
    assert line["files"][0]["fetched"] == N_TEST and line["names"] == want and line["entries"] == list(F.ENTRIES)
    assert line["names_sha256"] == F.names_sha256(want) and line["videos"] == len({F.TEST_IMAGE.match(n)["video"]
                                                                                    for n in want})
    assert F.received_names(sy["group"]) == want
    sy["asked"].clear()
    again = _fetch(sy)                                               # resumable: nothing requested anew
    assert again["files"][0]["already"] == N_TEST and again["files"][0]["fetched"] == 0
    assert sy["asked"] and min(s for s, _ in sy["asked"]) >= start_dir   # only the directory and end records


def test_fetch_refuses_a_different_file_and_an_installed_set(synthetic):
    sy = synthetic
    with pytest.raises(SystemExit, match="not reading a different file"):
        F.fetch_images(sy["ref"], sy["group"], fetch=sy["fetch"], size=sy["size"] + 1, check_disk=False,
                       ledger=sy["ledger"], out_dir=sy["live"])
    sy["live"].mkdir()
    (sy["live"] / f"{F.SET_NAME}.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="installed already"):
        _fetch(sy)
    assert not sy["asked"] and not sy["ref"].exists()


def test_received_line_must_be_logged_and_consistent(tmp_path, synthetic):
    with pytest.raises(SystemExit, match="fetch the frames first"):
        F.received_line(tmp_path / "nothing")
    sy = synthetic
    line = _fetch(sy)
    bad = dict(line, names=line["names"][:-1])
    R.log(sy["group"], bad)                                          # a later, inconsistent line is refused
    with pytest.raises(SystemExit, match="disagree"):
        F.received_line(sy["group"])


# ---- the reference-only folder is outside every adapter path -----------------------------------------------------------
def test_reference_only_folder_is_outside_every_adapter_path(tmp_path, monkeypatch):
    from data_engine.adapters.custom import tryp as A
    from tests.test_tryp_adapter import make_raw, run
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts == ("_reference_only", F.SET_NAME)
    for eid, e in ENTRIES.items():
        assert e["source"]["download_group"] == F.GROUP_DIR.name
        never = e["adapter_args"]["never_open"]
        guarded = [F.GROUP_DIR / n for n in never] + [F.GROUP_DIR / "_downloads" / n for n in never]
        assert not [g for g in guarded if F.REF_DIR.is_relative_to(g) or g.is_relative_to(F.REF_DIR)]
        assert not F.REF_DIR.is_relative_to(F.GROUP_DIR / A.TRAIN)
    raw, lst = make_raw(tmp_path)
    before, _ = run(raw, lst, monkeypatch)
    ref = raw / F.REF_DIR.relative_to(F.GROUP_DIR)                  # test frames received beside the training data
    for k in range(2):
        p = ref / "Tryp" / "positive_images" / "test" / "images" / f"{frame(1, 7 + k)}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1360, 1024), (90, 90, 90)).save(p)
    after, _ = run(raw, lst, monkeypatch)                            # the adapter neither reads nor refuses them
    assert [r["relpath"] for r in after] == [r["relpath"] for r in before]
    assert not [r for r in after if Path(r["image"]).relative_to(raw).parts[0] != "Tryp" or "/test/" in r["relpath"]]
    assert sorted(p.relative_to(ref).as_posix() for p in ref.glob(F.IMAGE_GLOB)) == sorted(
        f"Tryp/positive_images/test/images/{frame(1, 7 + k)}.jpg" for k in range(2))


# ---- hashes built, then the frames deleted ----------------------------------------------------------------------------
def test_stager_builds_the_hashes_then_deletes_the_frames(synthetic, tmp_path):
    sy = synthetic
    _fetch(sy)
    names = F.received_names(sy["group"])
    before = dict(B.TEST_SPLIT_SETS)
    staging = tmp_path / "staging"
    s = S.build(staging, 1, sy["ref"], sy["group"], ledger=sy["ledger"])
    assert B.TEST_SPLIT_SETS == before                              # staging never registers (or changes) the set
    assert before.get(F.SET_NAME, F.SPEC) == F.SPEC                  # registered only at the install, with this spec
    npz = staging / f"{F.SET_NAME}.npz"
    assert s["images"] == N_TEST and s["unreadable"] == 0 and s["names_sha256"] == F.names_sha256(names)
    assert s["spec"] == ["images", F.ENTRY, str(sy["ref"]), F.IMAGE_GLOB]
    got = S.check_npz(npz, names)
    assert got["images"] == N_TEST and got["per_group"] == {"test": N_TEST}
    z = np.load(npz, allow_pickle=False)
    assert set(z["ref_set"].tolist()) == {F.SET_NAME} and all(len(r) == 16 and "jpg" not in r for r in z["ref_id"].tolist())
    assert set(z["ref_id"].tolist()) == {B._opaque(F.SET_NAME, n) for n in names}     # keyed by member name, hash only
    assert S.rehash_check(npz, sy["ref"], names) == {"frames_rehashed": N_TEST, "rows_equal": True}
    res = S.delete(npz, sy["ref"], sy["group"], staging)
    assert res["frames_rehashed"] == N_TEST and res["frames"] == N_TEST and res["files_removed"] == N_TEST + 1
    assert res["event"] == "reference_only_deleted" and res["files_left"] == 0
    assert not sy["ref"].exists() and R.files_left(sy["ref"]) == []
    assert (sy["ref"].parent).is_dir()                               # only the set's own folder is removed
    events = [ln["event"] for ln in R.log_lines(sy["group"])]
    assert events == ["reference_only_fetch", "reference_only_deleted"]
    summary = json.loads((staging / f"{F.SET_NAME}.json").read_text())
    assert summary["images_deleted"]["files_left"] == 0 and summary["images"] == N_TEST
    assert S.check_npz(npz, F.received_names(sy["group"]))["images"] == N_TEST   # ids known from the fetch line
    assert npz.exists()                                              # the hashes stay; only raw frames are gone


@pytest.mark.parametrize("problem", ["unexpected_file", "changed_frame", "missing_frame", "no_npz"])
def test_delete_removes_nothing_unless_every_frame_matches_the_npz(synthetic, tmp_path, problem):
    sy = synthetic
    _fetch(sy)
    names = F.received_names(sy["group"])
    staging = tmp_path / "staging"
    S.build(staging, 1, sy["ref"], sy["group"], ledger=sy["ledger"])
    npz = staging / f"{F.SET_NAME}.npz"
    if problem == "unexpected_file":
        (sy["ref"] / "Tryp" / "positive_images" / "test" / "labels").mkdir(parents=True)
        (sy["ref"] / "Tryp" / "positive_images" / "test" / "labels" / "x.txt").write_text("0 1 1 1 1\n")
    elif problem == "changed_frame":
        texture(4242, size=(96, 72)).save(sy["ref"] / names[0], "JPEG")
    elif problem == "missing_frame":
        (sy["ref"] / names[0]).unlink()
    else:
        npz.unlink()
    with pytest.raises((SystemExit, ValueError)):
        S.delete(npz, sy["ref"], sy["group"], staging)
    left = sorted(Path(p).relative_to(sy["ref"]).as_posix() for p in R.files_left(sy["ref"]))
    assert [n for n in names if n in left] == [n for n in names if (problem != "missing_frame" or n != names[0])]
    assert "reference_only_deleted" not in [ln["event"] for ln in R.log_lines(sy["group"])]


# ---- the TEST_SPLIT_SETS entry -----------------------------------------------------------------------------------------
def test_spec_and_entry_code():
    assert F.SPEC == ("images", "tryp_trypanosome_dic", "/home/prachh/work/mmbu/raw/tryp/_reference_only/tryp_test",
                      "Tryp/positive_images/test/images/*.jpg") == S.SPEC
    for code in (F.ENTRY_CODE, S.ENTRY_CODE):
        ns: dict = {}
        exec("SETS = {\n" + code + "\n}", ns)                       # the lines added when the npz is installed
        assert ns["SETS"] == {F.SET_NAME: F.SPEC}
    assert S.STAGING != B.OUT_DIR and F.SET_NAME not in B.REFERENCE_SETS


def test_installed_set_is_registered_and_both_holds_are_lifted():
    """Installed 2026-12-10: the npz was copied into reference_hashes/ first, then the stager's ENTRY_CODE registered the
    set (build_shards, build_msv and train.prepare_data now require it), and both entries' training_hold was lifted after
    build_shards' record path ran against it (stage_tryp_test left; counts in the entries' notes)."""
    from data_engine.build_shards import required_reference_sets
    assert B.TEST_SPLIT_SETS[F.SET_NAME] == F.SPEC == S.SPEC and F.SET_NAME in required_reference_sets()
    assert (B.OUT_DIR / f"{F.SET_NAME}.npz").is_file()
    for e in ENTRIES.values():
        assert "training_hold" not in e and "stage_tryp_test left" in e["notes"]


def test_lookalike_entries_exclude_tryp_itself():
    got = S.lookalike_entries()
    assert not set(got) & set(F.ENTRIES)
    fake = {"x": {"labels": [{"native": "trypanosomes", "target": "t"}], "metadata": {"modality": "light microscopy",
                                                                                      "body_part": "blood"}},
            "y": {"labels": [{"native": "malaria"}], "metadata": {"modality": "light microscopy", "body_part": "blood"}},
            **{i: ENTRIES[i] for i in F.ENTRIES}}
    assert S.lookalike_entries(fake) == ["x"]
