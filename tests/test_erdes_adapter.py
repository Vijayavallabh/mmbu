"""ERDES (erdes_rd_diagnosis, erdes_macular_status): registry entries, ledger rows, the committed training list
(fetch_lists/erdes_split.json), the list builder's rules on a synthetic release (strict cross-task rule, identical
copies, task coverage), and the adapter on a synthetic release (the five training lists, clips encoded with PyAV): only
listed training clips are read, labels come from the folders, the validation and test lists are neither extracted nor
needed, and a validation / test clip or list on disk, a changed list or a duplicate clip stop the run."""
import copy
import io
import json
import shutil
import zlib
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import erdes as m
from data_engine.download import _excluded, _extract_cfg, download_dataset, include_names
from data_engine.fetch_lists import erdes_split
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

IDS = ("erdes_rd_diagnosis", "erdes_macular_status")
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
LISTING = erdes_split.load()


# ---- registry and ledger ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eid", IDS)
def test_registry_entry(eid):
    e = ENTRIES[eid]
    assert validate_entry(e, eid) == []
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "erdes"
    assert e["split"]["use"] == ["train"] and e["adapter_args"]["holdout_frac"] == 0
    lic = e["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and f"Stamp line: '{eid}" in lic["needs_human"]
    refs = {r["filename"]: r for r in e["source"]["download"]}
    assert set(refs) == {"clips.zip", "splits.zip"} and all(r["method"] == "manual" for r in refs.values())
    for name, meta in erdes_split.FILES.items():
        assert refs[name]["bytes"] == meta["bytes"] and refs[name]["md5"] == meta["md5"]
    assert split_phrase(e) == "official training split; no holdout"
    assert e["mmbu_source_risk"] == "possible_source"


def test_label_spaces_are_the_folders():
    diag = [lab["native"] for lab in ENTRIES["erdes_rd_diagnosis"]["labels"]]
    mac = [lab["native"] for lab in ENTRIES["erdes_macular_status"]["labels"]]
    assert set(diag) == {d for d, _ in erdes_split.LEAVES.values()}
    assert set(mac) == {m for _, m in erdes_split.LEAVES.values() if m}
    assert ENTRIES["erdes_rd_diagnosis"]["adapter_args"]["mode"] == "diagnosis"
    assert ENTRIES["erdes_macular_status"]["adapter_args"]["mode"] == "macula"


@pytest.mark.parametrize("eid", IDS)
def test_ledger_row_pending_or_human_stamped(eid):
    row = load_ledger()[eid]
    assert row["terms_hash"] == terms_hash(ENTRIES[eid]) and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    log = download_dataset("erdes_rd_diagnosis", raw_root=tmp_path, dry_run=True)
    assert not log.get("files") and not any(tmp_path.rglob("*.zip"))


# ---- the committed training list -----------------------------------------------------------------------------------
def test_committed_list_is_consistent():
    clips = [c["clip"] for c in LISTING["train_clips"]]
    assert len(clips) == len(set(clips)) == LISTING["counts"]["train"] == 1890
    assert LISTING["counts"]["trainable"] == 1974 and LISTING["counts"]["in_an_eval_list"] == 3407
    dropped = {c for v in LISTING["dropped"].values() for c in v}
    assert not dropped & set(clips) and len(dropped) == 84
    assert sum(LISTING["counts"]["train_per_folder"].values()) == 1890
    assert all(c.rsplit("/", 1)[0] in erdes_split.LEAVES for c in clips)
    lists = sorted(m for m, v in LISTING["split_lists"].items() if v["extracted"])
    assert len(LISTING["split_lists"]) == 15 and lists == sorted(f"splits/{t}/train.csv" for t in erdes_split.TASKS)
    assert all(not v["extracted"] for m, v in LISTING["split_lists"].items() if not m.endswith("/train.csv"))
    members = sorted(["clips/" + c for c in clips] + lists)
    assert members == LISTING["members"] and len(members) == 1895
    assert not [m for m in members if m.endswith(("/val.csv", "/test.csv"))]
    assert LISTING["task_folders"] == {t: list(f) for t, f in erdes_split.TASK_FOLDERS.items()}
    import hashlib
    assert hashlib.sha256("\n".join(members).encode()).hexdigest() == LISTING["sha256_of_names"]
    for t, rows in erdes_split.EXPECTED["task_rows"].items():
        assert tuple(sum(LISTING["tasks"][t][s].values()) for s in erdes_split.SPLITS) == rows


def test_extract_rules_take_only_the_list():
    cfg = _extract_cfg("erdes")      # member lists reviewed at the intake of 2026-12-11 (fetch_config MEMBER REVIEW)
    assert cfg["manual_reviewed"] is True and cfg["include_from"] == "fetch_lists/erdes_split.json"
    assert include_names(cfg) == frozenset(LISTING["members"])
    assert not [n for n in include_names(cfg) if n.startswith("splits/") and not n.endswith("/train.csv")]
    assert not any(_excluded(m, cfg["exclude"]) for m in LISTING["members"])
    assert all(_excluded(f"splits/{t}/{s}.csv", cfg["exclude"]) for t in erdes_split.TASKS for s in ("val", "test"))


# ---- synthetic release -------------------------------------------------------------------------------------------------
W, H, N = 64, 48, 9
NORMAL, PVD = "Non_Retinal_Detachment/Normal", "Non_Retinal_Detachment/Posterior_Vitreous_Detachment"
BIL, MDTD = "Retinal_Detachment/Macula_Detached/Bilateral", "Retinal_Detachment/Macula_Detached/TD"
MIND, MITD = "Retinal_Detachment/Macula_Intact/ND", "Retinal_Detachment/Macula_Intact/TD"
CLIPS = {  # clip -> seed of its content (equal seeds = byte-identical copies)
    f"{NORMAL}/1_00001.mp4": 1, f"{NORMAL}/1_00002.mp4": 2, f"{NORMAL}/1_00003.mp4": 3,
    f"{NORMAL}/1_00004.mp4": 2,        # copy of 00002, which is a test clip of normal_vs_pvd -> dropped
    f"{NORMAL}/1_00005.mp4": 5, f"{PVD}/2_00001.mp4": 5,         # Normal / PVD copies: label conflict -> both dropped
    f"{PVD}/2_00002.mp4": 6, f"{PVD}/2_00003.mp4": 7,            # 2_00003 is a validation clip of pvd_vs_rd
    f"{BIL}/3_00001.mp4": 8, f"{MDTD}/4_00001.mp4": 9,
    f"{MIND}/5_00001.mp4": 10, f"{MITD}/6_00001.mp4": 10,        # MI ND / MI TD copies: same labels -> first kept
    f"{MITD}/6_00002.mp4": 11,
}
EVAL = {("normal_vs_pvd", f"{NORMAL}/1_00002.mp4"): "test", ("pvd_vs_rd", f"{PVD}/2_00003.mp4"): "val"}
TASK_LEAVES = {"non_rd_vs_rd": set(erdes_split.LEAVES), "macula_detached_vs_intact": {BIL, MDTD, MIND, MITD},
               "normal_vs_pvd": {NORMAL, PVD}, "normal_vs_rd": {NORMAL, BIL, MDTD, MIND, MITD},
               "pvd_vs_rd": {PVD, BIL, MDTD, MIND, MITD}}


def _video(path: Path, seed: int) -> None:
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 2_000_000
        for i in range(N):
            a = np.random.default_rng(seed * 100 + i).integers(0, 255, (H, W, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(a, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 25)
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _lists() -> dict[str, dict[str, bytes]]:
    out = {}
    for task, leaves in TASK_LEAVES.items():
        rows = {s: ["path,label"] for s in erdes_split.SPLITS}
        for clip in sorted(CLIPS):
            leaf = clip.rsplit("/", 1)[0]
            if leaf in leaves:
                rows[EVAL.get((task, clip), "train")].append(f"{clip},{erdes_split.TASK_LABEL[task](leaf)}")
        out[task] = {s: ("\n".join(r) + "\n").encode() for s, r in rows.items()}
    return out


def _cd(files: dict[str, bytes]) -> list[dict]:
    return [{"name": n, "size": len(b), "crc": f"{zlib.crc32(b):08x}"} for n, b in sorted(files.items())]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    """(raw, listing path, clip bytes): every clip encoded once per seed, copies byte-identical; only the clips that the
    builder keeps and the five training lists are 'extracted' into raw, as --local does with include_from."""
    tmp = tmp_path_factory.mktemp("erdes")
    enc = tmp / "enc"
    data = {}
    for clip, seed in CLIPS.items():
        p = enc / f"{seed}.mp4"
        if not p.exists():
            _video(p, seed)
        data[clip] = p.read_bytes()
    lists = _lists()
    sdir = tmp / "lists"
    for t, by in lists.items():
        for s, b in by.items():
            (sdir / t).mkdir(parents=True, exist_ok=True)
            (sdir / t / f"{s}.csv").write_bytes(b)
    splits_cd = _cd({f"splits/{t}/{s}.csv": b for t, by in lists.items() for s, b in by.items()})
    listing = erdes_split.build(_cd({"clips/" + c: b for c, b in data.items()}), splits_cd, sdir, expected=None)
    raw = tmp / "raw"
    for member in listing["members"]:
        out = raw / member
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data[member[len("clips/"):]] if member.startswith("clips/")
                        else (sdir / member[len("splits/"):]).read_bytes())
    lpath = tmp / "listing.json"
    lpath.write_text(json.dumps(listing))
    return raw, lpath, data


def test_builder_rules(release):
    _, lpath, _ = release
    listing = json.loads(lpath.read_text())
    kept = [c["clip"] for c in listing["train_clips"]]
    assert kept == sorted([f"{NORMAL}/1_00001.mp4", f"{NORMAL}/1_00003.mp4", f"{PVD}/2_00002.mp4", f"{BIL}/3_00001.mp4",
                           f"{MDTD}/4_00001.mp4", f"{MIND}/5_00001.mp4", f"{MITD}/6_00002.mp4"])
    assert listing["dropped"] == {"identical_to_eval_clip": [f"{NORMAL}/1_00004.mp4"],
                                  "label_conflict_copies": [f"{NORMAL}/1_00005.mp4", f"{PVD}/2_00001.mp4"],
                                  "duplicate_copy": [f"{MITD}/6_00001.mp4"]}
    assert listing["counts"]["in_an_eval_list"] == 2
    assert [m for m in listing["members"] if m.startswith("splits/")] == sorted(f"splits/{t}/train.csv"
                                                                                for t in erdes_split.TASKS)


def test_builder_refuses_lists_that_do_not_cover_their_folders(tmp_path):
    """The adapter derives the training set from the train lists through TASK_FOLDERS; a task whose lists leave out a
    clip of its folders would break that, so the build refuses it."""
    lists = _lists()
    lists["normal_vs_pvd"]["train"] = b"".join(line + b"\n" for line in lists["normal_vs_pvd"]["train"].splitlines()
                                              if not line.startswith(f"{NORMAL}/1_00003.mp4".encode()))
    cd = _cd({f"splits/{t}/{s}.csv": b for t, by in lists.items() for s, b in by.items()})
    for t, by in lists.items():
        for s, b in by.items():
            (tmp_path / t).mkdir(exist_ok=True)
            (tmp_path / t / f"{s}.csv").write_bytes(b)
    clips_cd = _cd({"clips/" + c: b"x" * (i + 1) for i, c in enumerate(sorted(CLIPS))})
    with pytest.raises(erdes_split.ListError, match="not exactly by the tasks covering its folder"):
        erdes_split.build(clips_cd, cd, tmp_path, expected=None)


def test_builder_refuses_a_list_that_differs_from_the_record(release, tmp_path):
    lists = _lists()
    cd = _cd({f"splits/{t}/{s}.csv": b for t, by in lists.items() for s, b in by.items()})
    for t, by in lists.items():
        for s, b in by.items():
            (tmp_path / t).mkdir(exist_ok=True)
            (tmp_path / t / f"{s}.csv").write_bytes(b)
    (tmp_path / "pvd_vs_rd" / "train.csv").write_bytes(b"path,label\n")
    with pytest.raises(erdes_split.ListError, match="differs from the splits.zip member"):
        erdes_split.split_lists(cd, tmp_path)


def _entry(eid: str, lpath: Path) -> dict:
    e = copy.deepcopy(ENTRIES[eid])
    e["adapter_args"]["split_list"] = str(lpath)
    return e


def test_adapter_diagnosis_and_macula(release, tmp_path):
    raw, lpath, _ = release
    stats = Counter()
    recs = list(iter_dataset(_entry("erdes_rd_diagnosis", lpath), raw, tmp_path / "w1", stats, source="raw"))
    by_clip = Counter(r["relpath"].split("#")[0] for r in recs)
    assert set(by_clip.values()) == {3} and len(by_clip) == 7
    labels = {r["relpath"].split("#")[0]: r["labels"] for r in recs}
    assert labels[f"clips/{NORMAL}/1_00001.mp4"] == ["Normal"]
    assert labels[f"clips/{PVD}/2_00002.mp4"] == ["Posterior_Vitreous_Detachment"]
    assert labels[f"clips/{MIND}/5_00001.mp4"] == ["Retinal_Detachment"]
    assert {r["official_split"] for r in recs} == {"train"} and {r["split"] for r in recs} == {"train"}
    assert recs[0]["group"] == Path(recs[0]["relpath"].split("#")[0]).stem and recs[0]["size"] == [W, H]
    assert stats["clips_sha256_distinct"] == 7
    mstats = Counter()
    mrecs = list(iter_dataset(_entry("erdes_macular_status", lpath), raw, tmp_path / "w2", mstats, source="raw"))
    mlabels = Counter(r["labels"][0] for r in mrecs)
    assert mlabels == {"Macula_Detached": 6, "Macula_Intact": 6} and mstats["skip:not_in_label_space"] == 3
    assert {r["image"] for r in mrecs} <= {r["image"] for r in recs}     # both entries read the same frame files


def test_adapter_refuses_an_eval_clip_on_disk(release, tmp_path):
    raw, lpath, data = release
    bad = tmp_path / "raw"
    shutil.copytree(raw, bad)
    (bad / "clips" / PVD / "2_00003.mp4").write_bytes(data[f"{PVD}/2_00003.mp4"])     # a validation clip
    with pytest.raises(AdapterError, match="not training clips"):
        list(iter_dataset(_entry("erdes_rd_diagnosis", lpath), bad, tmp_path / "w", Counter(), source="raw"))


def test_adapter_refuses_a_changed_list(release, tmp_path):
    raw, lpath, _ = release
    bad = tmp_path / "raw"
    shutil.copytree(raw, bad)
    p = bad / "splits" / "normal_vs_rd" / "train.csv"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(AdapterError, match="differs from the list read at registration"):
        list(iter_dataset(_entry("erdes_rd_diagnosis", lpath), bad, tmp_path / "w", Counter(), source="raw"))


def test_adapter_needs_no_validation_or_test_list_and_refuses_one_on_disk(release, tmp_path):
    raw, lpath, _ = release
    assert sorted(p.name for p in (raw / "splits").rglob("*.csv")) == ["train.csv"] * 5
    bad = tmp_path / "raw"
    shutil.copytree(raw, bad)
    (bad / "splits" / "pvd_vs_rd" / "val.csv").write_bytes(b"path,label\n")
    with pytest.raises(AdapterError, match="not extracted lists"):
        list(iter_dataset(_entry("erdes_rd_diagnosis", lpath), bad, tmp_path / "w", Counter(), source="raw"))


def test_adapter_refuses_identical_training_clips(release, tmp_path):
    raw, lpath, data = release
    bad = tmp_path / "raw"
    shutil.copytree(raw, bad)
    listing = json.loads(lpath.read_text())
    target = bad / "clips" / NORMAL / "1_00003.mp4"
    src = data[f"{NORMAL}/1_00001.mp4"]
    target.write_bytes(src)
    for c in listing["train_clips"]:                     # the sizes still match: only the sha256 check can see it
        if c["clip"] == f"{NORMAL}/1_00003.mp4":
            c["bytes"] = len(src)
    lp = tmp_path / "listing.json"
    lp.write_text(json.dumps(listing))
    with pytest.raises(AdapterError, match="byte-identical"):
        list(iter_dataset(_entry("erdes_rd_diagnosis", lp), bad, tmp_path / "w", Counter(), source="raw"))


# ---- the intake of 2026-12-11 (worktree w2u-erdes): the drop, the raw folder and the caches, in numbers ------------
RAW = Path("/home/prachh/work/mmbu/raw/erdes")
HF_REPO, HF_REVISION = "jvv7/mmbu-user", "2075eac0cbc9ada9ae1ecbec43c56dd9a8014704"
LFS_SHA256 = {"clips.zip": "2c5bc3b5437c94341bf2bebfc53403abb1fdcfba7a07108d7c3528c71dc0da47",
              "splits.zip": "354a698c37fbe3ded1eed3fcb1d2c5432b888f6d2685c11b81839a20a145997e"}


def test_real_drop_matches_the_registry_and_the_hf_lfs_record():
    """The placement line of raw/erdes/download_log.jsonl (kept after a raw release): both files from the pinned revision
    of the user's HF mirror, bytes and md5 equal to the registry refs, sha256 equal to the repo's LFS sha256."""
    log = RAW / "download_log.jsonl"
    if not log.is_file():
        pytest.skip("ERDES not placed on this machine")
    lines = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    placed = [x for x in lines if x.get("method") == "hf_mirror_placement" and not x.get("problems")]
    assert placed and all(x["repo"] == HF_REPO and x["revision"] == HF_REVISION for x in placed)
    files = {f["file"]: f for x in placed for f in x["files"] if f.get("placed")}
    assert set(files) == set(erdes_split.FILES)
    for name, meta in erdes_split.FILES.items():
        f = files[name]
        assert f["bytes"] == meta["bytes"] and f["md5"] == meta["md5"]
        assert f["sha256"] == f["lfs_sha256"] == LFS_SHA256[name] and f["revision"] == HF_REVISION
    local = [x for x in lines if x.get("method") == "local" and any(f.get("extracted") for f in x.get("files", []))]
    assert local and not local[-1]["flags"]
    done = {f["file"]: f for f in local[-1]["files"]}
    assert {n: (done[n]["sha256"], done[n]["written"]) for n in done} == {
        "clips.zip": (LFS_SHA256["clips.zip"], 1890), "splits.zip": (LFS_SHA256["splits.zip"], 5)}


def test_real_raw_holds_only_the_training_members():
    """--local wrote exactly the 1,890 training clips (names and sizes) and the five training lists: no validation or
    test clip of any task and no validation or test list is on disk."""
    if not (RAW / "clips").is_dir():
        pytest.skip("ERDES raw not on disk (not placed, or released after compaction)")
    clips = {p.relative_to(RAW / "clips").as_posix(): p.stat().st_size for p in (RAW / "clips").rglob("*") if p.is_file()}
    assert clips == {c["clip"]: int(c["bytes"]) for c in LISTING["train_clips"]}
    lists = sorted(p.relative_to(RAW).as_posix() for p in (RAW / "splits").rglob("*") if p.is_file())
    assert lists == sorted(m for m, v in LISTING["split_lists"].items() if v["extracted"])
    assert {p.name for p in RAW.iterdir()} - {"_derived"} == {"_downloads", "clips", "download_log.jsonl", "splits"}


def _check_counts(e: dict, recs: list[dict]) -> None:
    vc = e["adapter_args"]["verified_counts"]
    assert dict(Counter(r["split"] for r in recs)) == vc["records"]
    assert {s: len({r["group"] for r in recs if r["split"] == s}) for s in vc["groups"]} == vc["groups"]
    for lab in e["labels"]:                               # records holding each label, per split
        assert dict(Counter(r["split"] for r in recs if r["labels"] == [lab["native"]])) == vc[lab["native"]]
    assert {r["official_split"] for r in recs} == {"train"} and all(len(r["labels"]) == 1 for r in recs)
    by_clip = Counter(r["relpath"].split("#")[0] for r in recs)
    assert set(by_clip.values()) == {e["adapter_args"]["frames_per_clip"]}
    clip_label = {r["relpath"].split("#")[0]: r["labels"][0] for r in recs}
    assert dict(Counter(clip_label.values())) == vc["clips"]
    assert all(r["group"] == Path(r["relpath"].split("#")[0]).stem for r in recs)
    want = {"clips/" + c["clip"] for c in LISTING["train_clips"]
            if erdes_split.LEAVES[c["clip"].rsplit("/", 1)[0]][0 if e["adapter_args"]["mode"] == "diagnosis" else 1]}
    assert set(by_clip) == want and len(want) == sum(vc["groups"].values())
    for r in recs:                                        # the label is the clip's folder
        assert r["labels"] == [m.clip_label(r["relpath"].split("#")[0][len("clips/"):], e["adapter_args"]["mode"])]


@pytest.mark.parametrize("eid", IDS)
def test_real_adapter_matches_verified_counts(eid):
    """The adapter on the raw folder (all of its checks: lists, clips, sizes, no two clips byte-identical)."""
    if not (RAW / "clips").is_dir():
        pytest.skip("ERDES raw not on disk (not placed, or released after compaction)")
    stats = Counter()
    recs = list(iter_dataset(ENTRIES[eid], RAW, None, stats, source="raw"))
    assert not stats["invalid_records"] and stats["clips_sha256_distinct"] == 1890
    _check_counts(ENTRIES[eid], recs)


@pytest.mark.parametrize("eid", IDS)
def test_real_cache_matches_verified_counts(eid):
    from data_engine.adapters.core import compact_root
    cache = compact_root() / eid
    if not (cache / "records.jsonl").is_file():
        pytest.skip("ERDES cache not built")
    recs = [json.loads(x) for x in (cache / "records.jsonl").read_text().splitlines()]
    _check_counts(ENTRIES[eid], recs)
    manifest = json.loads((cache / "manifest.json").read_text())
    assert not manifest.get("errors")
