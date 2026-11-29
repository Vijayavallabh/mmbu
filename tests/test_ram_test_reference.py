"""The official validation and test images of RAM-W600 and RAM-H1200-v1 as the reference set ram_test (docs/compliance.md
section 4, user approval 2026-11-28), on synthetic listings, images and caches (no network, no registry entry of the
RAM builder's branch): the names-only selection (validation and test whole images only, never a mask, score file, joint
crop or training file; layout drift raises), the gate (approved ledger rows, pinned revisions), the read-only fetch
(exactly the selected names, cache inside the reference-only folder, sizes and sha256 equal to the listing, nothing
written below HF_HOME, every run logged), the deletion check, the 'images' kind on the reference-only layout and the npz
checks, the crop-tolerant matcher (a RAM-W600-style crop found inside a RAM-H1200-style radiograph at scale 0.857 and
mirrored, a shifted re-crop found by the same-scale search, unrelated images not matched), and the drop list (whole
patient groups, from every entry of the release)."""
import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

import data_engine.decontam.build_reference_hashes as B
from data_engine.decontam import stage_ram_test as S
from data_engine.decontam.hashing import DIHEDRAL
from data_engine.fetch_lists import ram_test_reference as F
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import terms_hash

W_REPO, H_REPO = F.RELEASES["RAM-W600"]["repo"], F.RELEASES["RAM-H1200-v1"]["repo"]
SMALL = {"RAM-W600": {"seg": {"train": 3, "val": 2, "test": 2}, "ero": {"train": 3, "val": 1, "test": 2}},
         "RAM-H1200-v1": {"seg": {"train": 2, "val": 1, "test": 2}}}
W_SEG = {"train": ["0001_0001_L", "0002_0001_R", "EXT_0001_0001_L"], "val": ["0003_0001_L", "EXT_0002_0001_R"],
         "test": ["0004_0001_R", "0005_0002_L"]}
W_ERO = {"train": ["0001_0001_L", "0006_0001_L", "0007_0001_R"], "val": ["0004_0001_R"],
         "test": ["0008_0001_L", "0003_0001_L"]}
H_SEG = {"train": ["JP_HMCRD_P0001_20200101_0001_L", "JP_SCGH_P0002_20200101_0002_R"],
         "val": ["JP_HMCRD_P0003_20210101_0003_L"],
         "test": ["JP_SARC_P0004_20210101_0004_R", "JP_HMCRD_P0005_20220101_0005_L"]}
W_JOINTS = ("DistalRadius", "DistalUlna", "Lunate", "Metacarpal1st", "Scaphoid", "Trapzium")
H_BE, H_JSN = ("CMC-T", "IP", "MCP-I"), ("CMC-M", "MCP-I", "SC")


# ---- names-only selection -------------------------------------------------------------------------------------------
def _w_files(seg=None, ero=None, extra=()) -> list[str]:
    """RAM-W600 repo file names laid out like the release: images of every split in one folder per task, masks and joint
    crops below split folders, label and metadata files."""
    seg, ero = seg or W_SEG, ero or W_ERO
    out = [".gitattributes", "README.md", "Metadata.xlsx", "JointBE_SvdH_GT.json", "JointLocationDetection/coco.json"]
    for s, ids in seg.items():
        out += [f"BoneSegmentation/masks/{s}/{i}.npy" for i in ids] + [f"BoneSegmentation/images/{i}.bmp" for i in ids]
    for s, ids in ero.items():
        out += [f"SvdHBEScoreClassification/{s}/{i}/{j}.bmp" for i in ids for j in W_JOINTS]
        out += [f"JointLocationDetection/images/{i}.bmp" for i in ids]
    return sorted(set(out) | set(extra))


def _h_files(seg=None, be_drop=None) -> list[str]:
    seg = seg or H_SEG
    out = ["README.md", "Metadata.xlsx", "Segmentation/coco_train.json"]
    for s, ids in seg.items():
        out += [f"Segmentation/{s}/{i}.bmp" for i in ids]
        out += [f"SvdH_Scoring/SvdH_BE_Scoring/{s}/{i}/{j}.bmp" for i in ids for j in H_BE if i != be_drop]
        out += [f"SvdH_Scoring/SvdH_JSN_Scoring/{s}/{i}/{j}.bmp" for i in ids for j in H_JSN]
    return sorted(out)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(F, "EXPECTED", copy.deepcopy(SMALL))


def test_selection_is_the_val_test_whole_images_only(small):
    sel = F.select({"RAM-W600": _w_files(), "RAM-H1200-v1": _h_files()})
    w, h = sel["RAM-W600"], sel["RAM-H1200-v1"]
    assert sorted(w) == sorted([f"BoneSegmentation/images/{i}.bmp" for s in ("val", "test") for i in W_SEG[s]]
                               + [f"JointLocationDetection/images/{i}.bmp" for s in ("val", "test") for i in W_ERO[s]])
    assert sorted(h) == sorted(f"Segmentation/{s}/{i}.bmp" for s in ("val", "test") for i in H_SEG[s])
    names = F.member_names(sel)
    assert len(names) == 7 + 3 and all(F.is_member(n) for n in names)
    assert not [n for n in names if n.endswith((".npy", ".json", ".xlsx")) or "Scoring" in n or "/train/" in n
                or any(f"/{i}.bmp" in n for i in W_SEG["train"] + W_ERO["train"] + H_SEG["train"])]
    assert F.counts(sel) == {"RAM-W600": {"ero/test": 2, "ero/val": 1, "external": 1, "seg/test": 2, "seg/val": 2},
                             "RAM-H1200-v1": {"external": 0, "seg/test": 2, "seg/val": 1}}
    assert w["BoneSegmentation/images/0004_0001_R.bmp"] == {"task": "seg", "split": "test"}
    assert w["JointLocationDetection/images/0004_0001_R.bmp"] == {"task": "ero", "split": "val"}
    for bad in ("RAM-W600/BoneSegmentation/masks/val/0003_0001_L.npy", "RAM-H1200-v1/Segmentation/train/x.bmp",
                "RAM-W600/SvdHBEScoreClassification/val/0004_0001_R/Lunate.bmp", "RAM-H1200-v1/Metadata.xlsx",
                "other/Segmentation/val/JP_HMCRD_P0003_20210101_0003_L.bmp"):
        assert not F.is_member(bad)


@pytest.mark.parametrize("w,h,match", [
    (_w_files(extra=["BoneSegmentation/masks/val/0009_0001_L.npy"]), _h_files(), "per task and split"),
    ([f for f in _w_files() if f != "BoneSegmentation/images/0005_0002_L.bmp"], _h_files(), "not in the listing"),
    (_w_files(seg={**W_SEG, "test": ["0004_0001_R", "0002_0002_L"]}), _h_files(), "patient occurs"),
    (_w_files(), _h_files(be_drop="JP_SARC_P0004_20210101_0004_R"), "different identifiers"),
    (_w_files(), _h_files(seg={**H_SEG, "test": ["JP_HMCRD_P0001_20230101_0009_R", H_SEG["test"][1]]}), "occurs"),
])
def test_selection_refuses_drift(small, w, h, match):
    with pytest.raises(ValueError, match=match):
        F.select({"RAM-W600": w, "RAM-H1200-v1": h})


# ---- gate, listing, fetch ---------------------------------------------------------------------------------------------
def _entries() -> dict:
    """Synthetic registry entries of the five RAM entries (the fields the gate reads), pinning the RELEASES revisions."""
    out = {}
    for rel, r in F.RELEASES.items():
        for eid in r["entries"]:
            out[eid] = {"id": eid, "name": f"{rel} {eid}", "license": {"terms": "CC BY-NC-SA 4.0", "tier": "B",
                                                                       "url": "https://creativecommons.org/"},
                        "source": {"url": f"https://huggingface.co/datasets/{r['repo']}", "download_group": r["group"],
                                   "download": [{"method": "hf", "ref": r["repo"], "revision": r["revision"]}]}}
    return out


def _ledger(entries: dict, status: str = "approved") -> dict:
    return {eid: {"dataset_id": eid, "status": status, "approved_by": "x", "approved_date": "2026-11-28",
                  "terms_hash": terms_hash(e)} for eid, e in entries.items()}


def test_gate_needs_approved_rows_and_the_pinned_revisions():
    entries = _entries()
    got = F.gate(_ledger(entries), entries)
    assert got == {eid: terms_hash(e) for eid, e in entries.items()} and set(got) == set(F.ENTRIES)
    with pytest.raises(ComplianceError):
        F.gate(_ledger(entries, "pending"), entries)
    moved = copy.deepcopy(entries)
    moved["ram_h1200_jsn_score"]["source"]["download"][0]["revision"] = "0" * 40
    with pytest.raises(SystemExit, match="pins"):
        F.gate(_ledger(moved), moved)
    with pytest.raises(ComplianceError):                       # no ledger row / registry entry for one entry
        F.gate({k: v for k, v in _ledger(entries).items() if k != "ram_h1200_hand_bones"}, entries)


def _payload(path: str) -> bytes:
    return f"bitmap {path}".encode() * 3


class _Api:
    """HfApi.dataset_info stand-in: names, sizes and LFS sha256 of synthetic repos."""

    def __init__(self, answer: str | None = None, no_sha: str | None = None):
        self.answer, self.no_sha, self.calls = answer, no_sha, []

    def dataset_info(self, repo, revision=None, files_metadata=False):
        self.calls.append((repo, revision, files_metadata))
        files = _w_files() if repo == W_REPO else _h_files()
        sib = [type("S", (), {"rfilename": f, "size": len(_payload(f)),
                              "lfs": None if f == self.no_sha else {"sha256": hashlib.sha256(_payload(f)).hexdigest()}})
               for f in files]
        return type("I", (), {"sha": self.answer or revision, "siblings": sib})


def _snapshot(log: list, extra_file: str | None = None, hf_home: Path | None = None):
    """snapshot_download stand-in: writes exactly the allowed names (and the download metadata) below local_dir."""
    def snap(repo, repo_type, revision, local_dir, cache_dir, allow_patterns, max_workers):
        log.append({"repo": repo, "repo_type": repo_type, "revision": revision, "local_dir": local_dir,
                    "cache_dir": cache_dir, "allow": list(allow_patterns)})
        for p in allow_patterns:
            (local_dir / p).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / p).write_bytes(_payload(p))
            meta = local_dir / ".cache" / "huggingface" / "download" / f"{p}.metadata"
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text("commit\netag\n")
        if extra_file:
            (local_dir / extra_file).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / extra_file).write_bytes(b"x")
        if hf_home is not None:
            leak = hf_home / "hub" / f"datasets--{repo.replace('/', '--')}" / "blobs" / "abc"
            leak.parent.mkdir(parents=True, exist_ok=True)
            leak.write_bytes(b"x")
    return snap


def test_listing_checks_the_revision_and_the_lfs_sha(small):
    entries = _entries()
    lst = F.listing(_Api(), _ledger(entries), entries)
    assert set(lst) == {"RAM-W600", "RAM-H1200-v1"} and len(lst["RAM-W600"]["files"]) == 7
    assert lst["RAM-W600"]["gated"] == {e: terms_hash(entries[e]) for e in F.RELEASES["RAM-W600"]["entries"]}
    f = lst["RAM-H1200-v1"]["files"]["Segmentation/val/JP_HMCRD_P0003_20210101_0003_L.bmp"]
    assert f == {"task": "seg", "split": "val", "bytes": len(_payload("Segmentation/val/JP_HMCRD_P0003_20210101_0003_L.bmp")),
                 "sha256": hashlib.sha256(_payload("Segmentation/val/JP_HMCRD_P0003_20210101_0003_L.bmp")).hexdigest()}
    with pytest.raises(SystemExit, match="answered revision"):
        F.listing(_Api(answer="f" * 40), _ledger(entries), entries)
    with pytest.raises(SystemExit, match="LFS sha256"):
        F.listing(_Api(no_sha="BoneSegmentation/images/0003_0001_L.bmp"), _ledger(entries), entries)


def test_fetch_requests_exactly_the_selection_and_logs(small, tmp_path, monkeypatch):
    entries, calls = _entries(), []
    group = tmp_path / "ram_reference"
    ref = group / "_reference_only" / "ram_test"
    monkeypatch.setattr(F, "hf_home", lambda: tmp_path / "hf_home")
    line = F.fetch(ref, group, _Api(), _ledger(entries), entries, snapshot=_snapshot(calls), check_disk=False,
                   registry_note="synthetic")
    assert [c["repo"] for c in calls] == [W_REPO, H_REPO] and all(c["repo_type"] == "dataset" for c in calls)
    assert all(Path(c["cache_dir"]).is_relative_to(ref) and Path(c["local_dir"]).is_relative_to(ref) for c in calls)
    sel = F.load_selection(group / "_fetch" / F.MEMBERS.name)
    assert calls[0]["allow"] == sorted(sel["RAM-W600"]) and calls[1]["allow"] == sorted(sel["RAM-H1200-v1"])
    assert F.images_on_disk(ref) == F.member_names(sel) and line["names_count"] == line["images_on_disk"] == 10
    assert line["event"] == "reference_only_fetch" and line["method"] == "reference_only" and line["approval"] == F.APPROVAL
    assert line["hf_home_files_written"] == 0 and line["flags"] == [] and line["gate_registry"] == "synthetic"
    assert line["releases"]["RAM-W600"]["gated"] == {e: terms_hash(entries[e]) for e in F.RELEASES["RAM-W600"]["entries"]}
    logged = [json.loads(x) for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert logged[-1]["names_sha256"] == hashlib.sha256("\n".join(F.member_names(sel)).encode()).hexdigest()
    assert {f["file"] for f in line["files"]} == set(F.member_names(sel))


def test_fetch_refuses_extra_files_and_cache_writes_outside(small, tmp_path, monkeypatch):
    entries = _entries()
    monkeypatch.setattr(F, "hf_home", lambda: tmp_path / "hf_home")
    ref = tmp_path / "g" / "_reference_only" / "ram_test"
    with pytest.raises(SystemExit, match="unexpected"):
        F.fetch(ref, tmp_path / "g", _Api(), _ledger(entries), entries,
                snapshot=_snapshot([], extra_file="BoneSegmentation/masks/val/0003_0001_L.npy"), check_disk=False)
    ref2 = tmp_path / "h" / "_reference_only" / "ram_test"
    with pytest.raises(SystemExit, match="written below"):
        F.fetch(ref2, tmp_path / "h", _Api(), _ledger(entries), entries,
                snapshot=_snapshot([], hf_home=tmp_path / "hf_home"), check_disk=False)
    last = json.loads((tmp_path / "h" / "download_log.jsonl").read_text().splitlines()[-1])
    assert last["hf_home_files_written"] == 2 and last["flags"]


def test_verify_checks_sizes_and_sha256(small, tmp_path):
    entries = _entries()
    lst = F.listing(_Api(), _ledger(entries), entries)
    F.download(lst, tmp_path / "ref", snapshot=_snapshot([]))
    assert len(F.verify(lst, tmp_path / "ref")) == 10
    victim = tmp_path / "ref" / "RAM-H1200-v1" / "Segmentation" / "val" / "JP_HMCRD_P0003_20210101_0003_L.bmp"
    victim.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="differ"):
        F.verify(lst, tmp_path / "ref")


def test_files_written_since_counts_only_places_a_download_could_use(tmp_path):
    home = tmp_path / "hf"
    for rel in ("xet/logs/a.log", "hub/datasets--other--repo/blobs/b", "datasets/c", "token"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("x")
    assert F.files_written_since(home, 0) == []
    for rel in ("hub/datasets--TokyoTechMagicYang--RAM-W600/blobs/d", "blobs/ab/e", "hub/blobs/f", "xet/chunks/g"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("x")
    assert len(F.files_written_since(home, 0)) == 4 and F.files_written_since(home, 4e9) == []


def test_confirm_deleted_refuses_left_files_and_logs(tmp_path):
    group = tmp_path / "ram_reference"
    ref = group / "_reference_only" / "ram_test"
    meta = ref / "RAM-W600" / ".cache" / "huggingface" / "download" / "x.metadata"
    meta.parent.mkdir(parents=True)
    meta.write_text("x")
    with pytest.raises(SystemExit, match="left"):
        F.confirm_deleted(ref, group)
    meta.unlink()
    line = F.confirm_deleted(ref, group)
    assert line["event"] == "reference_only_deleted" and line["files_left"] == 0 and line["dataset_id"] == F.ENTRY
    events = [json.loads(x)["event"] for x in (group / "download_log.jsonl").read_text().splitlines()]
    assert events == ["reference_only_files_left", "reference_only_deleted"]


def test_reference_only_folder_is_outside_both_releases_raw_folders():
    raw = S.RAW
    for r in F.RELEASES.values():
        assert not F.REF_DIR.is_relative_to(raw / r["group"])
    assert F.REF_DIR.relative_to(F.GROUP_DIR).parts[0] == "_reference_only"
    assert S.SPEC == ("images", F.ENTRY, str(F.REF_DIR), F.IMAGE_GLOB)
    assert not S.W_SNAP.resolve().is_relative_to(F.GROUP_DIR) and not S.H_SNAP.resolve().is_relative_to(F.GROUP_DIR)


# ---- the hash set on the reference-only layout ------------------------------------------------------------------------
def _ref_images(ref: Path, sel: dict) -> None:
    for k, n in enumerate(F.member_names(sel)):
        (ref / n).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_radiograph(300 + k, (96, 96))).save(ref / n)


def test_images_kind_keys_by_path_and_checks(small, tmp_path):
    sel = F.select({"RAM-W600": _w_files(), "RAM-H1200-v1": _h_files()})
    ref, out = tmp_path / "ref", tmp_path / "out"
    _ref_images(ref, sel)
    meta = ref / "RAM-W600" / ".cache" / "huggingface" / "download" / "BoneSegmentation" / "images" / "x.bmp.metadata"
    meta.parent.mkdir(parents=True)
    meta.write_text("never hashed")
    before = dict(B.TEST_SPLIT_SETS)
    res = B.build_test_split_spec(S.SET_NAME, ("images", F.ENTRY, str(ref), F.IMAGE_GLOB), out_dir=out, workers=1)
    assert B.TEST_SPLIT_SETS == before and res["images"] == res["files"] == 10 and res["unreadable"] == 0
    npz = out / f"{S.SET_NAME}.npz"
    got = S.check_npz(npz, sel)
    assert got["images"] == 10 and got["per_release"] == {"RAM-W600": 7, "RAM-H1200-v1": 3}
    assert got["variant_rows"]["raw"] == 10 and all(got["variant_rows"][f"raw@{op}"] == 10 for op in DIHEDRAL)
    assert S.rehash_check(npz, ref, sel) == {"images_rehashed": 10, "rows_equal": True}
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "bmp" not in r for r in z["ref_id"].tolist())
    one = {rel: dict(list(p.items())[:1]) for rel, p in sel.items()}
    with pytest.raises(ValueError, match="unexpected"):
        S.check_npz(npz, one)


def test_build_refuses_the_live_reference_dir(monkeypatch, tmp_path):
    members = tmp_path / "m.json"
    members.write_text(json.dumps({"releases": {}, "counts": {}, "names_sha256": "x",
                                   "files": {"RAM-W600": {"BoneSegmentation/images/0003_0001_L.bmp":
                                                          {"task": "seg", "split": "val"}}}}))
    monkeypatch.setattr(F, "MEMBERS", members)
    with pytest.raises(SystemExit, match="staging only"):
        S.build(B.OUT_DIR)


def test_entry_code_is_the_staged_spec():
    assert eval("{" + S.ENTRY_CODE + "}") == {S.SET_NAME: S.SPEC}                   # noqa: S307 (our own literal)
    assert S.STAGING != B.OUT_DIR and S.SET_NAME not in B.REFERENCE_SETS
    assert B.TEST_SPLIT_SETS.get(S.SET_NAME, S.SPEC) == S.SPEC


# ---- crop-tolerant matcher -----------------------------------------------------------------------------------------------
def _radiograph(seed: int, shape=(700, 420)) -> np.ndarray:
    """A synthetic 'native' radiograph: large smooth structures plus fine texture (what the high-pass search keys on)."""
    rng = np.random.default_rng(seed)
    base = ndimage.gaussian_filter(rng.random(shape), 20)
    base = (base - base.min()) / (np.ptp(base) + 1e-9) * 150 + 40
    tex = ndimage.gaussian_filter(rng.standard_normal(shape), 1.2) * 30
    return np.clip(base + tex, 0, 255).astype(np.uint8)


def _h1200(native: np.ndarray, left: bool) -> np.ndarray:
    """The RAM-H1200 view of a native radiograph: resampled by 0.15 / 0.175, mirrored for a left hand."""
    h, w = native.shape
    im = Image.fromarray(native).resize((round(w * S.SCALE), round(h * S.SCALE)), Image.BILINEAR)
    return np.asarray(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if left else im)


def _save(path: Path, a: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)
    return path


def test_match_finds_a_mirrored_crop_at_the_release_scale(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "WORKERS", 1)
    n1, n2, n3 = (_radiograph(s) for s in (1, 2, 3))
    w_files = [_save(tmp_path / "w_right.bmp", n1[380:620, 90:330]),          # a right-hand crop of radiograph 1
               _save(tmp_path / "w_left.bmp", n2[360:600, 120:360]),          # a left-hand crop of radiograph 2
               _save(tmp_path / "w_none.bmp", _radiograph(9, (240, 240)))]    # in no radiograph
    h_files = [_save(tmp_path / "h1.bmp", _h1200(n1, False)), _save(tmp_path / "h2.bmp", _h1200(n2, True)),
               _save(tmp_path / "h3.bmp", _h1200(n3, False)),
               _save(tmp_path / "h_small.bmp", _radiograph(4, (80, 80)))]        # canvas smaller than every template
    res = S.match(w_files, h_files, np.ones((3, 4), bool), workers=1, threads=2)
    assert not any(k == 3 and v[0] >= S.CUTOFF for (i, k), v in res["fine"].items())
    best = {i: max(((v[0], k) for (j, k), v in res["fine"].items() if j == i), default=(-1, None)) for i in range(3)}
    assert best[0][1] == 0 and best[0][0] >= S.CUTOFF and best[1][1] == 1 and best[1][0] >= S.CUTOFF
    assert not res["flip"][0, 0] and res["flip"][1, 1]
    assert abs(res["fine"][(0, 0)][2] - S.SCALE) < 0.02 and res["fine"][(0, 0)][1] > 0.9      # scale, raw ZNCC
    assert best[2][0] < S.CUTOFF
    assert all(v[0] < S.CUTOFF for (i, k), v in res["fine"].items() if (i, k) not in ((0, 0), (1, 1)))
    y, x, h, w = res["fine"][(0, 0)][3:]
    assert abs(y - 380 * S.SCALE) <= 3 and abs(x - 90 * S.SCALE) <= 3 and abs(h - 240 * S.SCALE) <= 3
    view = S.view_pair(w_files[0], h_files[0], (False, *res["fine"][(0, 0)][2:]), tmp_path / "v" / "a.png", "x")
    assert view.exists()


def test_same_scale_search_finds_a_shifted_re_crop(tmp_path):
    n = _radiograph(5, (520, 520))
    vt = _save(tmp_path / "vt.bmp", n[100:340, 100:340])
    t_same = _save(tmp_path / "t_same.bmp", n[130:370, 70:310])                # the radiograph, crop shifted 30 / -30 px
    t_other = _save(tmp_path / "t_other.bmp", _radiograph(6, (240, 240)))
    res = S.match([vt], [t_same, t_other], np.ones((1, 2), bool), workers=1, scales=(1.0,), threads=1,
                  w_crop=S.INNER_FRAC)
    assert res["fine"][(0, 0)][0] >= S.W_CUTOFF and res["fine"][(0, 0)][1] > 0.98
    assert res["fine"].get((0, 1), (-1,))[0] < S.W_CUTOFF


def test_view_of_a_reference_image_stays_in_the_reference_folder(tmp_path):
    ref = tmp_path / "ref"
    w = _save(ref / "RAM-W600" / "BoneSegmentation" / "images" / "0003_0001_L.bmp", _radiograph(7, (240, 240)))
    h = _save(tmp_path / "h.bmp", _h1200(_radiograph(8), False))
    with pytest.raises(SystemExit, match="must stay below"):
        S.view_pair(w, h, (False, S.SCALE, 0, 0, 200, 200), tmp_path / "views" / "a.png", ref_dir=ref)
    assert S.view_pair(w, h, (False, S.SCALE, 0, 0, 200, 200), ref / "_views" / "a.png", ref_dir=ref).exists()


# ---- drop list -----------------------------------------------------------------------------------------------------------
def _rec(eid: str, rel: str, group: str, split: str = "train") -> dict:
    return {"dataset_id": eid, "relpath": rel, "group": group, "split": split, "parent": S.parent_id(rel)}


def _recs() -> dict:
    """Synthetic cache records of the five RAM entries: whole images and joint crops, patient groups."""
    wb, we = "ram_w600_wrist_bones", "ram_w600_erosion_score"
    hb, he, hj = "ram_h1200_hand_bones", "ram_h1200_erosion_score", "ram_h1200_jsn_score"
    return {wb: [_rec(wb, "BoneSegmentation/images/0001_0001_L.bmp", "0001"),
                 _rec(wb, "BoneSegmentation/images/0001_0002_L.bmp", "0001", "holdout"),
                 _rec(wb, "BoneSegmentation/images/0002_0001_R.bmp", "0002")],
            we: [_rec(we, "SvdHBEScoreClassification/train/0001_0003_R/Lunate.bmp", "0001"),
                 _rec(we, "JointLocationDetection/images/0006_0001_L.bmp", "0006")],
            hb: [_rec(hb, "Segmentation/train/JP_HMCRD_P0001_20200101_0001_L.bmp", "HMCRD_P0001"),
                 _rec(hb, "Segmentation/train/JP_SCGH_P0002_20200101_0002_R.bmp", "SCGH_P0002")],
            he: [_rec(he, "SvdH_Scoring/SvdH_BE_Scoring/train/JP_HMCRD_P0001_20190101_0007_R/IP.bmp", "HMCRD_P0001")],
            hj: [_rec(hj, "Segmentation/train/JP_SCGH_P0002_20200101_0002_R.bmp", "SCGH_P0002")]}


def test_drop_entries_drop_whole_groups_from_every_entry_of_the_release(tmp_path):
    recs = _recs()
    hits = {"RAM-W600": {"0001_0002_L", "0174_0001_R"}, "RAM-H1200-v1": {"JP_HMCRD_P0001_20200101_0001_L"}}
    reasons = {"A": ("RAM-W600", {"0001_0002_L"}), "C": ("RAM-W600", {"0174_0001_R"}),
               "B": ("RAM-H1200-v1", {"JP_HMCRD_P0001_20200101_0001_L"})}
    d = S.drop_entries(recs, hits, reasons)
    assert d["ram_w600_wrist_bones"]["groups"] == ["0001"] and len(d["ram_w600_wrist_bones"]["records"]) == 2
    assert d["ram_w600_erosion_score"]["records"] == ["SvdHBEScoreClassification/train/0001_0003_R/Lunate.bmp"]
    assert d["ram_h1200_erosion_score"]["groups"] == ["HMCRD_P0001"] and d["ram_h1200_jsn_score"]["records"] == []
    c = d["ram_w600_wrist_bones"]["counts"]
    assert c["records_dropped"] == 2 and c["holdout_records_dropped"] == 1 and c["groups_dropped"] == 1
    assert c["matched_groups_without_records_here"] == 1 and c["groups_dropped_by_A"] == 1
    assert c["groups_dropped_by_C"] == 0 and "groups_dropped_by_B" not in c
    summary = {"rule": {}, "w_rule": {}, "inner_frac": 0.6, "coarse": {}, "fine": {}, "time": "t",
               **{s: {"pairs": 1, "hist": {}} for s in "ABC"}}
    S.write_drop_list(d, summary, tmp_path / "drop.json", {"RAM-W600": {"0001", "0174"}, "RAM-H1200-v1": {"HMCRD_P0001"}})
    got = json.loads((tmp_path / "drop.json").read_text())
    assert set(got["entries"]) == set(F.ENTRIES) and got["counts"]["ram_w600_wrist_bones"]["records_dropped"] == 2
    assert "hist" not in got["matched"]["A"] and got["set"] == "ram_test"
    assert got["ids"] == ["0001", "0174", "HMCRD_P0001"]                        # 0174: matched, no record today


def test_rederive_applies_the_listed_groups_to_todays_caches(tmp_path):
    """rederive (cache side only): when an adapter change adds records of a listed group (0174: matched by crop while the
    adapters skipped its radiographs, as the TUOMC hands were until 2026-11-28), the group's records join every entry of
    its release; ids, matched and patterns stay; crop's own per-entry counts stay under crop_run_counts."""
    recs = _recs()
    hits = {"RAM-W600": {"0001_0002_L", "0174_0001_R"}, "RAM-H1200-v1": {"JP_HMCRD_P0001_20200101_0001_L"}}
    d = S.drop_entries(recs, hits, {"A": ("RAM-W600", {"0001_0002_L"}), "C": ("RAM-W600", {"0174_0001_R"})})
    summary = {"rule": {}, "w_rule": {}, "inner_frac": 0.6, "coarse": {}, "fine": {}, "time": "t0",
               **{s: {"pairs": 1, "hist": {}} for s in "ABC"}}
    path = tmp_path / "drop.json"
    S.write_drop_list(d, summary, path, {"RAM-W600": {"0001", "0174"}, "RAM-H1200-v1": {"HMCRD_P0001"}})
    before = json.loads(path.read_text())
    wb, we = "ram_w600_wrist_bones", "ram_w600_erosion_score"
    recs[wb].append(_rec(wb, "BoneSegmentation/images/0174_0002_L.bmp", "0174"))
    recs[we].append(_rec(we, "SvdHBEScoreClassification/train/0174_0003_R/Lunate.bmp", "0174", "holdout"))
    changed = S.rederive(path, recs, why="test")
    got = json.loads(path.read_text())
    assert changed[wb] == {"groups_added": ["0174"], "groups_removed": [], "records_added": 1, "records_removed": 0}
    assert changed["ram_h1200_hand_bones"]["groups_added"] == [] and got["ids"] == before["ids"]
    assert got["entries"][wb]["groups"] == got["entries"][we]["groups"] == ["0001", "0174"]
    assert "BoneSegmentation/images/0174_0002_L.bmp" in got["entries"][wb]["records"]
    assert got["entries"]["ram_h1200_erosion_score"] == before["entries"]["ram_h1200_erosion_score"]
    c = got["counts"][we]
    assert c["records_dropped"] == 2 and c["holdout_records_dropped"] == 1 and c["matched_groups_without_records_here"] == 0
    assert "matched_radiographs_in_entry" not in c and got["crop_run_counts"] == before["counts"]
    assert got["crop_run_built"] == got["built"] == "t0" and got["rederived"][0]["why"] == "test"
    assert got["matched"] == before["matched"] and got["training_exclude_patterns"] == before["training_exclude_patterns"]
    S.rederive(path, recs, why="again")                                       # a second run keeps crop's counts
    again = json.loads(path.read_text())
    assert again["crop_run_counts"] == before["counts"] and len(again["rederived"]) == 2
    assert again["entries"] == got["entries"] and again["rederived"][1]["changed"][wb]["groups_added"] == []
    path.write_text(json.dumps({**again, "ids": again["ids"] + ["P0001"]}))
    with pytest.raises(SystemExit, match="no patient group"):
        S.rederive(path, recs, why="bad id")


def test_training_exclude_patterns_find_every_record_of_a_dropped_group():
    """With the drop list's ids and the per-release pattern, build_shards.apply_exclusions drops exactly the groups."""
    import re
    from data_engine.build_shards import _ids_in
    recs, ids = _recs(), {"0001", "HMCRD_P0001"}
    for eid, rr in recs.items():
        rel = "RAM-W600" if eid.startswith("ram_w600") else "RAM-H1200-v1"
        pat = re.compile(S.TRAINING_EXCLUDE_PATTERNS[rel])
        for r in rr:
            assert _ids_in({**r, "image_source": f"/raw/x/{r['relpath']}"}, pat) == {r["group"]}
        assert {r["group"] for r in rr if _ids_in(r, pat) & ids} == {r["group"] for r in rr} & ids
    assert not re.findall(S.TRAINING_EXCLUDE_PATTERNS["RAM-W600"], "BoneSegmentation/images/EXT_0001_0001_L.bmp")


def test_is_match_needs_both_scores():
    assert S.is_match((S.CUTOFF, S.RAW_MIN)) and not S.is_match((0.63, 0.3)) and not S.is_match((0.3, 0.99))
    assert S.is_match((0.99, 0.9999), S.W_CUTOFF, S.W_RAW_MIN) and not S.is_match((0.57, 0.98), S.W_CUTOFF, S.W_RAW_MIN)


def test_crop_drops_the_groups_of_all_three_searches(tmp_path, monkeypatch):
    """End to end on synthetic releases: A (a RAM-W600 training crop inside a RAM-H1200 test radiograph), B (a RAM-W600
    test crop inside a RAM-H1200 training radiograph, left hand) and C (a RAM-W600 test image that is a shifted re-crop
    of a RAM-W600 training image of another identifier) each drop their training patient group, from every entry of the
    release; the EXT_* test image is not searched; views and refined pairs stay below the reference folder."""
    nat = {k: _radiograph(20 + k) for k in range(1, 6)}                         # five native radiographs
    wsnap, hsnap, ref = tmp_path / "w", tmp_path / "h", tmp_path / "ref"
    monkeypatch.setattr(S, "W_SNAP", wsnap)
    monkeypatch.setattr(S, "H_SNAP", hsnap)
    _save(wsnap / "BoneSegmentation/images/0001_0001_R.bmp", nat[1][380:620, 90:330])
    _save(wsnap / "JointLocationDetection/images/0002_0001_L.bmp", nat[2][360:600, 100:340])
    _save(hsnap / "Segmentation/train/JP_HMCRD_P0010_20200101_0001_R.bmp", _h1200(nat[3], False))
    _save(hsnap / "Segmentation/train/JP_HMCRD_P0011_20200101_0002_L.bmp", _h1200(nat[4], True))
    vt = {"RAM-H1200-v1/Segmentation/test/JP_HMCRD_P0020_20210101_0003_R.bmp": _h1200(nat[1], False),       # A
          "RAM-H1200-v1/Segmentation/val/JP_SARC_P0021_20210101_0004_R.bmp": _h1200(nat[5], False),
          "RAM-W600/BoneSegmentation/images/0005_0001_L.bmp": nat[4][370:610, 110:350],                     # B
          "RAM-W600/JointLocationDetection/images/0006_0001_L.bmp": nat[2][390:630, 70:310],                 # C
          "RAM-W600/BoneSegmentation/images/EXT_0001_0001_L.bmp": _radiograph(99, (240, 240))}
    for p, a in vt.items():
        _save(ref / p, a)
    sel = {}
    for p in vt:
        rel, path = p.split("/", 1)
        sel.setdefault(rel, {})[path] = {"task": "seg", "split": "test"}
    wb, we, hb, he, hj = F.ENTRIES
    recs = {wb: [_rec(wb, "BoneSegmentation/images/0001_0001_R.bmp", "0001")],
            we: [_rec(we, "SvdHBEScoreClassification/train/0002_0001_L/Lunate.bmp", "0002"),
                 _rec(we, "JointLocationDetection/images/0002_0001_L.bmp", "0002")],
            hb: [_rec(hb, "Segmentation/train/JP_HMCRD_P0010_20200101_0001_R.bmp", "HMCRD_P0010"),
                 _rec(hb, "Segmentation/train/JP_HMCRD_P0011_20200101_0002_L.bmp", "HMCRD_P0011", "holdout")],
            he: [_rec(he, "SvdH_Scoring/SvdH_BE_Scoring/train/JP_HMCRD_P0011_20200101_0002_L/IP.bmp", "HMCRD_P0011")],
            hj: []}
    got = S.crop(workers=1, threads=2, ref_dir=ref, out=tmp_path / "crop.json", drop_list=tmp_path / "drop.json",
                 views=1, sel=sel, recs=recs)
    d = json.loads((tmp_path / "drop.json").read_text())
    assert d["entries"][wb]["groups"] == ["0001"] and d["entries"][we]["groups"] == ["0002"]
    assert d["entries"][hb]["groups"] == d["entries"][he]["groups"] == ["HMCRD_P0011"]
    assert d["entries"][he]["records"] == ["SvdH_Scoring/SvdH_BE_Scoring/train/JP_HMCRD_P0011_20200101_0002_L/IP.bmp"]
    assert d["counts"][hb]["holdout_records_dropped"] == 1 and d["ids"] == ["0001", "0002", "HMCRD_P0011"]
    assert got["A"]["w600_training_radiographs_matched"] == 1 and got["B"]["h1200_training_radiographs_matched"] == 1
    assert got["C"]["w600_training_radiographs_matched"] == 1 and got["C"]["of_which_not_matched_by_A"] == 1
    assert got["w600_val_test_external_not_searched"] == 1 and got["w600_val_test_internal_files"] == 2
    assert d["counts"][we]["groups_dropped_by_C"] == 1 and d["counts"][wb]["groups_dropped_by_A"] == 1
    text = (tmp_path / "drop.json").read_text()
    assert not [p for p in vt if Path(p).stem in text]                             # training-side identifiers only
    assert (ref / "_crop" / "pairs.json").exists() and list((ref / "_views").glob("A_match_*.png"))
    assert all(p.is_relative_to(ref) for p in S.draw_views(ref, 1))
    with pytest.raises(SystemExit, match="received images"):
        (ref / "RAM-W600/BoneSegmentation/images/0005_0001_L.bmp").unlink()
        S.crop(workers=1, threads=1, ref_dir=ref, out=None, drop_list=None, sel=sel, recs=recs)


def test_group_of_follows_the_adapters_groups():
    assert S.group_of("RAM-W600", "0123_0004_L") == "0123"
    assert S.group_of("RAM-H1200-v1", "JP_HU2_P0012_20200101_0001_R") == "HU2_P0012"
    assert S.parent_id("SvdH_Scoring/SvdH_JSN_Scoring/train/JP_HU2_P0012_20200101_0001_R/SC.bmp") == \
        "JP_HU2_P0012_20200101_0001_R"
    assert S.parent_id("JointLocationDetection/images/0006_0001_L.bmp") == "0006_0001_L"


# ---- the committed drop list and the staged / installed set ---------------------------------------------------------------
def test_committed_drop_list_is_consistent_and_training_side_only():
    """data_engine/registry/ram_test_drop.json: one block per RAM entry, counts that agree with the listed groups and
    records, the ids equal to the union of the groups, and no validation / test identifier anywhere in the file."""
    if not S.DROP_LIST.exists():
        pytest.skip("drop list not written yet")
    d = json.loads(S.DROP_LIST.read_text())
    assert d["set"] == "ram_test" and set(d["entries"]) == set(F.ENTRIES) == set(d["counts"])
    for eid, e in d["entries"].items():
        c = d["counts"][eid]
        assert e["release"] in F.RELEASES and eid in F.RELEASES[e["release"]]["entries"]
        assert c["records_dropped"] == len(e["records"]) == c["train_records_dropped"] + c["holdout_records_dropped"]
        assert c["groups_dropped"] == len(e["groups"]) and e["groups"] == sorted(set(e["groups"]))
        assert all(S.group_of(e["release"], S.parent_id(r)) in e["groups"] for r in e["records"])
    groups = {g for e in d["entries"].values() for g in e["groups"]}
    assert groups <= set(d["ids"]) and d["ids"] == sorted(set(d["ids"]))
    assert all(re.fullmatch(r"\d{4}|[A-Z0-9]+_P\d{4}", g) for g in d["ids"])
    assert d["training_exclude_patterns"] == S.TRAINING_EXCLUDE_PATTERNS
    if F.MEMBERS.exists():                                  # never a validation / test identifier
        vt = {Path(p).stem for files in F.load_selection().values() for p in files}
        assert not [x for x in vt if x in S.DROP_LIST.read_text()]


def test_staged_or_installed_ram_test_holds_hashes_only():
    """Once staged (or installed), ram_test holds hashes, opaque ids and variant names of exactly the 841 selected images
    (no file names, no pixels), with every reference variant."""
    for npz in (B.OUT_DIR / "ram_test.npz", S.STAGING / "ram_test.npz"):
        if npz.exists():
            break
    else:
        pytest.skip("ram_test.npz not staged yet")
    if not F.MEMBERS.exists():
        pytest.skip("member list not on this machine")
    got = S.check_npz(npz)
    assert got["images"] == 841 and got["per_release"] == {"RAM-W600": 434, "RAM-H1200-v1": 407}
    z = np.load(npz, allow_pickle=False)
    assert all(len(r) == 16 and "bmp" not in r for r in z["ref_id"].tolist())
