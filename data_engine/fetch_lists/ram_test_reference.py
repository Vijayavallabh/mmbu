"""Receive the official VALIDATION and TEST images of both RAM releases into a reference-only folder for the reference set
ram_test (hash only, never trained on; docs/compliance.md section 4, user approval 2026-11-28).

  uv run python -m data_engine.fetch_lists.ram_test_reference --list             # names-only listings, member list
  uv run python -m data_engine.fetch_lists.ram_test_reference                    # fetch the selected images
  uv run python -m data_engine.fetch_lists.ram_test_reference --confirm-deleted  # after the deletion by hand
  (--registry <dir> --ledger <csv>: the registry entries and ledger the gate reads, default this checkout's; --gate-source
   <text>: where they come from, recorded in the log line)

TokyoTechMagicYang/RAM-W600 (registry ram_w600_wrist_bones / ram_w600_erosion_score, download_group ram_w600) and
TokyoTechMagicYang/RAM-H1200-v1 (ram_h1200_hand_bones / _erosion_score / _jsn_score, download_group ram_h1200) are gated
Hugging Face datasets whose gates the user accepted for the server's account. The two releases come from one group and
share radiographs (RAM-W600's wrist images are crops of the hand radiographs RAM-H1200 publishes whole), but their splits
were drawn independently, so a training image of one release can be validation or test material of the other. The
training snapshots (data_engine.download with the allow lists of data_engine/fetch_lists/ram_w600_allow.py and
ram_h1200_allow.py) never requested a validation or test file; this module requests only those, and only their images.

Selection (names only: HfApi.dataset_info at the pinned revision; the split is the folder; select raises on drift):
  RAM-W600   BoneSegmentation/images/<id>.bmp            for the ids of BoneSegmentation/masks/{val,test} (69 + 124, of
                                                         which 14 + 24 are EXT_* external-centre images: official
                                                         validation / test images all the same)
             JointLocationDetection/images/<id>.bmp      for the ids of SvdHBEScoreClassification/{val,test} (81 + 160)
             (both folders keep the images of every split together, so images are requested by identifier; the
             six-joint crops below SvdHBEScoreClassification/{val,test} are crops of these images and are not fetched)
  RAM-H1200-v1  Segmentation/{val,test}/<id>.bmp          140 + 267 full-hand radiographs (the scoring folders hold the
                                                         same identifiers, as joint crops: not fetched)
Never requested: masks, label or score files, COCO files, Metadata.xlsx, joint crops, any training file.

Route:
  1. gate: guard.assert_allowed_hf_repo (purpose 'reference') and the ledger download gate of every registry entry of
     both releases (approved row, unchanged terms, host huggingface.co), each entry pinning the revision used here;
     read-only API calls and downloads only (no gate request, no write call). The RAM-H1200 entries live on the RAM
     builder's branch until it is merged: --registry / --ledger then name that branch's committed registry folder and
     ledger (e.g. a `git archive` of it), and the log line records them with the terms hash of every gated entry;
  2. the names-only listings; the selection and its counts; MEMBERS (names, sizes and LFS sha256 of the selected files)
     is written below raw/ram_reference/_fetch/ for the stager (data_engine/decontam/stage_ram_test.py);
  3. huggingface_hub.snapshot_download with allow_patterns = exactly the selected names, local_dir = REF_DIR/<release>
     (its download metadata stays inside REF_DIR), Xet transfer and the shared blob store off, cache_dir inside REF_DIR,
     so no byte lands in a cache outside REF_DIR (the files written below HF_HOME during the fetch are counted and must
     be none); every file's size and sha256 must equal the listing, and the files on disk must be exactly the selection;
  4. the images are deleted by hand (literal paths) once the reference .npz is written and checked and the crop-tolerant
     cross-release match has run; --confirm-deleted then checks that no file is left below REF_DIR;
  5. every run appends one line to raw/ram_reference/download_log.jsonl (method 'reference_only').
REF_DIR lies outside both releases' raw folders (raw/ram_w600, raw/ram_h1200), so no adapter path reads the images and
their raw fingerprints do not change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from data_engine.fetch_lists import reference_only as R

SET_NAME = "ram_test"
ENTRY = "ram_w600_wrist_bones"               # the registry id of the TEST_SPLIT_SETS spec (the set covers both releases)
GROUP_DIR = Path("/home/prachh/work/mmbu/raw/ram_reference")
REF_DIR = GROUP_DIR / "_reference_only" / SET_NAME
MEMBERS = GROUP_DIR / "_fetch" / "ram_test_members.json"
RELEASES = {
    "RAM-W600": {"repo": "TokyoTechMagicYang/RAM-W600", "revision": "98af1c15ce8b5ff907a180c5d6b883d29a76045f",
                 "entries": ("ram_w600_wrist_bones", "ram_w600_erosion_score"), "group": "ram_w600"},
    "RAM-H1200-v1": {"repo": "TokyoTechMagicYang/RAM-H1200-v1", "revision": "4fd528bbf697dd5d7db293cbba0f849297ad536d",
                     "entries": ("ram_h1200_hand_bones", "ram_h1200_erosion_score", "ram_h1200_jsn_score"),
                     "group": "ram_h1200"},
}
ENTRIES = tuple(e for r in RELEASES.values() for e in r["entries"])
# identifiers per task and split at the pinned revisions (2026-11-28 listings; the allow-list builders' counts)
EXPECTED = {"RAM-W600": {"seg": {"train": 425, "val": 69, "test": 124}, "ero": {"train": 559, "val": 81, "test": 160}},
            "RAM-H1200-v1": {"seg": {"train": 793, "val": 140, "test": 267}}}
SPLITS = ("val", "test")
IMAGE_GLOB = "*/*/*/*.bmp"                    # <release>/<folder>/<folder>/<id>.bmp below REF_DIR
W_ID = r"(?P<id>(?:EXT_)?\d{4}_\d{4}_[LR])"
H_ID = r"(?P<id>JP_(?P<centre>[A-Z0-9]+)_P(?P<patient>\d{4})_\d{8}_\d{4}_(?P<side>[LR]))"
W_IMAGE = re.compile(rf"^(?:BoneSegmentation|JointLocationDetection)/images/{W_ID}\.bmp$")
H_IMAGE = re.compile(rf"^Segmentation/(?:val|test)/{H_ID}\.bmp$")
APPROVAL = "user approval 2026-11-28 (docs/compliance.md section 4)"
MODULE = "data_engine.fetch_lists.ram_test_reference"
PURPOSE = (f"reference-only: {SET_NAME} ({APPROVAL}): the official validation and test images of RAM-W600 and "
           "RAM-H1200-v1, hashed as a reference set and matched crop-tolerantly against the other release's training "
           "images, then deleted; never trained on")
RULE = ("RAM-W600 BoneSegmentation/images/<seg val/test id>.bmp and JointLocationDetection/images/<erosion val/test "
        "id>.bmp; RAM-H1200-v1 Segmentation/{val,test}/<id>.bmp; nothing else")


# ---- selection (names only) -----------------------------------------------------------------------------------------
def _ids(files, pattern: str) -> set[str]:
    rx = re.compile(pattern)
    return {m["id"] for f in files if (m := rx.fullmatch(f))}


def w600_split_ids(files) -> dict[str, dict[str, set[str]]]:
    """{'seg' | 'ero': {split: ids}} from RAM-W600 file names (as data_engine/fetch_lists/ram_w600_allow.py)."""
    return {"seg": {s: _ids(files, rf"BoneSegmentation/masks/{s}/{W_ID}\.npy") for s in ("train", *SPLITS)},
            "ero": {s: _ids(files, rf"SvdHBEScoreClassification/{s}/{W_ID}/[^/]+") for s in ("train", *SPLITS)}}


def h1200_split_ids(files) -> dict[str, dict[str, set[str]]]:
    """{'seg' | 'be' | 'jsn': {split: ids}} from RAM-H1200-v1 file names (as data_engine/fetch_lists/ram_h1200_allow.py)."""
    return {"seg": {s: _ids(files, rf"Segmentation/{s}/{H_ID}\.bmp") for s in ("train", *SPLITS)},
            "be": {s: _ids(files, rf"SvdH_Scoring/SvdH_BE_Scoring/{s}/{H_ID}/[^/]+\.bmp") for s in ("train", *SPLITS)},
            "jsn": {s: _ids(files, rf"SvdH_Scoring/SvdH_JSN_Scoring/{s}/{H_ID}/[^/]+\.bmp") for s in ("train", *SPLITS)}}


def _patients_disjoint(task: str, sp: dict[str, set[str]], patient) -> None:
    pats = {s: {patient(i) for i in v if patient(i)} for s, v in sp.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if pats[a] & pats[b]:
            raise ValueError(f"{task}: a patient occurs in {a} and {b}")


def select_w600(files) -> dict[str, dict]:
    """{repo path: {task, split}} of the RAM-W600 validation and test images. Raises ValueError when the counts differ
    from EXPECTED, an internal patient occurs in two splits of a task, or a selected image is missing."""
    ids, have = w600_split_ids(files), set(files)
    got = {t: {s: len(v) for s, v in sp.items()} for t, sp in ids.items()}
    if got != EXPECTED["RAM-W600"]:
        raise ValueError(f"RAM-W600 identifiers per task and split {got}, expected {EXPECTED['RAM-W600']}")
    for task, sp in ids.items():
        _patients_disjoint(task, sp, lambda i: None if i.startswith("EXT_") else i[:4])
    out = {}
    for task, folder in (("seg", "BoneSegmentation/images"), ("ero", "JointLocationDetection/images")):
        for s in SPLITS:
            for i in sorted(ids[task][s]):
                path = f"{folder}/{i}.bmp"
                if path not in have:
                    raise ValueError(f"RAM-W600: {path} is not in the listing")
                out[path] = {"task": task, "split": s}
    return out


def select_h1200(files) -> dict[str, dict]:
    """{repo path: {task, split}} of the RAM-H1200-v1 validation and test radiographs. Raises ValueError when the counts
    differ from EXPECTED, the three task folders disagree, or a (centre, patient) pair occurs in two splits."""
    ids = h1200_split_ids(files)
    for s in ("train", *SPLITS):
        if not ids["seg"][s] == ids["be"][s] == ids["jsn"][s]:
            raise ValueError(f"RAM-H1200-v1 {s}: the segmentation, BE and JSN folders hold different identifiers")
    got = {"seg": {s: len(v) for s, v in ids["seg"].items()}}
    if got != EXPECTED["RAM-H1200-v1"]:
        raise ValueError(f"RAM-H1200-v1 identifiers per split {got}, expected {EXPECTED['RAM-H1200-v1']}")
    rx = re.compile(H_ID)
    _patients_disjoint("seg", ids["seg"], lambda i: "{centre}_P{patient}".format(**rx.fullmatch(i).groupdict()))
    return {f"Segmentation/{s}/{i}.bmp": {"task": "seg", "split": s} for s in SPLITS for i in sorted(ids["seg"][s])}


def select(listings: dict[str, list[str]]) -> dict[str, dict[str, dict]]:
    """{release: {repo path: {task, split}}} from {release: repo file names}."""
    return {"RAM-W600": select_w600(listings["RAM-W600"]), "RAM-H1200-v1": select_h1200(listings["RAM-H1200-v1"])}


def member_names(selection: dict[str, dict[str, dict]]) -> list[str]:
    """The expected image paths below REF_DIR (sorted): <release>/<repo path>."""
    return sorted(f"{rel}/{p}" for rel, paths in selection.items() for p in paths)


def is_member(name: str) -> bool:
    """A path below REF_DIR that this set may hold: a selected-kind image path of one release."""
    rel, _, path = name.partition("/")
    return (rel == "RAM-W600" and bool(W_IMAGE.match(path))) or (rel == "RAM-H1200-v1" and bool(H_IMAGE.match(path)))


def counts(selection: dict[str, dict[str, dict]]) -> dict:
    """{release: {'<task>/<split>': n, 'external': n}} of a selection (EXT_* images counted apart)."""
    out = {}
    for rel, paths in selection.items():
        c = Counter(f"{v['task']}/{v['split']}" for v in paths.values())
        c["external"] = sum("/EXT_" in p for p in paths)
        out[rel] = dict(sorted(c.items()))
    return out


# ---- gate, listing, fetch -----------------------------------------------------------------------------------------------
def gate(ledger=None, entries=None) -> dict:
    """Route step 1: the HF guard and the ledger download gate of every entry of both releases; each entry must pin the
    revision of RELEASES. Returns {entry: terms hash} of the gated entries (the ledger's approval key)."""
    from data_engine.guard import assert_allowed_hf_repo
    from data_engine.registry.ledger import assert_download_allowed, load_entries, load_ledger, terms_hash
    ledger = load_ledger() if ledger is None else ledger
    entries = load_entries() if entries is None else entries
    for rel, r in RELEASES.items():
        assert_allowed_hf_repo(r["repo"], purpose="reference")
        for eid in r["entries"]:
            assert_download_allowed(eid, f"https://huggingface.co/datasets/{r['repo']}", ledger, entries)
            revs = {d.get("revision") for d in entries[eid]["source"].get("download", []) if d.get("method") == "hf"}
            if revs != {r["revision"]}:
                raise SystemExit(f"{eid}: pins {sorted(map(str, revs))}, not {r['revision']} ({rel})")
    return {eid: terms_hash(entries[eid]) for eid in ENTRIES}


def listing(api=None, ledger=None, entries=None) -> dict:
    """Route steps 1-2 (names, sizes and LFS sha256 only): {release: {repo, revision, files_listed, gated, files: {path:
    {task, split, bytes, sha256}}}} (gated: {entry: terms hash} of the release's gated entries)."""
    gated = gate(ledger, entries)
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    meta, names = {}, {}
    for rel, r in RELEASES.items():
        info = api.dataset_info(r["repo"], revision=r["revision"], files_metadata=True)
        if info.sha != r["revision"]:
            raise SystemExit(f"{r['repo']}: listing answered revision {info.sha}, pinned {r['revision']}")
        meta[rel] = {s.rfilename: (s.size, (s.lfs or {}).get("sha256") if isinstance(s.lfs, dict)
                                   else getattr(s.lfs, "sha256", None)) for s in info.siblings}
        names[rel] = sorted(meta[rel])
    sel = select(names)
    out = {}
    for rel, paths in sel.items():
        files = {p: {**v, "bytes": meta[rel][p][0], "sha256": meta[rel][p][1]} for p, v in paths.items()}
        if any(f["bytes"] is None or not f["sha256"] for f in files.values()):
            raise SystemExit(f"{rel}: a selected file has no size or LFS sha256 in the listing")
        out[rel] = {"repo": RELEASES[rel]["repo"], "revision": RELEASES[rel]["revision"], "files_listed": len(names[rel]),
                    "gated": {e: gated[e] for e in RELEASES[rel]["entries"]}, "files": files}
    return out


def release_summary(lst: dict) -> dict:
    """{release: {repo, revision, files_listed, gated, selected, selected_bytes}} of a listing (the log lines' form)."""
    return {rel: {"repo": r["repo"], "revision": r["revision"], "files_listed": r["files_listed"], "gated": r["gated"],
                  "selected": len(r["files"]), "selected_bytes": sum(f["bytes"] for f in r["files"].values())}
            for rel, r in lst.items()}


def write_members(lst: dict, path: Path = MEMBERS) -> dict:
    """The selection (names, task, split, bytes, sha256; no pixels) as JSON for the stager."""
    sel = {rel: {p: {k: f[k] for k in ("task", "split")} for p, f in r["files"].items()} for rel, r in lst.items()}
    data = {"set": SET_NAME,
            "releases": {rel: {k: r[k] for k in ("repo", "revision", "files_listed", "gated")} for rel, r in lst.items()},
            "files": {rel: r["files"] for rel, r in lst.items()}, "counts": counts(sel),
            "names_sha256": hashlib.sha256("\n".join(member_names(sel)).encode()).hexdigest(), "time": R.now()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=0) + "\n")
    tmp.replace(path)
    return data


def load_selection(path: Path = MEMBERS) -> dict[str, dict[str, dict]]:
    """{release: {repo path: {task, split}}} from MEMBERS."""
    data = json.loads(path.read_text())
    return {rel: {p: {"task": f["task"], "split": f["split"]} for p, f in files.items()} for rel, files in data["files"].items()}


def images_on_disk(ref_dir: Path = REF_DIR) -> list[str]:
    """Paths below ref_dir of the received images (download metadata below .cache excluded)."""
    return [n for n in R.images_on_disk(ref_dir, IMAGE_GLOB) if not n.split("/", 1)[-1].startswith(".cache")]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def verify(lst: dict, ref_dir: Path = REF_DIR) -> list[dict]:
    """Files on disk below ref_dir (outside .cache) must be exactly the selection, each with the listed size and sha256.
    Returns [{file, bytes, sha256}]."""
    want = {f"{rel}/{p}": f for rel, r in lst.items() for p, f in r["files"].items()}
    have = {p.relative_to(ref_dir).as_posix() for p in ref_dir.rglob("*") if p.is_file()
            and ".cache" not in p.relative_to(ref_dir).parts}
    if have != set(want):
        raise SystemExit(f"{len(set(want) - have)} selected files missing below {ref_dir}, "
                         f"{len(have - set(want))} unexpected files")
    out = []
    for name in sorted(want):
        p = ref_dir / name
        size, sha = p.stat().st_size, _sha256(p)
        if size != want[name]["bytes"] or sha != want[name]["sha256"]:
            raise SystemExit(f"{name}: {size} bytes / sha256 {sha[:12]}... differ from the listing")
        out.append({"file": name, "bytes": size, "sha256": sha})
    return out


def hf_home() -> Path:
    """The Hugging Face home of this process (HF_HOME, else ~/.cache/huggingface)."""
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")


def files_written_since(root: Path, since: float) -> list[str]:
    """Files below the Hugging Face home `root` modified at or after `since` (epoch seconds) where a download of these
    repos could leave bytes: the hub cache folders of the two repos, the shared blob stores and the Xet chunk cache (Xet
    logs and other repos' folders, which other processes on the node may write, are not counted)."""
    roots = [root / "blobs", root / "hub" / "blobs", root / "xet"]
    roots += sorted(p for d in (root, root / "hub") if d.is_dir() for p in d.iterdir() if "TokyoTechMagicYang" in p.name)
    out = []
    for top in roots:
        for d, dirs, fs in os.walk(top):
            if Path(d) == root / "xet":
                dirs[:] = [x for x in dirs if x != "logs"]
            for f in fs:
                p = os.path.join(d, f)
                try:
                    if os.stat(p).st_mtime >= since:
                        out.append(p)
                except FileNotFoundError:
                    continue
    return sorted(out)


def download(lst: dict, ref_dir: Path = REF_DIR, max_workers: int = 4, snapshot=None) -> None:
    """Route step 3: snapshot_download of exactly the selected names per release into ref_dir/<release>, with Xet and the
    shared blob store off and the cache folder inside ref_dir (local_dir downloads keep their metadata in
    <local_dir>/.cache/huggingface; huggingface_hub reads these switches at call time)."""
    from data_engine.guard import assert_not_quarantined
    assert_not_quarantined(ref_dir)
    if snapshot is None:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ["HF_HUB_DISABLE_SHARED_BLOBS"] = "1"
        from huggingface_hub import constants, snapshot_download
        constants.HF_HUB_DISABLE_XET = True
        constants.HF_HUB_DISABLE_SHARED_BLOBS = True
        snapshot = snapshot_download
    for rel, r in lst.items():
        dest = ref_dir / rel
        dest.mkdir(parents=True, exist_ok=True)
        snapshot(r["repo"], repo_type="dataset", revision=r["revision"], local_dir=dest, cache_dir=ref_dir / ".cache",
                 allow_patterns=sorted(r["files"]), max_workers=max_workers)


def fetch(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR, api=None, ledger=None, entries=None, snapshot=None,
          check_disk: bool = True, registry_note: str = "this checkout") -> dict:
    """Route steps 1-3 and 5: list, write MEMBERS, download, verify, log. Returns the log line; raises when a file was
    written below HF_HOME during the download (nothing may land in a cache outside REF_DIR)."""
    import time
    lst = listing(api, ledger, entries)
    members = write_members(lst, group_dir / "_fetch" / MEMBERS.name)
    total = sum(f["bytes"] for r in lst.values() for f in r["files"].values())
    if check_disk:
        from data_engine.download import check_budget
        check_budget(total / 1e9)
    t0 = time.time() - 1
    download(lst, ref_dir, snapshot=snapshot)
    outside = files_written_since(hf_home(), t0)
    files = verify(lst, ref_dir)
    line = {"dataset_id": ENTRY, "group": group_dir.name, "method": "reference_only", "event": "reference_only_fetch",
            "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE, "dest": str(ref_dir), "rule": RULE,
            "gate_registry": registry_note, "releases": release_summary(lst),
            "counts": members["counts"], "names_count": len(files), "bytes": sum(f["bytes"] for f in files),
            "names_sha256": members["names_sha256"], "files": files, "images_on_disk": len(images_on_disk(ref_dir)),
            "hf_home_files_written": len(outside), "human_actions": [], "skipped": [],
            "flags": [f"{len(outside)} file(s) written below {hf_home()} during the fetch, e.g. {outside[:2]}"]
            if outside else [], "deferred": [], "time": R.now()}
    R.log(group_dir, line)
    if outside:
        raise SystemExit(line["flags"][0])
    return line


def confirm_deleted(ref_dir: Path = REF_DIR, group_dir: Path = GROUP_DIR) -> dict:
    """After the deletion by hand: no file may be left below ref_dir (images or download metadata). Logged either way;
    raises when a file is left (reference_only.confirm_deleted; no compact cache belongs to this folder)."""
    return R.confirm_deleted(ref_dir, group_dir, (), ENTRY, MODULE, PURPOSE)


def _gate_inputs(registry: str | None, ledger: str | None, source: str | None = None):
    """(entries, ledger, note) for the gate: this checkout's registry and ledger, or the given folder / csv (source: where
    they come from, e.g. the branch and commit they were archived from; recorded in the log line)."""
    from data_engine.registry.ledger import load_entries, load_ledger
    entries = load_entries(Path(registry)) if registry else None
    led = load_ledger(Path(ledger)) if ledger else None
    note = "this checkout" if not (registry or ledger) else \
        f"registry {registry or 'this checkout'}, ledger {ledger or 'this checkout'}"
    return entries, led, note + (f" ({source})" if source else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="names-only listings: counts, bytes and the member list")
    g.add_argument("--confirm-deleted", action="store_true", help="after the deletion by hand: nothing left in REF_DIR")
    ap.add_argument("--registry", help="registry datasets folder for the gate (default: this checkout's)")
    ap.add_argument("--ledger", help="license ledger csv for the gate (default: this checkout's)")
    ap.add_argument("--gate-source", help="where --registry / --ledger come from (recorded in the log line)")
    a = ap.parse_args(argv)
    if a.confirm_deleted:
        print(json.dumps(confirm_deleted()))
        return 0
    entries, ledger, note = _gate_inputs(a.registry, a.ledger, a.gate_source)
    if a.list:
        lst = listing(None, ledger, entries)
        members = write_members(lst)
        line = {"dataset_id": ENTRY, "group": GROUP_DIR.name, "method": "reference_only",
                "event": "reference_only_listing", "purpose": PURPOSE, "approval": APPROVAL, "module": MODULE,
                "rule": RULE, "gate_registry": note, "releases": release_summary(lst),
                "counts": members["counts"], "names_sha256": members["names_sha256"], "members": str(MEMBERS),
                "time": R.now()}
        R.log(GROUP_DIR, line)
        print(json.dumps(line))
        return 0
    line = fetch(ledger=ledger, entries=entries, registry_note=note)
    print(json.dumps({k: v for k, v in line.items() if k not in ("files", "human_actions", "skipped", "flags",
                                                                 "deferred")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
