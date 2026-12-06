"""ERDES (Zenodo record 18644370, CC BY 4.0): the training clips of the registry entries erdes_rd_diagnosis and
erdes_macular_status (erdes_split.json, next to this module), built from metadata only (no clip is read).

  uv run python -m data_engine.fetch_lists.erdes_split build
  uv run python -m data_engine.fetch_lists.erdes_split build --clips-cd clips_cd.json --splits-cd splits_cd.json \
      --splits-dir <dir holding <task>/<split>.csv>          # the same answers saved earlier

Sources:
- the central directories of the record's clips.zip and splits.zip, read by HTTP range requests on the Zenodo file
  URLs (end records and central directory only): member names, sizes and CRC-32;
- the 15 official split lists splits/<task>/{train,val,test}.csv (columns path,label), read from the authors' GitHub
  repository OSUPCVLab/ERDES at commit 4af67e0b (data/splits/), because zenodo.org serves files to this server only
  for metadata; each list must equal the splits.zip member of the same name byte for byte (size and CRC-32).

Splits (paper, arXiv 2508.04735v2 'Data Record' and 'Technical Validation'): five binary tasks, each split on its own
('stratified sampling with a fixed random seed of 42 and a 72%/8%/20% ratio'), at clip level. A clip therefore lies in
the training list of one task and the test list of another. Rule (as the ARCADE and IDRiD cross-part rules of
docs/compliance.md section 4): a clip trains only when every task list that names it puts it in train; a clip named
by any val or test list never trains, under either entry.

Identical copies (same size and CRC-32 in the clips.zip central directory; the adapter confirms them by sha256 after
extraction): a copy group with any member outside the training rule above never trains; a group whose members lie in
folders that give different labels to an entry (Normal vs PVD; Macula_Intact vs Macula_Detached) never trains; any
other group keeps its first member by name, and the other copies are never extracted.

Coverage (checked at build): each task's three lists name every clip of the folders the task covers (TASK_FOLDERS)
and no other clip, so 'every task list that names the clip puts it in train' equals 'the clip is in the train list of
every task covering its folder' (trainable_from_train_lists). The training set therefore follows from the five
train.csv lists alone, and the build checks that both derivations agree.

The JSON's 'members' (zip member names: the training clips and the five training lists splits/<task>/train.csv) is the
include_from list of fetch_config group erdes: nothing else is ever extracted from the archives the user downloads. The
ten validation and test lists are never extracted; their sizes and sha256 values stay in 'split_lists' (extracted
false) for reference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

RECORD = 18644370
FILE_URL = "https://zenodo.org/api/records/18644370/files/{}/content"
FILES = {"clips.zip": {"bytes": 1943106518, "md5": "bc8fc972c099244d0f56a77c3140c015"},
         "splits.zip": {"bytes": 64816, "md5": "c5630e3f056ce358dcd384aaed946e64"}}
COMMIT = "4af67e0b9f4667edbae75a64a819884ee14d7a3b"
CSV_URL = "https://raw.githubusercontent.com/OSUPCVLab/ERDES/" + COMMIT + "/data/splits/{}/{}.csv"
TASKS = ("non_rd_vs_rd", "macula_detached_vs_intact", "normal_vs_pvd", "normal_vs_rd", "pvd_vs_rd")
SPLITS = ("train", "val", "test")
# leaf folder below clips/ -> (diagnosis native, macular-status native or None); the paper's Figure 5 hierarchy
LEAVES = {
    "Non_Retinal_Detachment/Normal": ("Normal", None),
    "Non_Retinal_Detachment/Posterior_Vitreous_Detachment": ("Posterior_Vitreous_Detachment", None),
    "Retinal_Detachment/Macula_Detached/Bilateral": ("Retinal_Detachment", "Macula_Detached"),
    "Retinal_Detachment/Macula_Detached/TD": ("Retinal_Detachment", "Macula_Detached"),
    "Retinal_Detachment/Macula_Intact/ND": ("Retinal_Detachment", "Macula_Intact"),
    "Retinal_Detachment/Macula_Intact/TD": ("Retinal_Detachment", "Macula_Intact"),
}
# the task's binary label of each leaf (create_data_splits.py TASKS at the same commit)
TASK_LABEL = {
    "non_rd_vs_rd": lambda leaf: 1 if leaf.startswith("Retinal_Detachment/") else 0,
    "macula_detached_vs_intact": lambda leaf: 0 if "/Macula_Detached/" in leaf else 1,
    "normal_vs_pvd": lambda leaf: 1 if leaf.endswith("/Posterior_Vitreous_Detachment") else 0,
    "normal_vs_rd": lambda leaf: 1 if leaf.startswith("Retinal_Detachment/") else 0,
    "pvd_vs_rd": lambda leaf: 1 if leaf.startswith("Retinal_Detachment/") else 0,
}
# the folders each task's lists name: all their clips and nothing else (checked at build; create_data_splits.py TASKS)
_RD = tuple(leaf for leaf in LEAVES if leaf.startswith("Retinal_Detachment/"))
TASK_FOLDERS = {
    "non_rd_vs_rd": tuple(LEAVES),
    "macula_detached_vs_intact": _RD,
    "normal_vs_pvd": ("Non_Retinal_Detachment/Normal", "Non_Retinal_Detachment/Posterior_Vitreous_Detachment"),
    "normal_vs_rd": ("Non_Retinal_Detachment/Normal",) + _RD,
    "pvd_vs_rd": ("Non_Retinal_Detachment/Posterior_Vitreous_Detachment",) + _RD,
}
EXPECTED = {"clips": 5381, "task_rows": {"non_rd_vs_rd": (3873, 431, 1077), "macula_detached_vs_intact": (360, 41, 101),
                                         "normal_vs_pvd": (3512, 391, 976), "normal_vs_rd": (3413, 377, 945),
                                         "pvd_vs_rd": (826, 92, 230)}}
OUT = Path(__file__).with_name("erdes_split.json")
UA = {"User-Agent": "mmbu-data-engine"}


class ListError(ValueError):
    """The lists, the central directories or the folders disagree with the registration."""


def central_directory(name: str) -> list[dict]:
    """Members of one record file from its central directory (range requests; no member data)."""
    from data_engine.fetchers import _RangeFile, _pinned_range
    meta = FILES[name]
    with zipfile.ZipFile(_RangeFile(meta["bytes"], _pinned_range(FILE_URL.format(name)))) as z:
        return [{"name": i.filename, "size": i.file_size, "crc": f"{i.CRC:08x}"} for i in z.infolist()]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def split_lists(splits_cd: list[dict], splits_dir: Path | None = None) -> dict[str, dict[str, bytes]]:
    """{task: {split: csv bytes}}, each equal (size and CRC-32) to the splits.zip member splits/<task>/<split>.csv."""
    cd = {m["name"]: m for m in splits_cd}
    out = defaultdict(dict)
    for task in TASKS:
        for split in SPLITS:
            data = ((splits_dir / task / f"{split}.csv").read_bytes() if splits_dir
                    else _get(CSV_URL.format(task, split)))
            m = cd.get(f"splits/{task}/{split}.csv")
            if m is None or m["size"] != len(data) or m["crc"] != f"{zlib.crc32(data):08x}":
                raise ListError(f"erdes: {task}/{split}.csv differs from the splits.zip member (size / CRC-32)")
            out[task][split] = data
    csv_members = sorted(n for n in cd if n.endswith(".csv"))
    if len(csv_members) != len(TASKS) * len(SPLITS):
        raise ListError(f"erdes: splits.zip holds {len(csv_members)} lists, expected {len(TASKS) * len(SPLITS)}")
    return out


def parse_lists(lists: dict[str, dict[str, bytes]], expected_rows: dict | None = None) -> dict[str, dict[str, str]]:
    """{clip path below clips/: {task: split}}; every row's label must be the task's label of the clip's folder, and
    each list must have its expected_rows[task] count (train, val, test) when given."""
    where = defaultdict(dict)
    for task, by_split in lists.items():
        for split, data in by_split.items():
            rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
            if expected_rows and expected_rows[task][SPLITS.index(split)] != len(rows):
                raise ListError(f"erdes: {task}/{split}.csv has {len(rows)} rows")
            for r in rows:
                path, leaf = r["path"], r["path"].rsplit("/", 1)[0]
                if leaf not in LEAVES or int(r["label"]) != TASK_LABEL[task](leaf) or task in where[path]:
                    raise ListError(f"erdes: {task}/{split}.csv row {r} does not fit the folder labels")
                where[path][task] = split
    return where


def trainable_from_train_lists(where: dict[str, dict[str, str]]) -> set[str]:
    """The clips that the train list of every task covering their folder names (TASK_FOLDERS), from parse_lists output
    of the five train.csv lists alone (the adapter's derivation; the val and test lists are never extracted)."""
    def covering(clip: str) -> set[str]:
        return {k for k, f in TASK_FOLDERS.items() if clip.rsplit("/", 1)[0] in f}
    return {c for c, t in where.items() if {k for k, s in t.items() if s == "train"} == covering(c)}


def select(clips_cd: list[dict], where: dict[str, dict[str, str]], expected_clips: int | None = None) -> dict:
    clips = {m["name"][len("clips/"):]: m for m in clips_cd if m["name"].endswith(".mp4")}
    if (expected_clips and len(clips) != expected_clips) or set(clips) != set(where):
        raise ListError("erdes: the split lists and clips.zip do not name the same clips")
    if any(c.rsplit("/", 1)[0] not in LEAVES for c in clips):
        raise ListError("erdes: a clip lies outside the six labelled folders")
    for c, t in where.items():
        if set(t) != {k for k, f in TASK_FOLDERS.items() if c.rsplit("/", 1)[0] in f}:
            raise ListError(f"erdes: {c} is named by the lists of {sorted(t)}, not exactly by the tasks covering its "
                            "folder (TASK_FOLDERS)")
    trainable = {c for c, t in where.items() if set(t.values()) == {"train"}}
    train_only = {c: {k: s for k, s in t.items() if s == "train"} for c, t in where.items()}
    if trainable != trainable_from_train_lists(train_only):
        raise ListError("erdes: the training lists alone do not give the strict rule's training clips")
    groups = defaultdict(list)
    for c, m in clips.items():
        groups[(m["size"], m["crc"])].append(c)
    dropped = {"identical_to_eval_clip": [], "label_conflict_copies": [], "duplicate_copy": []}
    for members in groups.values():
        if len(members) < 2:
            continue
        members = sorted(members)
        labels = {LEAVES[c.rsplit("/", 1)[0]] for c in members}
        if not set(members) <= trainable:
            dropped["identical_to_eval_clip"] += [c for c in members if c in trainable]
        elif len({d for d, _ in labels}) > 1 or len({m for _, m in labels}) > 1:
            dropped["label_conflict_copies"] += members
        else:
            dropped["duplicate_copy"] += members[1:]
    gone = {c for v in dropped.values() for c in v}
    train = sorted(trainable - gone)
    per_leaf = Counter(c.rsplit("/", 1)[0] for c in train)
    return {
        "train_clips": [{"clip": c, "bytes": clips[c]["size"], "crc32": clips[c]["crc"]} for c in train],
        "dropped": {k: sorted(v) for k, v in dropped.items()},
        "counts": {"clips": len(clips), "in_an_eval_list": len(clips) - len(trainable), "trainable": len(trainable),
                   "identical_copy_groups": sum(len(v) > 1 for v in groups.values()),
                   **{k: len(v) for k, v in dropped.items()}, "train": len(train),
                   "train_per_folder": dict(sorted(per_leaf.items()))},
    }


def build(clips_cd: list[dict], splits_cd: list[dict], splits_dir: Path | None = None, expected: dict | None = EXPECTED) -> dict:
    """expected: the registration's counts (EXPECTED); None for a synthetic release in the tests."""
    lists = split_lists(splits_cd, splits_dir)
    where = parse_lists(lists, expected and expected["task_rows"])
    sel = select(clips_cd, where, expected and expected["clips"])
    csv_meta = {f"splits/{t}/{s}.csv": {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                                        "extracted": s == "train"}
                for t, by in lists.items() for s, b in by.items()}
    members = sorted(["clips/" + c["clip"] for c in sel["train_clips"]]
                     + [m for m, v in csv_meta.items() if v["extracted"]])
    tasks = {t: {s: dict(sorted(Counter(r["label"] for r in csv.DictReader(io.StringIO(lists[t][s].decode()))).items()))
                 for s in SPLITS} for t in TASKS}
    return {"record": f"https://zenodo.org/records/{RECORD}", "files": FILES, "github_commit": COMMIT,
            "rule": "a clip trains only when every task list naming it puts it in train; identical copies per module "
                    "docstring", "task_folders": {t: list(f) for t, f in TASK_FOLDERS.items()}, "tasks": tasks,
            "split_lists": csv_meta, **sel,
            "sha256_of_names": hashlib.sha256("\n".join(members).encode()).hexdigest(), "members": members}


def load(path: Path = OUT) -> dict:
    return json.loads(path.read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--clips-cd", type=Path)
    ap.add_argument("--splits-cd", type=Path)
    ap.add_argument("--splits-dir", type=Path)
    a = ap.parse_args(argv)

    def cd(path, name):
        if path is None:
            return central_directory(name)
        data = json.loads(path.read_text())
        return [{"name": m["name"], "size": m["size"], "crc": m["crc"]} for m in data.get("members", data)]
    data = build(cd(a.clips_cd, "clips.zip"), cd(a.splits_cd, "splits.zip"), a.splits_dir)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps(data["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
