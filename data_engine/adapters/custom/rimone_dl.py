"""RIM-ONE DL adapter (registry entry rimone_dl, download_group rimone_dl).

Layout (written by data_engine.download -> fetchers.gdrive_zip_members under fetch_config rimone_dl.gdrive, once the
ledger row is approved and the member list is built): below <raw>/<root> (adapter_args.root = _fetch/gdrive) the members
of the member list (adapter_args.members_list, relative to data_engine/: fetch_lists/rimone_dl_members.json, built by
data_engine.fetch_lists.rimone_dl_members from the archive's central directory) at their archive paths, plus the
fetcher's _members.json. The list holds one copy of every image that is in the TRAINING set of BOTH official partitions
(random and by hospital), so every image on disk is official 'train' in both partitions.

Guards, checked on names before any image is opened: every file below <root> is a listed member or _members.json
(anything else, e.g. a test-set member or an unfinished .part file, raises), every listed member is on disk, and the
list's members and per-image records agree. ctx.usable('train') is checked before anything is read.

Labels: label_values[class folder] ('glaucoma' -> Glaucoma, 'normal' -> Normal) of the image's record in the list.
Groups: the image. The paper: 'The result is a single image per patient and eye' (duplicates, test-retest pairs and
same-patient repeats of RIM-ONE v1-v3 removed); the two eyes of one patient are not linked in the release. With
holdout_frac 0 (holdout policy 2026-11-29: a small set without patient ids) every record trains.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.adapters.core import AdapterError, Context

STATE_FILE = "_members.json"                       # fetchers.remote_zip_members' record of fetched members


def members_list(spec: str) -> dict:
    """The member list JSON (path relative to data_engine/, or absolute) with its consistency checks."""
    path = Path(spec)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / spec
    if not path.exists():
        raise AdapterError(f"{path}: member list not built (python -m data_engine.fetch_lists.rimone_dl_members, after "
                           "the ledger row is approved)")
    data = json.loads(path.read_text())
    members, images = data.get("members") or [], data.get("images") or {}
    if sorted(members) != sorted(v["member"] for v in images.values()) or len(set(members)) != len(members):
        raise AdapterError(f"{path.name}: members and per-image records disagree")
    for fname, v in images.items():
        if Path(v["member"]).name != fname or ".." in Path(v["member"]).parts:
            raise AdapterError(f"{path.name}: bad member {v['member']!r} for {fname}")
    return data


def check_layout(root: Path, members: list[str]) -> None:
    """Names only: raises on any file that is not a listed member (or the fetcher's state) and on a missing member."""
    if not root.is_dir():
        raise AdapterError(f"{root}: not found (run data_engine.download rimone_dl)")
    want = set(members)
    extra = []
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(root).as_posix()
        if rel != STATE_FILE and rel not in want:
            extra.append(rel)
    if extra:
        raise AdapterError(f"{root}: {len(extra)} file(s) not on the member list, e.g. {extra[:3]}")
    missing = sorted(m for m in want if not (root / m).is_file())
    if missing:
        raise AdapterError(f"{root}: {len(missing)} listed member(s) missing, e.g. {missing[:3]}")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    data = members_list(a["members_list"])
    root_rel = a["root"]
    root = ctx.raw / root_rel
    check_layout(root, data["members"])               # names only; raises before anything is opened
    if not ctx.usable("train"):
        return
    values = {str(k).lower(): v for k, v in (a.get("label_values") or {}).items()}
    natives = Counter()
    for fname in sorted(data["images"], key=lambda f: data["images"][f]["member"]):
        v = data["images"][fname]
        native = values.get(str(v["label"]).lower())
        if native is None:
            raise AdapterError(f"{fname}: class {v['label']!r} not in label_values")
        path = root / v["member"]
        if path.stat().st_size != int(v["bytes"]):
            raise AdapterError(f"{v['member']}: {path.stat().st_size} bytes on disk, listed {v['bytes']}")
        with Image.open(path) as im:
            size = list(im.size)
        natives[native] += 1
        yield ctx.record(path, f"{root_rel}/{v['member']}", "train", labels=[native], size=size)
    for native, n in sorted(natives.items()):
        ctx.stats[f"label:{native}"] = n
