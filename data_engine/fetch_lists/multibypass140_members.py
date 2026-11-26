"""Build the MultiBypass140 member list (fetch_config.yaml multibypass140.extract.include_from).

  uv run python -m data_engine.fetch_lists.multibypass140_members    # writes multibypass140_members.json beside it

The four video archives mix the fold-0 training, validation and test videos of both centres, and
multibypass06_corrected.zip holds the IAE pickles of every split of all five folds. With fetch_config
multibypass140.extract.range_members, `uv run python -m data_engine.download <entry>` requests only the members on this
list, by HTTP range requests (data_engine.fetchers.remote_zip_members), so no validation or test byte is downloaded:
  1. No list yet: the two fold-0 train pickles and the class tables are fetched; every zip ref is deferred.
  2. This script: the mp4 member path (adapter video_member) of every key of the two fold-0 TRAIN pickles, read with the
     adapter's no-globals unpickler and key checks (read_train_labels: 40 + 40 videos, disjoint), minus the registry's
     adapter_args.exclude_videos (union over the group's entries), plus the two fold-0 train IAE pickles. Once the IAE
     pickles are on disk, every GitHub-train video that is not an IAE-train key must be excluded (else the build stops):
     such a video sits in the IAE release's validation or test split (compliance section 4, cross-dataset overlap).
  3. With the list: the IAE pickles and the training videos are streamed, at most max_gb_per_run per run; between runs
     `python -m data_engine.adapters.custom.multibypass140 extract --delete-videos` writes the planned frames and
     deletes the mp4s.
No validation or test pickle is downloaded, so their keys are never known here: the list is built from the train keys.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from data_engine.adapters.custom.multibypass140 import (TRAIN_LABELS, load_pickle, read_train_labels, video_archive,
                                                        video_member)

OUT = Path(__file__).with_name("multibypass140_members.json")
RAW = Path("/home/prachh/work/mmbu/raw/multibypass140")
IAE_MEMBERS = ["multibypass06_corrected/labels/bern/labels/train/1fps_100_0_with_iae.pickle",
               "multibypass06_corrected/labels/strasbourg/labels/train/1fps_100_0_with_iae.pickle"]


def registry_excludes() -> set[str]:
    from data_engine.registry.ledger import load_entries
    return {v for e in load_entries().values() if (e.get("source") or {}).get("download_group") == "multibypass140"
            for v in (e.get("adapter_args") or {}).get("exclude_videos") or []}


def build(raw: Path = RAW, exclude: set[str] | None = None) -> dict:
    train = read_train_labels(raw)
    exclude = registry_excludes() if exclude is None else set(exclude)
    if exclude - set(train):
        raise SystemExit(f"exclude_videos {sorted(exclude - set(train))} are not fold-0 train keys")
    iae = {}
    for m in IAE_MEMBERS:
        if (raw / m).exists():
            iae.update(dict.fromkeys(load_pickle(raw / m)))
    if iae and set(train) - set(iae) - exclude:
        raise SystemExit(f"GitHub-train videos without IAE-train rows must be excluded: {sorted(set(train) - set(iae) - exclude)}")
    keep = sorted(set(train) - exclude)
    by_archive = defaultdict(list)
    for v in keep:
        by_archive[video_archive(v)].append(v)
    members = sorted(IAE_MEMBERS + [video_member(v) for v in keep])
    return {"group": "multibypass140",
            "rule": "mp4 of every key of the two fold-0 TRAIN pickles (adapter read_train_labels / video_member) + the two "
                    "fold-0 train IAE pickles of multibypass06_corrected.zip",
            "label_files": {c: {"file": f, "sha256": hashlib.sha256((raw / f).read_bytes()).hexdigest()}
                            for c, f in TRAIN_LABELS.items()},
            "excluded_videos": sorted(exclude),
            "iae_train_keys_checked": bool(iae), "iae_only_keys": sorted(set(iae) - set(train)),
            "videos_per_archive": {k: v for k, v in sorted(by_archive.items())},
            "multibypass06_corrected.zip": IAE_MEMBERS,
            "n_members": len(members), "members": members}


def main() -> int:
    data = build()
    OUT.write_text(json.dumps(data, indent=0) + "\n")
    print(json.dumps({k: (v if k != "members" else len(v)) for k, v in data.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
