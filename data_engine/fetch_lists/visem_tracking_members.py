"""Build the VISEM-Tracking member list (fetch_config.yaml visem_tracking.hf.include_from) and the member review.

  uv run python -m data_engine.fetch_lists.visem_tracking_members      # writes visem_tracking_members.json + the review

VISEM_tracking.zip (the authors' Hugging Face copy SimulaMet-HOST/VISEM-Tracking @ 93baef7f; registry visem_tracking, its hf
ref) is one 6.37 GB zip that packs all 20 annotated videos, the four official validation videos included, so the snapshot
route (which can only take whole repository files) would download validation material. Instead only its end records and
central directory are read here (HTTP range requests on HF storage through fetchers.hf_file_source, after the ledger gate
and a check that the file's size and LFS sha256 equal the registered ones), and the list names exactly the members the
adapter needs: for each of the 16 training videos (registry adapter_args.train_videos) the frames on the one-per-second grid
(frame number N with N % frame_step == 0) that have a YOLO label file, i.e. images/<id>_frame_<N>.jpg and
labels/<id>_frame_<N>.txt. data_engine.download (hf.range_members) streams just those members; no byte of any other member is
transferred.

Central directory (read 2026-11-27): 88,313 file members, no folder entries, all deflated:
  VISEM_Tracking_Train_v4/Train/<id>/images/<id>_frame_<N>.jpg               29,370 (1,440-1,500 frames per video, N from 0)
  VISEM_Tracking_Train_v4/Train/<id>/labels/<id>_frame_<N>.txt               29,196 (video 23 has 174 frames without one)
  VISEM_Tracking_Train_v4/Train/<id>/labels_ftid/<id>_frame_<N>_with_ftid.txt 29,196
  VISEM_Tracking_Train_v4/Train/<id>/<id>.mp4 and <id>.txt                     20 + 20
  visem-extracted-30s-excluding-selected-20/<same>/<id>_<a>_<b>.mp4             336 unlabelled clips of other VISEM videos
  visem-extracted-30s-selected-20-videos-excluding-first-30s/<same>/...mp4      166 unlabelled clips of the 20 videos
  root: five participant / semen-analysis CSVs, sperm_counts_per_frame.csv (per-frame counts of all 20 videos, validation
  included: never fetched), an AVI, a PNG and a JPG.
with <id> the 20 bare video ids 11-15, 19, 21-24, 29, 30, 35, 36, 38, 47 (training) and 52, 54, 60, 82 (validation).

Review (written next to where the zip would sit, raw/visem_tracking/_downloads/VISEM_tracking.zip.members.txt): every file
member with keep or skip and the reason. A member outside the layout above, a Train/<id> folder outside the 20 known ids,
a selected member that matches visem_tracking.extract.exclude, or a validation member that the exclude does NOT match raises.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("visem_tracking_members.json")
ENTRY = "visem_tracking"
GROUP = "visem_tracking"
ROOT = "VISEM_Tracking_Train_v4/Train/"
VAL = (52, 54, 60, 82)                   # registry split.official.val (data descriptor Fig. 5; the authors' 'val' list)
TRAIN_MEMBER = re.compile(r"^VISEM_Tracking_Train_v4/Train/(?P<v>\d+)/(?:(?P<kind>images|labels|labels_ftid)/(?P<v2>\d+)_"
                          r"frame_(?P<n>\d+)(?P<suffix>\.jpg|\.txt|_with_ftid\.txt)|(?P<v3>\d+)\.(?P<ext>mp4|txt))$")
CLIP_DIRS = ("visem-extracted-30s-excluding-selected-20/visem-extracted-30s-excluding-selected-20/",
             "visem-extracted-30s-selected-20-videos-excluding-first-30s/"
             "visem-extracted-30s-selected-20-videos-excluding-first-30s/")
CLIP = re.compile(r"^(?P<v>\d+)_\d+_\d+\.mp4$")
ROOT_FILES = {"fatty_acids_serum_Train.csv", "fatty_acids_spermatoza_Train.csv", "participant_related_data_Train.csv",
              "semen_analysis_data_Train.csv", "sex_hormones_Train.csv", "sperm_counts_per_frame.csv", "image001.jpg",
              "tellekamer 2 - orientering - finne celler.avi", "vlcsnap-2019-08-16-06h53m30s393.png"}
SUFFIX = {"images": ".jpg", "labels": ".txt", "labels_ftid": "_with_ftid.txt"}


def excluded(name: str, exclude) -> bool:
    """Same matching as data_engine.download extract excludes: a glob also covers everything below it."""
    name = name.lstrip("/")
    return any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(name, p.rstrip("/") + "/*") for p in exclude)


def config_exclude() -> list[str]:
    from data_engine.fetchers import load_config
    return list(((load_config().get(GROUP) or {}).get("extract") or {}).get("exclude") or [])


def classify(names: list[str], train_videos, frame_step: int) -> tuple[list[str], dict[str, str], dict]:
    """(sorted kept members, {member: keep | skip reason}, counts). Raises ValueError on a member outside the layout, a
    video id outside train_videos + VAL, an id mismatch inside a name, or a kept frame without its label file."""
    train = {int(v) for v in train_videos}
    if train & set(VAL) or len(train) != 16:
        raise ValueError(f"train_videos must be the 16 training ids, disjoint from {VAL}: {sorted(train)}")
    files: dict[tuple[int, str], set[int]] = {}
    reason: dict[str, str] = {}
    for name in names:
        if name.endswith("/"):
            reason[name] = "skip:folder entry"
            continue
        m = TRAIN_MEMBER.match(name)
        if m:
            v = int(m["v"])
            if v not in train and v not in VAL:
                raise ValueError(f"unexpected video id in {name!r}")
            if (m["v2"] and int(m["v2"]) != v) or (m["v3"] and int(m["v3"]) != v) or \
                    (m["kind"] and m["suffix"] != SUFFIX[m["kind"]]):
                raise ValueError(f"inconsistent member name {name!r}")
            if v in VAL:
                reason[name] = "skip:official validation video (never fetched)"
            elif m["kind"] in ("images", "labels"):
                files.setdefault((v, m["kind"]), set()).add(int(m["n"]))
                reason[name] = "pending"
            elif m["kind"] == "labels_ftid":
                reason[name] = "skip:tracking-id copy of the labels (not used)"
            else:
                reason[name] = "skip:training video file (mp4 / label index; frames are read instead)"
            continue
        d = next((c for c in CLIP_DIRS if name.startswith(c)), None)
        if d is not None:
            m = CLIP.match(name[len(d):])
            if not m:
                raise ValueError(f"unexpected clip member {name!r}")
            reason[name] = ("skip:unlabelled clip of an official validation video" if int(m["v"]) in VAL
                            else "skip:unlabelled 30-second clip (no boxes)")
            continue
        if name in ROOT_FILES:
            reason[name] = ("skip:per-frame counts of all 20 videos, validation included (never fetched)"
                            if name == "sperm_counts_per_frame.csv" else "skip:participant data / example media (not used)")
            continue
        raise ValueError(f"unexpected member {name!r}")
    keep = []
    for v in sorted(train):
        imgs, labs = files.get((v, "images"), set()), files.get((v, "labels"), set())
        if not imgs:
            raise ValueError(f"training video {v} has no frames in the archive")
        for n in sorted(imgs | labs):
            img = f"{ROOT}{v}/images/{v}_frame_{n}.jpg"
            lab = f"{ROOT}{v}/labels/{v}_frame_{n}.txt"
            if n in imgs and n in labs and n % frame_step == 0:
                keep += [img, lab]
                reason[img] = reason[lab] = f"keep:training video {v}, frame {n} (N % {frame_step} == 0)"
                continue
            why = ("skip:frame without a label file" if n not in labs else "skip:label file without a frame"
                   if n not in imgs else f"skip:training frame off the one-per-second grid (N % {frame_step} != 0)")
            for member, have in ((img, n in imgs), (lab, n in labs)):
                if have:
                    reason[member] = why
    if "pending" in reason.values():
        raise ValueError("internal: unclassified members left")
    counts = Counter(r.split(" (", 1)[0] if not r.startswith("keep:") else "keep" for r in reason.values())
    counts["kept_frames"] = len(keep) // 2
    return sorted(keep), reason, dict(sorted(counts.items()))


def review_lines(infos, reason: dict[str, str], exclude) -> list[str]:
    """One line per file member in archive order: keep|skip, bytes, exclude-glob match, reason, name (tab-separated)."""
    out = []
    for i in infos:
        r = reason[i.filename]
        out.append("\t".join([r.split(":", 1)[0], str(i.file_size), "excluded" if excluded(i.filename, exclude) else "-",
                              r.split(":", 1)[1], i.filename]))
    return out


def build(write_review: bool = True) -> dict:
    from data_engine.download import raw_dir
    from data_engine.fetchers import _RangeFile, hf_file_source
    from data_engine.guard import assert_allowed_hf_repo
    from data_engine.registry.ledger import assert_download_allowed, load_entries
    entry = load_entries()[ENTRY]
    ref = next(r for r in entry["source"]["download"] if r["method"] == "hf")
    assert_allowed_hf_repo(ref["ref"], purpose="train")
    assert_download_allowed(ENTRY, f"https://huggingface.co/datasets/{ref['ref']}")
    fetch, size, meta = hf_file_source(ref["ref"], ref["filename"], ref["revision"])
    if size != int(ref["bytes"]) or meta.get("sha256") != ref["sha256"]:
        raise SystemExit(f"{ref['filename']}: {size} bytes / sha256 {meta.get('sha256')}, registered {ref['bytes']} / "
                         f"{ref['sha256']}: not listing a different file")
    with zipfile.ZipFile(_RangeFile(size, fetch)) as z:
        infos = z.infolist()
    a = entry["adapter_args"]
    keep, reason, counts = classify([i.filename for i in infos], a["train_videos"], int(a["frame_step"]))
    exclude = config_exclude()
    hit = [n for n in keep if excluded(n, exclude)]
    if hit:
        raise SystemExit(f"{len(hit)} listed members match {GROUP}.extract.exclude, e.g. {hit[:3]}")
    val = [i.filename for i in infos if "validation" in reason[i.filename]]
    missed = [n for n in val if not excluded(n, exclude)]
    if missed:
        raise SystemExit(f"{len(missed)} validation members escape {GROUP}.extract.exclude, e.g. {missed[:3]}")
    by = {i.filename: i for i in infos}
    data = {"group": GROUP, "source": f"hf://datasets/{ref['ref']}@{ref['revision']}/{ref['filename']}",
            "archive_bytes": size, "archive_sha256": meta["sha256"], "archive_members": len(infos),
            "rule": f"training videos {sorted(int(v) for v in a['train_videos'])}: images/<id>_frame_<N>.jpg + "
                    f"labels/<id>_frame_<N>.txt with N % {a['frame_step']} == 0 and both files present; nothing else",
            "counts": counts, "validation_members_excluded": len(val), "n_members": len(keep),
            "compressed_bytes": sum(by[n].compress_size for n in keep),
            "uncompressed_bytes": sum(by[n].file_size for n in keep),
            "sha256_of_names": hashlib.sha256("\n".join(keep).encode()).hexdigest(), "members": keep}
    if write_review:
        txt = raw_dir(entry) / "_downloads" / f"{ref['filename']}.members.txt"
        txt.parent.mkdir(parents=True, exist_ok=True)
        head = [f"# {ref['filename']} (hf {ref['ref']} @ {ref['revision']}, {size} bytes, sha256 {meta['sha256']}): "
                f"{len(infos)} file members; {len(keep)} kept ({data['compressed_bytes']} compressed bytes); "
                f"{len(val)} official-validation members, all matched by {GROUP}.extract.exclude. Counts: {counts}",
                "# columns: keep|skip, bytes, exclude-glob match, reason, member name (tab-separated, archive order)"]
        tmp = txt.with_name(txt.name + ".part")
        tmp.write_text("\n".join(head + review_lines(infos, reason, exclude)) + "\n")
        tmp.rename(txt)
        data["review"] = str(txt)
    return data


def main() -> int:
    data = build()
    OUT.write_text(json.dumps({k: v for k, v in data.items() if k != "review"}, indent=0) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "members"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
