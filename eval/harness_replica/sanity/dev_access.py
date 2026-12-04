"""Dev-set access (feat-011). QUARANTINE-ALLOWED MODULE (configs/denylist.yaml quarantine_allowed_modules).

The MMBU dev set may be used ONLY for (docs/compliance.md section 2): (a) aggregate design statistics with no
per-item strings, (b) parse/format sanity checks of our outputs, (c) perceptual-hash decontamination, (d) one
judge-scored run of the frozen final model, (e) judge-scoring our checkpoints and the stock bases with the strict
official parser, to choose among checkpoints and to decide which datasets to add (sanity/dev_score.py; basis:
docs/compliance.md section 2 (e), user approval 2026-11-26, after the organizers' Submission Guide asked teams to
disclose "how the public dev set was used (checkpoint or data selection only)"). Only aggregate scores leave the
quarantine; per-item predictions and judgments stay inside it. Never: tuning on dev (prompts, decoding, processor or
training settings), training on dev, or copying any label, option, question text or metadata value into code, the
registry, generators, prompts or training data. Every access is logged by data_engine.guard to dev_access.log.

  uv run python -m eval.harness_replica.sanity.dev_access fetch      # snapshot into /home/prachh/work/mmbu/dev_quarantine
  uv run python -m eval.harness_replica.sanity.dev_access schema     # column names/types only
  uv run python -m eval.harness_replica.sanity.dev_access stats      # aggregate design statistics (numbers only)
  uv run python -m eval.harness_replica.sanity.dev_access revision   # local snapshot vs Hub head: commit hashes and dates
  uv run python -m eval.harness_replica.sanity.dev_access fetch <commit>   # that commit side by side (snapshot_dir)
  uv run python -m eval.harness_replica.sanity.dev_access count [<commit>] # item and image counts (numbers only)

revision (2026-12-04; the organizers' FAQ says the public dev set was updated twice to fix and reword questions) reports
only the commit hash and date of the local snapshot (plus the time it was fetched) and of the Hub's head of main. The
local commit comes from huggingface_hub's own bookkeeping of the snapshot (revision_of); the dates come from the Hub's
commit list of the repository. No dev file, file name, count or content is read into the report, and commit titles and
messages are never printed.
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from data_engine.guard import assert_allowed_hf_repo, assert_not_quarantined

REPO = "mmbu/mmbu-public"
DEV = Path("/home/prachh/work/mmbu/dev_quarantine")
STATS_OUT = Path("/home/prachh/work/mmbu/logs/dev_design_stats.json")
HF_META = Path(".cache") / "huggingface"                 # snapshot_download(local_dir=...)'s bookkeeping folder
CACHE_REPO = "datasets--" + REPO.replace("/", "--")      # fetch()'s cache_dir folder (refs/main: the fetched commit)
SNAPSHOT = "mmbu-public"                                 # DEV / SNAPSHOT: the copy dev_score and stats read
_SHA = re.compile(r"[0-9a-f]{40}")
IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


def snapshot_dir(commit: str | None = None) -> Path:
    """DEV/mmbu-public (commit None: the copy dev_score and stats read), or DEV/mmbu-public@<first 12 hex digits>: a
    side-by-side snapshot of that commit, which nothing scores on."""
    if commit is None:
        return DEV / SNAPSHOT
    if not _SHA.fullmatch(commit):
        raise ValueError("a side-by-side snapshot is named by a full 40-hex commit hash")
    return DEV / f"{SNAPSHOT}@{commit[:12]}"


def fetch(commit: str | None = None) -> Path:
    """Snapshot of the dev repo into the quarantine. Without commit: the head of main into DEV/mmbu-public, updated in
    place. With a commit hash (2026-12-04, e.g. revision's remote head): that commit into its own folder
    snapshot_dir(commit), side by side, so that the copy every earlier dev score was computed on (and any scoring run
    reading it) stays as it is until someone decides to move dev scoring to the new revision; its reference hashes are
    built from that folder (data_engine/decontam/build_reference_hashes.py --set mmbu_dev --dev-dir)."""
    from huggingface_hub import snapshot_download
    assert_allowed_hf_repo(REPO, purpose="reference")
    dest = snapshot_dir(commit)
    assert_not_quarantined(dest)
    return Path(snapshot_download(REPO, repo_type="dataset", revision=commit, local_dir=dest, cache_dir=DEV / ".cache"))


def count(commit: str | None = None) -> dict:
    """Numbers only: records in a snapshot's metadata.jsonl (None without one) and image files in it (outside
    huggingface_hub's .cache folder). commit: as snapshot_dir."""
    root = snapshot_dir(commit)
    assert_not_quarantined(root)
    items = None
    if (root / "metadata.jsonl").is_file():
        with open(root / "metadata.jsonl") as f:
            items = sum(1 for line in f if line.strip())
    images = sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_SUFFIXES
                 and HF_META.parts[0] not in p.relative_to(root).parts)
    return {"items": items, "images": images}


def _tables() -> list[Path]:
    assert_not_quarantined(DEV)
    return sorted(p for p in (DEV / "mmbu-public").rglob("*") if p.suffix in (".parquet", ".arrow"))


def schema() -> dict:
    from data_engine.decontam.build_reference_hashes import table_schema
    return {p.relative_to(DEV).as_posix(): table_schema(p) for p in _tables()}


def _jpeg_quality(data: bytes) -> int | None:
    """Estimate libjpeg quality from the first luminance quantization table (no content is kept)."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        q = getattr(im, "quantization", None)
        if not q:
            return None
        t = q[0]
        std = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29,
               51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121,
               120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
        scale = statistics.mean(100.0 * t[i] / std[i] for i in range(64))
        return round((200 - scale) / 2) if scale <= 100 else round(5000 / scale)
    except Exception:
        return None


def _overlay(im) -> dict | None:
    """Saturated-primary stroke pixels as a fraction and their dominant colour bucket (aggregate only)."""
    import numpy as np
    from data_engine.decontam.hashing import overlay_mask
    a = np.asarray(im.convert("RGB"))
    m = overlay_mask(im)
    if m.mean() < 0.0005:
        return None
    px = a[m]
    r, g, b = (int(v) for v in px.mean(axis=0))
    colour = max({"red": r - (g + b) / 2, "green": g - (r + b) / 2, "blue": b - (r + g) / 2,
                  "yellow": (r + g) / 2 - b, "cyan": (g + b) / 2 - r, "magenta": (r + b) / 2 - g}.items(), key=lambda kv: kv[1])[0]
    return {"frac": float(m.mean()), "colour": colour}


def stats(max_items: int | None = None) -> dict:
    """Aggregate design statistics. Only counts, histograms and quantiles are returned; no strings from items.
    Layout: <dev>/mmbu-public/images/* and metadata.jsonl (one record per item)."""
    import numpy as np
    from PIL import Image
    root = DEV / "mmbu-public"
    assert_not_quarantined(root)
    sizes, quals, fmts, colours, overlays = [], [], Counter(), Counter(), 0
    for i, p in enumerate(sorted((root / "images").iterdir())):
        if max_items and i >= max_items:
            break
        data = p.read_bytes()
        im = Image.open(io.BytesIO(data))
        sizes.append(im.size)
        fmts[im.format or "?"] += 1
        if im.format == "JPEG":
            q = _jpeg_quality(data)
            if q:
                quals.append(q)
        ov = _overlay(im)
        if ov:
            overlays += 1
            colours[ov["colour"]] += 1
    opt_counts, q_words, kinds, context_prefix, n = Counter(), [], Counter(), 0, 0
    colour_by_kind = Counter()
    for line in open(root / "metadata.jsonl"):
        d = json.loads(line)
        n += 1
        t0 = (d.get("task") or "").lower()
        kind0 = "mask" if "from segmentation" in t0 else "box" if "from detection" in t0 else None
        fn = str(d.get("file_name") or "")
        img = next((c for c in (root / fn, root / "images" / Path(fn).name) if fn and c.is_file()), None)
        if kind0 and img is not None:
            ov = _overlay(Image.open(img))
            colour_by_kind[f"{kind0}:{ov['colour'] if ov else 'none'}"] += 1
        opts = d.get("options") or ""
        k = len(re.findall(r"(?m)^\s*[A-Z][.)]\s", opts)) or len(re.findall(r"'[^']*'|\"[^\"]*\"", opts))
        opt_counts[k] += 1
        q = d.get("question") or ""
        q_words.append(len(q.split()))
        context_prefix += q.strip().lower().startswith("context:")
        t = (d.get("task") or "").lower()
        kinds["detection" if t.startswith("object detection") else "mask" if "from segmentation" in t
              else "box" if "from detection" in t else "other"] += 1
    longest = [max(s) for s in sizes]
    pct = lambda xs, ps: [float(np.percentile(xs, p)) for p in ps] if xs else []     # noqa: E731
    out = {"items": n, "images": len(sizes), "formats": dict(fmts),
           "longest_side_pct_5_25_50_75_95": pct(longest, [5, 25, 50, 75, 95]),
           "share_longest_side_le_512": float(np.mean([x <= 512 for x in longest])) if longest else None,
           "share_square": float(np.mean([w == h for w, h in sizes])) if sizes else None,
           "jpeg_quality_pct_5_25_50_75_95": pct(quals, [5, 25, 50, 75, 95]),
           "overlay_share": overlays / max(1, len(sizes)), "overlay_colours": dict(colours),
           "option_count_hist": dict(sorted(opt_counts.items())), "question_words_pct_5_50_95": pct(q_words, [5, 50, 95]),
           "share_questions_with_context_prefix": context_prefix / max(1, n), "task_kind_counts": dict(kinds),
           "overlay_colour_by_kind": dict(sorted(colour_by_kind.items()))}
    STATS_OUT.write_text(json.dumps(out, indent=1))
    return out


def _iso(t) -> str | None:
    """A datetime or a unix time as an ISO 8601 UTC string (None stays None)."""
    if t is None:
        return None
    if not isinstance(t, _dt.datetime):
        t = _dt.datetime.fromtimestamp(float(t), _dt.timezone.utc)
    elif t.tzinfo is None:
        t = t.replace(tzinfo=_dt.timezone.utc)
    return t.astimezone(_dt.timezone.utc).isoformat(timespec="seconds")


def revision_of(snapshot: Path, dev: Path | None = None) -> dict:
    """The commit a local snapshot was fetched at, from huggingface_hub's bookkeeping only: the download metadata
    <snapshot>/.cache/huggingface/download/**/*.metadata (line 1 the commit hash, line 3 the unix time it was written),
    else the tree cache <snapshot>/.cache/huggingface/trees/<commit>.json, else fetch()'s cache ref
    <dev>/.cache/<CACHE_REPO>/refs/main. Returns {"commit", "fetched", "other_commits"}: the commit of most files, the
    latest write time, and any other commit seen (a partial re-fetch); hashes and times only."""
    dev = DEV if dev is None else dev
    commits, times = Counter(), []
    for m in sorted((snapshot / HF_META / "download").rglob("*.metadata")):
        lines = m.read_text().splitlines()
        if len(lines) >= 3 and _SHA.fullmatch(lines[0].strip()):
            commits[lines[0].strip()] += 1
            try:
                times.append(float(lines[2]))
            except ValueError:
                pass
    if not commits:
        for t in (snapshot / HF_META / "trees").glob("*.json"):
            if _SHA.fullmatch(t.stem):
                commits[t.stem] += 1
                times.append(t.stat().st_mtime)
    if not commits:
        ref = dev / ".cache" / CACHE_REPO / "refs" / "main"
        if ref.is_file() and _SHA.fullmatch(ref.read_text().strip()):
            commits[ref.read_text().strip()] += 1
            times.append(ref.stat().st_mtime)
    ranked = [c for c, _ in sorted(commits.items(), key=lambda kv: (-kv[1], kv[0]))]
    return {"commit": ranked[0] if ranked else None, "fetched": _iso(max(times)) if times else None,
            "other_commits": ranked[1:]}


def revision(api=None) -> dict:
    """Local snapshot vs the Hub's head of main: commit hashes and dates only (module docstring). api: a
    huggingface_hub.HfApi (default: a new one, which reads HF_TOKEN); only list_repo_commits is called, and only each
    commit's id and date are used."""
    root = snapshot_dir()
    assert_not_quarantined(root)                         # logged to dev_access.log
    local = revision_of(root)
    assert_allowed_hf_repo(REPO, purpose="reference")    # logged to reference_access.log (commit list only, no files)
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    history = list(api.list_repo_commits(REPO, repo_type="dataset"))     # newest first: [0] is the head of main
    dates = {c.commit_id: _iso(c.created_at) for c in history}
    head = history[0] if history else None
    out = {"repo": REPO,
           "local": {"commit": local["commit"], "date": dates.get(local["commit"]), "fetched": local["fetched"]},
           "remote": {"commit": head.commit_id if head else None, "date": _iso(head.created_at) if head else None}}
    if local["other_commits"]:
        out["local"]["other_commits"] = local["other_commits"]
    out["same"] = local["commit"] is not None and local["commit"] == out["remote"]["commit"]
    return out


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "stats"
    if cmd == "fetch":
        print(fetch(argv[1] if len(argv) > 1 else None))
    elif cmd == "count":
        print(json.dumps(count(argv[1] if len(argv) > 1 else None)))
    elif cmd == "schema":
        print(json.dumps(schema(), indent=1))
    elif cmd == "revision":
        print(json.dumps(revision(), indent=1))
    else:
        print(json.dumps(stats(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
