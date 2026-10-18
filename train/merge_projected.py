"""Merge projection-sampling shards back into one SFT file in the original row order (feat-018 ablation A').

  uv run python -m train.merge_projected --data /home/prachh/work/mmbu/pilot/full.jsonl \
      --parts /home/prachh/work/mmbu/pilot/projected/part-*.jsonl --out /home/prachh/work/mmbu/pilot/full_projected.jsonl

Every row of --data must appear exactly once across the parts (each part line carries its source "row"); the output
keeps only the fields ms-swift trains on ({"messages", "images"}) and copies the metadata sidecar unchanged, so A' sees
exactly A's samples with only the projected rationales differing. Prints how many targets changed.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def merge(data: Path, parts: list[Path], out: Path, revert=None) -> dict:
    """`revert`: compiled pattern; a projected target matching it (and the original not) falls back to the original."""
    n = sum(1 for _ in open(data))
    rows: dict[int, dict] = {}
    for p in parts:
        for line in open(p):
            d = json.loads(line)
            i = d.pop("row")
            if i in rows:
                raise SystemExit(f"row {i} appears twice (in {p})")
            rows[i] = d
    if sorted(rows) != list(range(n)):
        raise SystemExit(f"parts cover {len(rows)} of {n} rows")
    changed = reverted = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(data) as src, open(out, "w") as f:
        for i, line in enumerate(src):
            orig = json.loads(line)
            new = {"messages": rows[i]["messages"], "images": rows[i]["images"]}
            if new["images"] != orig["images"] or [m["role"] for m in new["messages"]] != [m["role"] for m in orig["messages"]]:
                raise SystemExit(f"row {i}: images or roles differ from the source")
            a, b = new["messages"][-1]["content"], orig["messages"][-1]["content"]
            if revert is not None and a != b and revert.search(a) and not revert.search(b):
                new = {"messages": orig["messages"], "images": orig["images"]}
                reverted += 1
            changed += new["messages"][-1]["content"] != b
            f.write(json.dumps(new, ensure_ascii=False) + "\n")
    shutil.copyfile(data.with_suffix(".meta.jsonl"), out.with_suffix(".meta.jsonl"))
    return {"rows": n, "changed_targets": changed, "reverted_prompt_echo": reverted}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from train.projection_sampling import PROMPT_ECHO
    print(json.dumps(merge(Path(a.data), [Path(p) for p in a.parts], Path(a.out), PROMPT_ECHO)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
