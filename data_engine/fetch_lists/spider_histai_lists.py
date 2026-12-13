"""Keep lists of the SPIDER entries (registry spider_histai_skin / _colorectal / _thorax / _breast), built AFTER the user's
stamp from each organ's metadata.json (fetch_config <group>.hf.tar_stream reads its index_member by range requests into
raw/<group>/_index/<index_member>; nothing else of the archive is read before the list exists).

  uv run python -m data_engine.fetch_lists.spider_histai_lists propose <entry_id>   # print a schema proposal and counts
  uv run python -m data_engine.fetch_lists.spider_histai_lists keep <entry_id>      # write raw/<group>/_fetch/keep.json

Why a list: each organ ships as one plain tar in 5 GiB parts ('cat spider-<organ>.tar.* | tar -xvf -') holding images/
(every central and context patch of the official TRAIN and TEST splits) and metadata.json. The archive is read through
once and only the listed members are written (download._hf_tar_stream), so no test patch is ever written.

The release's code (scripts/spider_dataset.py, convert_to_imagenet.py) sits behind the gate, so the metadata layout is
not known at registration. The cards say what it holds: per sample a class, a slide and a split (convert_to_imagenet
writes <split>/<class>/<slide>/<image>) and the 24 context patches that form the 5 x 5 grid around the central patch
(context sizes 5, 3 or 1). Hence two steps after the stamp:
1. `propose` reads the index and prints a schema guess (which field is the class, slide, split, central file, context
   list and its layout) with the counts it gives; a person checks them against the cards and the paper and writes the
   schema into the entry's adapter_args.schema (numbers and field names only).
2. `keep` applies that schema strictly and writes the list: official TRAIN samples only; at most per_class_cap per class,
   picked round-robin over the class's slides (one sample per slide per round, in a fixed hash order) so the kept set
   spans as many slides as possible; each kept sample's central patch and its 3 x 3 neighbourhood. It stops (exit 1) if
   the counts differ from adapter_args.expected, a class string is not registered, a slide occurs in both splits, or a
   listed member is any test sample's central or context patch.
The written list (outside git) carries the normalized samples the adapter reads (data_engine.adapters.custom.spider_histai).

Found at the first member review (SPIDER-thorax, 2026-12-13): the archive holds ONE top-level folder, SPIDER-thorax/
(metadata.json first, then images/ with every patch in one flat folder), so fetch_config index_member names
'SPIDER-thorax/metadata.json' and the schema's path_prefix is 'SPIDER-thorax/images/'. metadata.json is a list of records
{slide_id, image_name, context_info, class, split}; context_info maps '<row>_<col>' to a file name for the 24 cells
around the centre. The release's reader scripts/spider_dataset.py (git blob 271a2a0b, read as text, never run) pastes
cell '<i>_<j>' at x = j * 224, y = i * 224, takes the centre from image_name, leaves an unlisted cell blank and loads every
patch from images/<name>: context_layout 'dict_row_col'. The records carry no sample id, so a sample's id is its central
member name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

LAYOUTS = ("row_major_25", "row_major_24", "nested_5x5", "dict_row_col")
# dict_row_col: the release's own layout (metadata.json of histai/SPIDER-thorax, read 2026-12-13): a mapping
# '<row>_<col>' -> file name over the 5 x 5 grid without the centre, which scripts/spider_dataset.py (git blob 271a2a0b,
# read as text) pastes at x = col * 224, y = row * 224 and takes from image_name; a cell it does not list stays empty.
CELLS = frozenset(f"{r}_{c}" for r in range(5) for c in range(5))
ALIASES = {"class": ("class", "label", "class_name", "category", "target"),
           "slide": ("slide", "slide_id", "slide_name", "wsi", "wsi_id", "wsi_name"),
           "split": ("split", "subset", "set", "fold"),
           "central": ("image", "image_name", "image_path", "path", "file", "filename", "file_name", "center", "centre",
                       "central", "central_patch", "center_patch", "patch"),
           "context": ("context", "context_info", "context_patches", "neighbors", "neighbours", "patches", "grid",
                       "context_images"),
           "id": ("id", "sample_id", "uid", "name")}


class SchemaError(ValueError):
    pass


def _h(s: str) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def class_key(s: str) -> str:
    """Case, typography and spacing folded: 'Kaposi’s sarcoma' and "kaposi's  Sarcoma" give one key."""
    s = unicodedata.normalize("NFKC", str(s)).replace("’", "'").replace("‘", "'")
    return " ".join(s.casefold().split())


def sample_list(meta, schema: dict | None = None) -> list[dict]:
    """The per-sample dicts of the index: the JSON itself (a list), the list under schema['samples'], or the values of a
    mapping {sample id: dict} (schema['samples'] == '<dict>', the sample id then given by the key)."""
    key = (schema or {}).get("samples")
    if key == "<dict>":
        if not isinstance(meta, dict) or not all(isinstance(v, dict) for v in meta.values()):
            raise SchemaError("schema samples '<dict>' needs a mapping of sample id -> sample")
        return [{"__key__": k, **v} for k, v in meta.items()]
    obj = meta[key] if key else meta
    if not isinstance(obj, list) or not all(isinstance(v, dict) for v in obj):
        raise SchemaError(f"no list of sample dicts at {key or 'the top level'}")
    return obj


def propose(meta) -> dict:
    """A schema guess from the index's shape and the ALIASES (never applied silently: a person confirms it)."""
    if isinstance(meta, list):
        key = None
    elif isinstance(meta, dict) and meta and all(isinstance(v, dict) for v in meta.values()):
        key = "<dict>"
    elif isinstance(meta, dict):
        lists = [k for k, v in meta.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if len(lists) != 1:
            raise SchemaError(f"cannot find THE sample list: list-valued keys {lists}")
        key = lists[0]
    else:
        raise SchemaError(f"unexpected index type {type(meta).__name__}")
    rows = sample_list(meta, {"samples": key})
    fields = set(rows[0])
    schema = {"samples": key}
    for role, names in ALIASES.items():
        hit = [n for n in names if n in fields]
        schema[role] = hit[0] if hit else ("__key__" if role == "id" and key == "<dict>" else None)
    ctx = schema.get("context")
    if ctx:
        v = rows[0][ctx]
        if isinstance(v, list) and len(v) == 5 and all(isinstance(r, list) and len(r) == 5 for r in v):
            schema["context_layout"] = "nested_5x5"
        elif isinstance(v, list) and len(v) in (24, 25):
            schema["context_layout"] = f"row_major_{len(v)}"
        elif isinstance(v, dict) and v and set(map(str, v)) <= CELLS:
            schema["context_layout"] = "dict_row_col"
        else:
            schema["context_layout"] = None
    else:
        schema["context_layout"] = None
    vals = Counter(str(r.get(schema["split"])) for r in rows) if schema.get("split") else Counter()
    schema["split_values"] = {"train": next((v for v in vals if v.lower() in ("train", "training")), None),
                              "test": next((v for v in vals if v.lower() in ("test", "testing")), None)}
    schema["path_prefix"] = ""
    return schema


def grid5(row: dict, schema: dict) -> list[list[str | None]]:
    """The 5 x 5 grid of member names around a sample (row-major from the top-left), its centre the central patch."""
    prefix = schema.get("path_prefix") or ""
    central = row[schema["central"]]

    def name(v):
        return None if v in (None, "") else prefix + str(v)
    raw = row[schema["context"]]
    lay = schema.get("context_layout")
    if lay == "nested_5x5":
        flat = [v for r in raw for v in r]
    elif lay == "row_major_25":
        flat = list(raw)
    elif lay == "row_major_24":
        flat = list(raw[:12]) + [central] + list(raw[12:])
    elif lay == "dict_row_col":
        if not isinstance(raw, dict):
            raise SchemaError(f"sample {central!r}: context_layout dict_row_col needs a mapping, got {type(raw).__name__}")
        odd = sorted(str(k) for k in raw if str(k) not in CELLS)
        if odd:
            raise SchemaError(f"sample {central!r}: context keys {odd[:3]} are not '<row>_<col>' cells of the 5 x 5 grid")
        cell = {str(k): v for k, v in raw.items()}
        flat = [cell.get(f"{r}_{c}", central if (r, c) == (2, 2) else None) for r in range(5) for c in range(5)]
    else:
        raise SchemaError(f"context_layout must be one of {LAYOUTS}, got {lay!r}")
    if len(flat) != 25:
        raise SchemaError(f"sample {central!r}: {len(flat)} grid cells, expected 25")
    if flat[12] != central:
        raise SchemaError(f"sample {central!r}: grid centre is {flat[12]!r}, not the central patch")
    g = [[name(v) for v in flat[r * 5:(r + 1) * 5]] for r in range(5)]
    return g


def normalize(meta, schema: dict, natives: list[str]) -> list[dict]:
    """[{id, native, slide, split ('train' | 'test'), central, grid5}] under a CONFIRMED schema; raises SchemaError on a
    missing field, an unknown split value or a class string that matches no registered native (after class_key)."""
    for k in ("class", "slide", "split", "central", "context", "context_layout"):
        if not schema.get(k):
            raise SchemaError(f"adapter_args.schema.{k} is not set (confirm the schema at the member review)")
    by_key = {class_key(n): n for n in natives}
    sv = schema.get("split_values") or {}
    split_of = {str(sv.get("train")): "train", str(sv.get("test")): "test"}
    out, unknown = [], Counter()
    for row in sample_list(meta, schema):
        native = by_key.get(class_key(row[schema["class"]]))
        if native is None:
            unknown[str(row[schema["class"]])] += 1
            continue
        split = split_of.get(str(row[schema["split"]]))
        if split is None:
            raise SchemaError(f"split value {row[schema['split']]!r} is neither {sv.get('train')!r} nor {sv.get('test')!r}")
        g = grid5(row, schema)
        sid = str(row[schema["id"]]) if schema.get("id") else g[2][2]
        out.append({"id": sid, "native": native, "slide": str(row[schema["slide"]]), "split": split,
                    "central": g[2][2], "grid5": g, "class_string": str(row[schema["class"]])})
    if unknown:
        raise SchemaError(f"class strings not registered: {dict(unknown)}")
    return out


def counts(samples: list[dict]) -> dict:
    return {"samples": len(samples), "train": sum(s["split"] == "train" for s in samples),
            "test": sum(s["split"] == "test" for s in samples), "slides": len({s["slide"] for s in samples}),
            "classes": dict(sorted(Counter(s["native"] for s in samples).items()))}


def check(samples: list[dict], expected: dict) -> list[str]:
    """Differences from adapter_args.expected (the cards' class table, the paper's Table 1) and split integrity."""
    c, errs = counts(samples), []
    for k in ("samples", "train", "test", "slides"):
        if expected.get(k) is not None and c[k] != expected[k]:
            errs.append(f"{k}: index {c[k]} vs expected {expected[k]}")
    if expected.get("classes") and c["classes"] != expected["classes"]:
        diff = {k: (c["classes"].get(k), v) for k, v in expected["classes"].items() if c["classes"].get(k) != v}
        errs.append(f"per-class central patches differ (index, card): {diff}")
    tr = {s["slide"] for s in samples if s["split"] == "train"}
    te = {s["slide"] for s in samples if s["split"] == "test"}
    if tr & te:
        errs.append(f"{len(tr & te)} slides are in both splits, e.g. {sorted(tr & te)[:3]}")
    ids = Counter(s["id"] for s in samples)
    dup = [k for k, n in ids.items() if n > 1]
    if dup:
        errs.append(f"{len(dup)} sample ids occur twice, e.g. {dup[:3]}")
    return errs


def select(samples: list[dict], cap: int) -> list[dict]:
    """Official TRAIN samples only; per class at most `cap`, round-robin over the class's slides (slides and the samples
    of a slide in a fixed hash order), so a capped class keeps as many slides as it can."""
    by_class: dict = defaultdict(lambda: defaultdict(list))
    for s in samples:
        if s["split"] == "train":
            by_class[s["native"]][s["slide"]].append(s)
    kept = []
    for native in sorted(by_class):
        slides = by_class[native]
        order = sorted(slides, key=lambda sl: (_h(f"{native}|{sl}"), sl))
        queues = {sl: sorted(slides[sl], key=lambda s: (_h(s["id"]), s["id"])) for sl in order}
        pos = dict.fromkeys(order, 0)
        picked: list[dict] = []
        while len(picked) < cap:
            took = False
            for sl in order:
                if pos[sl] < len(queues[sl]) and len(picked) < cap:
                    picked.append(queues[sl][pos[sl]])
                    pos[sl] += 1
                    took = True
            if not took:
                break
        kept += picked
    return kept


def grid3(s: dict) -> list[list[str | None]]:
    return [row[1:4] for row in s["grid5"][1:4]]


def members_of(kept: list[dict]) -> list[str]:
    return sorted({n for s in kept for row in grid3(s) for n in row if n})


def test_names(samples: list[dict]) -> set[str]:
    return {n for s in samples if s["split"] == "test" for row in s["grid5"] for n in row if n}


def build(entry: dict, meta, index_sha256: str = "") -> dict:
    """The keep list document for one entry (raises SchemaError / ValueError on any check)."""
    from data_engine.download import names_sha256
    args = entry["adapter_args"]
    natives = [lab["native"] for lab in entry["labels"]]
    samples = normalize(meta, args.get("schema") or {}, natives)
    errs = check(samples, args.get("expected") or {})
    if errs:
        raise ValueError(f"{entry['id']}: index check failed: " + "; ".join(errs))
    kept = select(samples, int(args["per_class_cap"]))
    names = members_of(kept)
    leak = sorted(set(names) & test_names(samples))
    if leak:
        raise ValueError(f"{entry['id']}: {len(leak)} listed members are test-sample patches, e.g. {leak[:3]}")
    observed = sorted({(s["class_string"], s["native"]) for s in samples})
    return {"entry": entry["id"], "built": time.strftime("%Y-%m-%dT%H:%M:%S"), "index_sha256": index_sha256,
            "schema": args["schema"], "per_class_cap": int(args["per_class_cap"]), "context": 3,
            "counts": counts(samples), "kept": counts(kept), "kept_slides": len({s["slide"] for s in kept}),
            "class_strings": {a: b for a, b in observed},
            "samples": [{"id": s["id"], "native": s["native"], "slide": s["slide"], "split": s["split"],
                         "central": s["central"], "grid3": grid3(s)} for s in kept],
            "members": names, "sha256_of_names": names_sha256(names)}


def _paths(entry: dict, raw_root: Path) -> tuple[Path, Path]:
    from data_engine.download import group_file
    from data_engine.fetchers import load_config
    group = entry["source"]["download_group"]
    scfg = ((load_config().get(group) or {}).get("hf") or {}).get("tar_stream") or {}
    dest = raw_root / group
    return dest / "_index" / str(scfg.get("index_member") or "metadata.json"), group_file(dest, scfg.get("keep_from"))


def main(argv: list[str]) -> int:
    from data_engine.download import RAW
    from data_engine.guard import assert_not_quarantined
    from data_engine.registry.ledger import load_entries
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["propose", "keep"])
    ap.add_argument("entry")
    ap.add_argument("--raw-root", default=str(RAW))
    a = ap.parse_args(argv)
    entry = load_entries()[a.entry]
    index, keep_path = _paths(entry, Path(a.raw_root))
    assert_not_quarantined(index)
    blob = index.read_bytes()
    meta = json.loads(blob)
    if a.action == "propose":
        schema = propose(meta)
        print(json.dumps({"proposed_schema": schema}, indent=1))
        try:
            c = counts(normalize(meta, schema, [lab["native"] for lab in entry["labels"]]))
            print(json.dumps({"counts_under_proposal": c, "expected": entry["adapter_args"].get("expected")}, indent=1))
        except (SchemaError, KeyError) as e:
            print(f"proposal does not normalize yet: {e}")
        return 0
    try:
        doc = build(entry, meta, hashlib.sha256(blob).hexdigest())
    except (SchemaError, ValueError, KeyError) as e:
        print(f"keep list NOT written: {e}")
        return 1
    keep_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = keep_path.with_name(f".{keep_path.name}.tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(keep_path)
    print(f"{keep_path}: {len(doc['samples'])} samples, {len(doc['members'])} members, kept {doc['kept']['train']} of "
          f"{doc['counts']['train']} train samples from {doc['kept_slides']} slides, sha256_of_names "
          f"{doc['sha256_of_names']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
