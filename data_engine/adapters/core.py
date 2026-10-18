"""Adapter framework: registry entry + raw dataset directory -> canonical records (feat-013).

A canonical record is a JSON-serializable dict:
  dataset_id, image (path), relpath, official_split, split ("train" | "holdout"), group,
  labels [native...]                       image-level labels
  boxes [[x, y, w, h]...], box_labels      pixel boxes in the raw-image frame
  mask (path to a label map aligned with the image) + mask_values {"<pixel value>": native} + mask_labels
  segments [{"label", "segmentation"}]     COCO polygons/RLE or YOLO-seg polygons (pixel coordinates)
  count (int | None), size [w, h] | None
Compliance (docs/compliance.md): records of an official TEST split are never produced, and adapters decide
the split from paths/tables BEFORE reading any image, mask or annotation file of that split. Items whose
split cannot be determined for a dataset with official splits are skipped. `holdout` is a deterministic
group-hash slice reserved for MSV-ID; it never enters training shards.

Adapter args (registry `adapter_args`, finalized when the dataset is downloaded and its layout inspected):
  split_from: dir | col:<name> | re:<regex with (?P<s>...)> | lists      (omit when there are no official splits)
  split_map: {raw name: train|val|test}    split_lists: {train: <file>, val: <file>, test: <file>}
  split_default: train                     group_from: image | parent | col:<name> | re:<regex with (?P<g>...)>
  holdout_frac: 0.08                       parts: [ {...arg overrides...}, ... ]  (run the adapter once per part)

Compact cache (data_engine/compact.py): iter_dataset reads <compact root>/<entry id>/ instead of running the adapter
when that cache's manifest matches the entry's adapter configuration (compact_config_hash). While the raw files are
still on disk, the adapter runs on them instead if the adapter CODE changed or the raw files changed (raw_fingerprint:
e.g. a deferred download completed) since the cache was built.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image

from data_engine.adapters.masks import parse_color

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
SPLIT_ALIASES = {"train": "train", "training": "train", "trn": "train", "val": "val", "valid": "val",
                 "validation": "val", "dev": "val", "test": "test", "testing": "test", "tst": "test"}
DEFAULT_HOLDOUT_FRAC = 0.08
COMPACT_VERSION = 1
RAW_RELEASED = "RAW_RELEASED"            # marker left in a raw dir whose files were deleted after compaction


class AdapterError(RuntimeError):
    pass


def walk_images(root: Path, exts: set[str] | None = None) -> Iterator[str]:
    """Relative posix paths of image files under root, in deterministic order."""
    exts = exts or IMG_EXTS
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            if Path(fn).suffix.lower() in exts:
                yield Path(dirpath, fn).relative_to(root).as_posix()


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def clip_box(box, width: int | None, height: int | None) -> list[float]:
    x, y, w, h = (float(v) for v in box)
    if width is None or height is None:
        return [x, y, w, h]
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(width), x + w), min(float(height), y + h)
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


@dataclass
class Context:
    entry: dict
    raw: Path
    work: Path
    args: dict
    stats: Counter = field(default_factory=Counter)
    _split_sets: dict | None = None

    # ---- splits -------------------------------------------------------------------------------------
    def _alias(self, name: str) -> str | None:
        m = self.args.get("split_map") or {}
        if name in m:
            return m[name]
        return SPLIT_ALIASES.get(str(name).strip().lower())

    def official_split(self, relpath: str, row: dict | None = None) -> str:
        spec = self.args.get("split_from")
        found = None
        if spec == "dir":
            for part in Path(relpath).parts[:-1]:
                found = self._alias(part)
                if found:
                    break
        elif spec == "lists":
            if self._split_sets is None:
                self._split_sets = {}
                for split, f in (self.args.get("split_lists") or {}).items():
                    names = (self.raw / f).read_text().split()
                    self._split_sets[split] = {Path(n).name for n in names}
            base = Path(relpath).name
            hits = [s for s, names in self._split_sets.items() if base in names]
            found = hits[0] if len(hits) == 1 else ("test" if "test" in hits else None)
        elif spec and spec.startswith("col:"):
            found = self._alias(str((row or {}).get(spec[4:], "")))
        elif spec and spec.startswith("re:"):
            m = re.search(spec[3:], relpath)
            if m:
                found = self._alias(m.groupdict().get("s") or m.group(0))
        elif spec is not None:
            raise AdapterError(f"unknown split_from {spec!r}")
        if found:
            return found
        return self.args.get("split_default", "train" if spec is None else "unknown")

    def usable(self, split: str) -> bool:
        """Call BEFORE reading an item's files. Test and undeterminable splits are never read."""
        ok = split != "test" and split in set(self.entry["split"].get("use", ["train", "val"]))
        if not ok:
            self.stats[f"skipped_split:{split}"] += 1
        return ok

    # ---- groups and holdout --------------------------------------------------------------------------
    def group(self, relpath: str, row: dict | None = None) -> str:
        spec = self.args.get("group_from", "image")
        if spec == "image":
            return relpath
        if spec == "parent":
            return Path(relpath).parent.as_posix()
        if spec.startswith("col:"):
            return str((row or {})[spec[4:]])
        if spec.startswith("re:"):
            m = re.search(spec[3:], relpath)
            if not m:
                raise AdapterError(f"group regex {spec[3:]!r} did not match {relpath!r}")
            return m.groupdict().get("g") or m.group(0)
        raise AdapterError(f"unknown group_from {spec!r}")

    def assign(self, group: str) -> str:
        """Holdout by group hash, keyed by the shared download group so that every label space / part of one
        dataset holds out the SAME patients/cases (an image never trains under one label and validates under another)."""
        frac = float(self.args.get("holdout_frac", DEFAULT_HOLDOUT_FRAC))
        key = (self.entry.get("source") or {}).get("download_group") or self.entry["id"]
        h = int(hashlib.sha1(f"{key}::{group}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return "holdout" if h < frac else "train"

    # ---- labels ------------------------------------------------------------------------------------
    def map_value(self, raw: str) -> str | None:
        """Raw table/folder/category value -> native label string. A null mapping drops the value."""
        m = self.args.get("label_values")
        if not m:
            return str(raw).strip()
        m = {str(k): v for k, v in m.items()}
        key = str(raw).strip()
        return m[key] if key in m else key

    def mask_value_map(self) -> dict[int, str]:
        """Pixel value -> native label, from `mask_values` (grayscale) or `mask_colors` ("r,g,b" keys)."""
        if self.args.get("mask_colors"):
            return {parse_color(k): v for k, v in self.args["mask_colors"].items() if v is not None}
        return {int(k): v for k, v in (self.args.get("mask_values") or {}).items() if v is not None}

    def glob(self, pattern: str) -> list[Path]:
        return sorted(self.raw.glob(pattern))

    def record(self, image: Path, relpath: str, official_split: str, row: dict | None = None, **fields) -> dict:
        g = fields.pop("group_override", None) or self.group(relpath, row)    # custom adapters may set the group
        rec = {"dataset_id": self.entry["id"], "image": str(image), "relpath": relpath,
               "official_split": official_split, "group": g, "split": self.assign(g),
               "labels": [], "boxes": [], "box_labels": [], "mask": None, "mask_values": None, "mask_labels": [],
               "segments": None, "count": None, "size": None}
        rec.update(fields)
        return rec


AdapterFn = Callable[[Context], Iterator[dict]]
_REGISTRY: dict[str, AdapterFn] = {}


def register(name: str):
    def deco(fn: AdapterFn) -> AdapterFn:
        _REGISTRY[name] = fn
        return fn
    return deco


def get_adapter(name: str, args: dict, entry: dict | None = None) -> AdapterFn:
    import data_engine.adapters.generic  # noqa: F401  (registers the generic adapters)
    if name == "custom":
        group = (entry or {}).get("source", {}).get("download_group") or (entry or {}).get("id", "")
        mod = importlib.import_module(args.get("module") or f"data_engine.adapters.custom.{group}")
        return mod.iter_records
    if name not in _REGISTRY:
        raise AdapterError(f"unknown adapter {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def check_record(rec: dict, natives: set[str]) -> list[str]:
    errs = []
    for key in ("labels", "box_labels", "mask_labels"):
        for lab in rec.get(key) or []:
            if lab not in natives:
                errs.append(f"unknown_label:{lab}")
    if len(rec.get("boxes") or []) != len(rec.get("box_labels") or []):
        errs.append("boxes_labels_mismatch")
    size = rec.get("size")
    for b in rec.get("boxes") or []:
        x, y, w, h = b
        if w < 1 or h < 1:
            errs.append("degenerate_box")
        if size and (x < -0.5 or y < -0.5 or x + w > size[0] + 0.5 or y + h > size[1] + 0.5):
            errs.append("box_outside_image")
    if rec["official_split"] == "test":
        errs.append("test_split")
    if not (rec.get("labels") or rec.get("boxes") or rec.get("mask_labels")):
        errs.append("no_annotation")
    return errs


def compact_root() -> Path:
    return Path(os.environ.get("MMBU_COMPACT_ROOT", "/home/prachh/work/mmbu/compact"))


def compact_config_hash(entry: dict) -> str:
    """Everything in the registry entry that changes which records the adapter yields."""
    payload = {"version": COMPACT_VERSION, "adapter": entry.get("adapter"), "adapter_args": entry.get("adapter_args"),
               "natives": sorted(lab["native"] for lab in entry["labels"]),
               "split_use": (entry.get("split") or {}).get("use"),
               "download_group": (entry.get("source") or {}).get("download_group"),
               "holdout_default": DEFAULT_HOLDOUT_FRAC}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def compact_code_hash(entry: dict) -> str:
    """Adapter code the records depend on: this module and the mask helpers, the generic adapters when a generic
    adapter is used, and each custom module plus the data_engine.adapters modules it imports (recursively). A fix in
    one adapter therefore does not invalidate the caches of datasets that never run it."""
    here = Path(__file__).resolve().parent
    files = {here / "core.py", here / "masks.py"}
    args = entry.get("adapter_args") or {}
    parts = args.get("parts") or []
    names = {args.get("adapter", entry.get("adapter"))} | {pa["adapter"] for pa in parts if pa.get("adapter")}
    if names - {"custom"}:
        files.add(here / "generic.py")
    if "custom" in names:
        group = (entry.get("source") or {}).get("download_group") or entry.get("id", "")
        stack = [args.get("module") or f"data_engine.adapters.custom.{group}"] + \
                [pa["module"] for pa in parts if pa.get("module")]
        seen = set()
        while stack:
            mod = stack.pop()
            if mod in seen:
                continue
            seen.add(mod)
            f = here.parent.parent / (mod.replace(".", "/") + ".py")
            files.add(f)
            if f.exists():
                stack += [d for d in re.findall(r"^\s*(?:from|import)\s+(data_engine\.adapters\.[\w.]+)", f.read_text(), re.M)
                          if d not in ("data_engine.adapters.core", "data_engine.adapters.masks")]
    h = hashlib.sha1()
    for f in sorted(files):
        h.update(f.name.encode())
        h.update(f.read_bytes() if f.exists() else b"missing")
    return h.hexdigest()


def raw_fingerprint(raw: Path) -> list[int]:
    """[files, bytes] of the downloaded content (adapter outputs in _derived/, partial files and logs excluded)."""
    n = size = 0
    for dirpath, dirnames, filenames in os.walk(raw):
        if Path(dirpath) == raw and "_derived" in dirnames:
            dirnames.remove("_derived")
        for name in filenames:
            if name == "download_log.jsonl" or name.endswith(".part"):
                continue
            try:
                size += os.stat(os.path.join(dirpath, name)).st_size
                n += 1
            except FileNotFoundError:
                continue
    return [n, size]


def raw_available(raw: Path) -> bool:
    return raw.is_dir() and not (raw / RAW_RELEASED).exists() and \
        any(p.name != "download_log.jsonl" for p in raw.iterdir())


def _iter_compact(entry: dict, cache: Path, manifest: dict, stats: Counter) -> Iterator[dict]:
    natives = {lab["native"] for lab in entry["labels"]}
    stats.update({k: v for k, v in (manifest.get("adapter_stats") or {}).items()
                  if k != "records" and not k.startswith("split:")})
    stats["compact_cache"] += 1
    with open(cache / "records.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            rec["image"] = str(cache / rec["image"])
            if rec.get("mask"):
                rec["mask"] = str(cache / rec["mask"])
            errs = check_record(rec, natives)
            if errs:
                stats["invalid_records"] += 1
                stats.update(sorted(set(errs)))
                continue
            stats["records"] += 1
            stats[f"split:{rec['split']}"] += 1
            yield rec


def iter_dataset(entry: dict, raw_dir, work_dir=None, stats: Counter | None = None, source: str = "auto") -> Iterator[dict]:
    """Yield validated canonical records for one registry entry. `stats` collects skip/error counts.
    source: "auto" (valid compact cache, else the adapter on raw files), "raw" (always the adapter) or "compact"."""
    stats = stats if stats is not None else Counter()
    raw = Path(raw_dir)
    if source != "raw":
        cache = compact_root() / entry["id"]
        mf = cache / "manifest.json"
        manifest = json.loads(mf.read_text()) if mf.exists() else None
        if manifest and manifest.get("config_hash") == compact_config_hash(entry):
            code_ok = manifest.get("code_hash") == compact_code_hash(entry)
            have_raw = raw_available(raw)
            raw_ok = not have_raw or manifest.get("raw_fingerprint") == raw_fingerprint(raw)
            if (code_ok and raw_ok) or source == "compact" or not have_raw:
                if not code_ok:
                    stats["compact_cache_code_changed"] += 1
                yield from _iter_compact(entry, cache, manifest, stats)
                return
            stats["compact_cache_code_changed_used_raw" if not code_ok else "compact_cache_raw_changed_used_raw"] += 1
        elif source == "compact":
            raise AdapterError(f"{entry['id']}: no compact cache matching the current adapter config in {cache}")
        elif manifest:
            stats["compact_cache_stale"] += 1
    work = Path(work_dir) if work_dir else raw.parent / f"{raw.name}__work"
    base = dict(entry.get("adapter_args") or {})
    parts = base.pop("parts", None) or [{}]
    natives = {lab["native"] for lab in entry["labels"]}
    for part in parts:
        args = {**base, **part}
        ctx = Context(entry, raw, work, args, stats)
        fn = get_adapter(args.get("adapter", entry["adapter"]), args, entry)
        for rec in fn(ctx):
            errs = check_record(rec, natives)
            if errs:
                stats["invalid_records"] += 1
                stats.update(sorted(set(errs)))
                continue
            stats["records"] += 1
            stats[f"split:{rec['split']}"] += 1
            yield rec
