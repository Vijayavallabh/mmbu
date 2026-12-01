"""Human Protein Atlas subcellular adapter (registry entry hpa_public_subcellular, download_group hpa_public; HPA 26.0,
CC BY 4.0, tier A, ledger approval 2026-11-26 by user ruling 6d).

Tables (downloaded 2026-11-26 by data_engine.download from the registry's v26.proteinatlas.org refs; the zips matched
the declared bytes and were extracted into <raw>/ and deleted):
  subcell_image_umap_features.tsv   81,139 image rows, 1,034 columns: 'file_prefix', 'cell line', 'antibody', 'genes',
      'locations', five UMAP columns and 1,024 'image feature' columns (model output: only the first five columns of a
      line are ever split off, so the feature columns are never parsed or used).
  subcellular_location.tsv          13,658 genes: 'Gene' (Ensembl id), 'Gene name', 'Reliability', 'Main location',
      'Additional location', 'Extracellular location', 'Enhanced', 'Supported', 'Approved', 'Uncertain', ...
  subcellular_locations.tsv         the 49-location vocabulary ('Subcellular location', 'GO term'); not read here.
Table quirks (measured 2026-11-26): the cell-line column is 'cell line' (the data page calls it 'tissue'); 'genes'
holds gene SYMBOLS, mapped to the Ensembl id through the gene table's 'Gene name' (six symbols occur twice there:
HERC3, MATR3, NPIPA9, PINX1, POLR2J3, PRODH; their rows are skipped); lists are comma-separated in the image table and
semicolon-separated in the gene table; 'file_prefix' reads 'https:/images/<antibody number>/<plate>_<well>_<field>'
(no host, one slash, no trailing '_'), the antibody number equals the digits of the antibody id (HPA030741 -> 30741,
CAB000011 -> 11) on every row, and 3,979 prefixes (1,328 in the three cell lines) carry an extra '_cr<hex>' suffix:
non-standard fields, skipped. 'Main location' + 'Additional location' equal the union of the four reliability columns
for every gene. Three single-location genes (HARS2, AZIN2, DGKQ) have 'Reliability' Approved while their only location
sits in the 'Supported' column; the column decides (registry selection.reliability), so AZIN2 and DGKQ are kept (8
fields; HARS2 has no field that passes the other rules).

Selection (select(); registry adapter_args.selection). A field (one image of one antibody in one cell line) is kept
when its cell line is listed, its prefix is a standard field, its antibody targets exactly one gene (in every row of
that antibody), the gene symbol maps to exactly one Ensembl id, the row's 'locations' names exactly one location, the
gene's four reliability columns together list only that same location, and that location is in one of the listed
reliability columns (Enhanced, Supported). Locations with fewer than min_genes_per_class genes among the kept fields
are then dropped, and a kept location outside the registry natives is skipped (both counted). The same function
builds the image fetch list (data_engine/fetch_lists/hpa_public_images.py), so the adapter needs no file the list did
not fetch. adapter_args.expected_selection pins the measured counts: any difference raises (a changed table or rule).

Records: one per selected field, decided from the tables alone (no official split: every field is official 'train';
split and group are known before any image is opened). Group = the Ensembl gene id, so every antibody, cell line and
field of a gene falls on one side of core's group-hash holdout (antibodies are single-gene, so no antibody spans train
and holdout). Image: <raw>/images/<prefix>_green.jpg (target protein) and <prefix>_blue.jpg (DAPI), fetched by the
fetch list, composed to RGB (red 0, green = protein, blue = nucleus; native 8-bit intensities, no windowing, as on the
HPA site), longest side downscaled to MAX_SIDE (LANCZOS) and written once to <raw>/_derived/<RENDER_VERSION>/
<prefix>.jpg (JPEG q95 4:4:4; compact then stores those bytes unchanged). The red (microtubules) and yellow (ER)
reference channels are never requested or rendered (registry adapter_args.render). A field whose channel file is
missing or unreadable is skipped and counted. Attribution (CC BY 4.0, HPA citation guidelines): every record keeps
image_url (protein channel), channel_urls, gene (Ensembl id), gene_name, gene_url, antibody, cell_line and hpa_version.

Composite dedup (registry notes 'Composite dedup plan'; data_engine/decontam/hpa_composite_dedup.py): HPA's own
red-green-blue display composites of the TRAINING fields were hashed and matched against every reference set, because
a benchmark copy of a field may be such a composite, which the standard dedup of our green + blue renders cannot link
to the field. When adapter_args.composite_dedup is set, its drop list is applied here, before any image is opened: a
gene with a hit loses every field (whole group, as build_shards.apply_exclusions drops groups) and a field whose
composite was missing or unreadable is dropped alone (Deduper's unreadable rule); both are counted. The drop list holds
training-side ids only and stays outside git (COMPOSITE_DEDUP_DIR; docs/compliance.md section 4: hits are logged only
as counts, so the registry pins only the file name and sha256, no count); every listed id must be a selected field or
gene on the train side of the holdout, and a missing or changed file stops the adapter (no record is yielded without
the dedup).

Pre-render with at most 4 processes (otherwise the first adapter run composes the fields one by one):
  uv run python -m data_engine.adapters.custom.hpa_public --render [--workers 4]
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError, Context
from data_engine.guard import assert_not_quarantined

RELEASE = "26.0"
IMAGE_HOST = "images.proteinatlas.org"
GENE_URL = "https://v26.proteinatlas.org/{gene}/subcellular"
CHANNELS = ("green", "blue")                 # target protein, DAPI nucleus; red / yellow are never requested
CHANNEL_INDEX = {"red": 0, "green": 1, "blue": 2}
DEFAULT_TABLES = {"images": "subcell_image_umap_features.tsv", "genes": "subcellular_location.tsv"}
IMAGE_COLUMNS = ("file_prefix", "cell line", "antibody", "genes", "locations")
GENE_COLUMNS = ("Gene", "Gene name", "Reliability", "Enhanced", "Supported", "Approved", "Uncertain")
RELIABILITY_COLUMNS = ("Enhanced", "Supported", "Approved", "Uncertain")
STANDARD_PREFIX = re.compile(r"^https:/images/(?P<ab>\d+)/(?P<plate>\d+)_(?P<well>[A-Z])(?P<col>\d{1,2})_(?P<field>\d+)$")
IMAGES_DIR = "images"
RENDER_VERSION = "rgb_v1"
MAX_SIDE = 1280                              # = data_engine.compact.MAX_SIDE (harness_view native_max_side)
JPEG_QUALITY = 95
MAX_WORKERS = 4
# composite dedup state (signatures, drop list, counts, fetch log): outside git and outside the raw dir
COMPOSITE_DEDUP_DIR = Path("/home/prachh/work/mmbu/dedup_only/hpa_public_subcellular")
COMPOSITE_DEDUP_KEYS = {"drop_list", "sha256"}         # the pin: no count (hit statistics stay in the log)
GENE_ID = re.compile(r"^ENSG\d{11}$")


@dataclass(frozen=True)
class Field:
    """One selected image: `prefix` is its server path without the channel suffix, '<antibody number>/<plate>_<well>_<field>'."""
    prefix: str
    cell_line: str
    antibody: str
    gene: str                                # Ensembl gene id (the group)
    gene_name: str
    location: str                            # registry native

    def url(self, channel: str) -> str:
        return f"https://{IMAGE_HOST}/{self.prefix}_{channel}.jpg"

    def channel_relpath(self, channel: str) -> str:
        return f"{IMAGES_DIR}/{self.prefix}_{channel}.jpg"

    @property
    def relpath(self) -> str:
        return f"{IMAGES_DIR}/{self.prefix}"


def split_list(cell: str | None) -> list[str]:
    """Values of a list cell ('a,b' in the image table, 'a;b' in the gene table)."""
    return [v.strip() for v in re.split(r"[,;]", cell or "") if v.strip()]


def field_key(prefix: str) -> tuple:
    """Natural sort key of '<antibody number>/<plate>_<well>_<field>'."""
    m = STANDARD_PREFIX.match(f"https:/images/{prefix}")
    if not m:
        raise AdapterError(f"not a standard field prefix: {prefix!r}")
    return int(m["ab"]), int(m["plate"]), m["well"], int(m["col"]), int(m["field"])


def read_image_rows(path: Path) -> Iterator[dict]:
    """The first five columns of each image row; the UMAP and image-feature columns are never split."""
    with open(path, encoding="utf-8", newline="") as f:
        header = f.readline().rstrip("\r\n").split("\t", len(IMAGE_COLUMNS))[:len(IMAGE_COLUMNS)]
        if tuple(header) != IMAGE_COLUMNS:
            raise AdapterError(f"{path.name}: first columns {header}, expected {list(IMAGE_COLUMNS)}")
        for n, line in enumerate(f, start=2):
            parts = line.rstrip("\r\n").split("\t", len(IMAGE_COLUMNS))
            if len(parts) < len(IMAGE_COLUMNS):
                raise AdapterError(f"{path.name}: line {n} has {len(parts)} columns")
            yield dict(zip(IMAGE_COLUMNS, parts[:len(IMAGE_COLUMNS)]))


def read_genes(path: Path) -> tuple[dict[str, dict], set[str]]:
    """({gene symbol: gene row} for symbols that occur once, {symbols that occur more than once})."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    missing = sorted(set(GENE_COLUMNS) - set(rows[0] if rows else ()))
    if missing:
        raise AdapterError(f"{path.name}: missing columns {missing}")
    names = Counter(r["Gene name"].strip() for r in rows)
    return ({r["Gene name"].strip(): r for r in rows if names[r["Gene name"].strip()] == 1},
            {n for n, c in names.items() if c > 1})


def select(rows: Iterable[dict], genes: dict[str, dict], ambiguous: set[str], sel: dict, natives: set[str],
           stats: Counter) -> list[Field]:
    """Selected fields in natural prefix order (module docstring); every skip is counted in `stats`."""
    if not sel.get("standard_fields_only", True) or not sel.get("one_gene_per_antibody", True) or \
            not sel.get("image_single_location", True) or not sel.get("gene_single_location", True):
        raise AdapterError("hpa_public: only the registered selection (standard fields, single-gene antibodies, "
                           "single-location images and genes) is implemented")
    lines = set(sel.get("cell_lines") or ())
    reliability = list(sel.get("reliability") or ("Enhanced", "Supported"))
    if not lines or not set(reliability) <= set(RELIABILITY_COLUMNS):
        raise AdapterError(f"hpa_public: selection needs cell_lines and reliability within {RELIABILITY_COLUMNS}")
    min_genes = int(sel.get("min_genes_per_class", 5))
    rows = list(rows)
    ab_genes: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        ab_genes[r["antibody"].strip()].add(r["genes"].strip())
    kept: list[Field] = []
    for r in rows:
        stats["table_rows"] += 1
        line, ab = r["cell line"].strip(), r["antibody"].strip()
        if line not in lines:
            stats["skip:cell_line"] += 1
            continue
        m = STANDARD_PREFIX.match(r["file_prefix"].strip())
        if not m:
            stats["skip:nonstandard_field"] += 1
            continue
        if re.sub(r"\D", "", ab).lstrip("0") != m["ab"]:
            stats["skip:antibody_number_mismatch"] += 1
            continue
        symbols = split_list(r["genes"])
        if len(symbols) != 1 or len(ab_genes[ab]) != 1:
            stats["skip:multi_gene_antibody"] += 1
            continue
        if symbols[0] in ambiguous:
            stats["skip:ambiguous_gene_symbol"] += 1
            continue
        gene = genes.get(symbols[0])
        if gene is None:
            stats["skip:gene_not_in_gene_table"] += 1
            continue
        locs = split_list(r["locations"])
        if len(locs) != 1:
            stats["skip:image_not_single_location"] += 1
            continue
        gene_locs = set().union(*(split_list(gene[c]) for c in RELIABILITY_COLUMNS))
        if len(gene_locs) != 1:
            stats["skip:gene_not_single_location"] += 1
            continue
        if gene_locs != {locs[0]}:
            stats["skip:image_location_differs_from_gene"] += 1
            continue
        if not any(locs[0] in split_list(gene[c]) for c in reliability):
            stats["skip:gene_reliability"] += 1
            continue
        kept.append(Field(m.group(0).removeprefix("https:/images/"), line, ab, gene["Gene"].strip(),
                          symbols[0], locs[0]))
    class_genes: dict[str, set[str]] = defaultdict(set)
    for f in kept:
        class_genes[f.location].add(f.gene)
    out = []
    for f in kept:
        if len(class_genes[f.location]) < min_genes:
            stats[f"skip:class_below_{min_genes}_genes:{f.location}"] += 1
        elif f.location not in natives:
            stats[f"skip:location_not_in_registry:{f.location}"] += 1
        else:
            out.append(f)
    return sorted(out, key=lambda f: field_key(f.prefix))


def load_selection(raw: Path, args: dict, natives: set[str], stats: Counter) -> list[Field]:
    tables = {**DEFAULT_TABLES, **(args.get("tables") or {})}
    genes, ambiguous = read_genes(raw / tables["genes"])
    return select(read_image_rows(raw / tables["images"]), genes, ambiguous, args.get("selection") or {}, natives, stats)


def summarize(fields: list[Field]) -> dict:
    """The counts adapter_args.expected_selection pins."""
    per = defaultdict(lambda: {"genes": set(), "fields": 0})
    for f in fields:
        per[f.location]["genes"].add(f.gene)
        per[f.location]["fields"] += 1
    return {"fields": len(fields), "genes": len({f.gene for f in fields}),
            "antibodies": len({f.antibody for f in fields}),
            "cell_line_fields": dict(sorted(Counter(f.cell_line for f in fields).items())),
            "per_class": {c: {"genes": len(v["genes"]), "fields": v["fields"]} for c, v in sorted(per.items())}}


def check_expected(fields: list[Field], expected: dict | None) -> None:
    if not expected:
        return
    got = summarize(fields)
    diff = {k: (got[k], v) for k, v in expected.items() if got.get(k) != v}
    if diff:
        raise AdapterError(f"hpa_public: selection differs from adapter_args.expected_selection (got, expected): {diff}")


@dataclass(frozen=True)
class CompositeDrop:
    """The composite dedup's drop list (module docstring): whole training gene groups and single training fields."""
    genes: frozenset
    fields: frozenset


def composite_drop_path(spec: dict) -> Path:
    """The drop list named by adapter_args.composite_dedup (COMPOSITE_DEDUP_DIR, or the spec's 'dir' in tests)."""
    name = str(spec["drop_list"])
    if not name or Path(name).name != name or name.startswith("."):
        raise AdapterError(f"hpa_public: composite_dedup.drop_list must be a plain file name, got {name!r}")
    return Path(spec.get("dir") or COMPOSITE_DEDUP_DIR) / name


def load_composite_drop(args: dict) -> CompositeDrop | None:
    """adapter_args.composite_dedup {drop_list, sha256} -> the pinned drop list, or None when the entry has none. Raises
    when the file is missing, its sha256 differs from the pin, its id lists are not sorted and unique, or an id is
    malformed."""
    spec = args.get("composite_dedup")
    if spec is None:
        return None
    if not isinstance(spec, dict) or not COMPOSITE_DEDUP_KEYS <= set(spec) <= COMPOSITE_DEDUP_KEYS | {"dir"}:
        raise AdapterError(f"hpa_public: composite_dedup needs exactly the keys {sorted(COMPOSITE_DEDUP_KEYS)}")
    path = composite_drop_path(spec)
    assert_not_quarantined(path)
    if not path.is_file():
        raise AdapterError(f"hpa_public: composite dedup drop list {path} is missing: no record is yielded without "
                           "the composite dedup (registry adapter_args.composite_dedup)")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise AdapterError(f"hpa_public: {path.name} differs from the sha256 pinned in adapter_args.composite_dedup")
    d = json.loads(data)
    genes, fields = d.get("genes"), d.get("fields")
    if d.get("entry") != "hpa_public_subcellular" or not isinstance(genes, list) or not isinstance(fields, list):
        raise AdapterError(f"hpa_public: {path.name} is not an hpa_public_subcellular composite drop list")
    if genes != sorted(set(genes)) or fields != sorted(set(fields)):
        raise AdapterError(f"hpa_public: {path.name}: the gene and field lists must be sorted and unique")
    bad = [g for g in genes if not GENE_ID.match(str(g))]
    if bad:
        raise AdapterError(f"hpa_public: {path.name}: {len(bad)} gene id(s) are not Ensembl gene ids")
    for p in fields:
        field_key(p)                                           # raises for anything but a standard field prefix
    return CompositeDrop(frozenset(genes), frozenset(fields))


def check_composite_drop(drop: CompositeDrop, fields: list[Field], assign) -> None:
    """Every dropped id is a selected gene / field on the train side (assign: core's Context.assign); raises otherwise
    (a stale list, or a holdout id, which the composite dedup never covers)."""
    gene_of = {f.prefix: f.gene for f in fields}
    unknown = sorted(drop.genes - set(gene_of.values())) + sorted(drop.fields - set(gene_of))
    if unknown:
        raise AdapterError(f"hpa_public: {len(unknown)} composite-dedup id(s) are not in the selection, e.g. "
                           f"{unknown[:3]}: the drop list is stale")
    held = sorted(g for g in drop.genes if assign(g) != "train") + \
        sorted(p for p in drop.fields if assign(gene_of[p]) != "train")
    if held:
        raise AdapterError(f"hpa_public: {len(held)} composite-dedup id(s) are on the holdout side, e.g. {held[:3]}")


def read_channel(path: Path, channel: str) -> np.ndarray:
    """The 8-bit plane of one channel JPEG: grey files as they are, RGB files by the channel's own colour plane."""
    with Image.open(path) as im:
        im.load()
        if im.mode == "L":
            return np.asarray(im)
        if im.mode == "RGB":
            return np.ascontiguousarray(np.asarray(im)[..., CHANNEL_INDEX[channel]])
        raise AdapterError(f"{path.name}: mode {im.mode}, expected L or RGB")


def composite(green: Path, blue: Path, dst: Path, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """Write the RGB rendering (red 0, green = protein, blue = DAPI) once; return its size."""
    if dst.exists():
        with Image.open(dst) as im:
            return im.size
    g, b = read_channel(green, "green"), read_channel(blue, "blue")
    if g.shape != b.shape:
        raise AdapterError(f"{green.name}: channel sizes differ ({g.shape} vs {b.shape})")
    rgb = np.zeros(g.shape + (3,), dtype=np.uint8)
    rgb[..., 1], rgb[..., 2] = g, b
    img = Image.fromarray(rgb)
    w, h = img.size
    s = min(1.0, max_side / max(w, h))
    if s < 1.0:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.jpg")
    img.save(tmp, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    os.replace(tmp, dst)
    return img.size


def derived_path(raw: Path, f: Field) -> Path:
    return raw / "_derived" / RENDER_VERSION / f"{f.prefix}.jpg"


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    fields = load_selection(ctx.raw, a, natives, ctx.stats)
    check_expected(fields, a.get("expected_selection"))
    drop = load_composite_drop(a)
    if drop is not None:
        check_composite_drop(drop, fields, ctx.assign)
    for f in fields:
        split = ctx.official_split(f.relpath)              # no official split -> split_default 'train'
        if not ctx.usable(split):
            continue
        if drop is not None and f.gene in drop.genes:      # a reference hit on a composite of this gene
            ctx.stats["skip:composite_dedup_gene_group"] += 1
            continue
        if drop is not None and f.prefix in drop.fields:   # this field's composite was missing or unreadable
            ctx.stats["skip:composite_dedup_field"] += 1
            continue
        green, blue = (ctx.raw / f.channel_relpath(c) for c in CHANNELS)
        if not (green.is_file() and blue.is_file()):
            ctx.stats["skip:channel_file_missing"] += 1
            continue
        try:
            size = composite(green, blue, derived_path(ctx.raw, f))
        except (OSError, ValueError, AdapterError):          # a truncated or odd channel file is counted, not fatal
            ctx.stats["skip:channel_file_unreadable"] += 1
            continue
        ctx.stats[f"fields:{f.cell_line}"] += 1
        yield ctx.record(derived_path(ctx.raw, f), f.relpath, split, labels=[f.location], size=list(size),
                         group_override=f.gene, image_url=f.url("green"),
                         channel_urls={c: f.url(c) for c in CHANNELS}, gene=f.gene, gene_name=f.gene_name,
                         gene_url=GENE_URL.format(gene=f.gene), antibody=f.antibody, cell_line=f.cell_line,
                         hpa_version=RELEASE)


# ---- pre-render (optional; the adapter renders whatever is still missing) -------------------------------------------
def _render_one(job: tuple[str, str, str]) -> str | None:
    green, blue, dst = job
    try:
        composite(Path(green), Path(blue), Path(dst))
        return None
    except Exception as e:                                    # reported; the adapter counts it as unreadable later
        return f"{type(e).__name__}: {str(e)[:120]} [{dst}]"


def render_all(raw: Path, fields: list[Field], workers: int = MAX_WORKERS) -> dict:
    jobs = [(str(raw / f.channel_relpath("green")), str(raw / f.channel_relpath("blue")), str(derived_path(raw, f)))
            for f in fields]
    todo = [j for j in jobs if Path(j[0]).is_file() and Path(j[1]).is_file() and not Path(j[2]).exists()]
    with ProcessPoolExecutor(max(1, min(MAX_WORKERS, workers))) as ex:
        errors = [e for e in ex.map(_render_one, todo, chunksize=16) if e]
    return {"fields": len(fields), "rendered_now": len(todo) - len(errors), "errors": len(errors),
            "error_examples": errors[:5], "missing_channel_files": sum(not (Path(j[0]).is_file() and
                                                                         Path(j[1]).is_file()) for j in jobs)}


def main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m data_engine.adapters.custom.hpa_public")
    ap.add_argument("--render", action="store_true", help="pre-render the derived RGB images (the only action)")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    a = ap.parse_args(argv)
    if not a.render:
        ap.error("nothing to do: pass --render")
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()["hpa_public_subcellular"]
    raw = raw_dir(entry)
    assert_not_quarantined(raw)
    stats = Counter()
    fields = load_selection(raw, entry.get("adapter_args") or {}, {lab["native"] for lab in entry["labels"]}, stats)
    check_expected(fields, (entry.get("adapter_args") or {}).get("expected_selection"))
    print(json.dumps(render_all(raw, fields, a.workers)))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    raise SystemExit(main())
