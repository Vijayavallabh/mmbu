"""CAMELYON16 adapter (registry entry camelyon16_tumor, download_group camelyon16; CC0 1.0).

Layout (data_engine.download with fetch_config camelyon16.s3: glob refs, coarse pyramid levels only; nothing of a slide
is downloaded whole):
  /home/prachh/work/mmbu/raw/camelyon16/
    _fetch/s3/<slide>.levels.tif + .levels.json   pyramid levels of images/<slide>.tif downsampled >= 4x (fetchers.
                                                  tiff_levels_fetch: original JPEG tiles and tags; frame k = levels[k])
    _fetch/s3/tumor_NNN.xml                       ASAP XMLs of the 111 training tumour slides ('Tumor' / 'Exclusion')
    _fetch/s3/<slide>_mask.tif                    masks (2 = tumour from the polygons, 1 = automatically detected normal
                                                  tissue, not given on the 20 non-exhaustively annotated slides)
    _downloads/README.md, license.txt, checksums.md5
Slides: tumor_001-111 (111, all annotated) and the 50 selected normal slides (fetch_config camelyon16.s3.include). The
slide name decides the official split before any file is opened: 'normal_NNN' / 'tumor_NNN' are official TRAINING slides;
a 'test_NNN' file anywhere under the fetch folder raises (none is a ref). Roles from names alone: annotated = tumor_* (an
XML is required), negative pool = normal_* (a mask is required, an XML is an error); adapter_args.expected_slides is
checked before any image is read, so a partial raw copy raises.

Records: camelyon17's reader and samplers (Pyramid, lesion_polygons, mask_agreement, _annotated, _negative; see that
module's docstring for the geometry, the mask cross-check and the four record kinds). CAMELYON16 has no stage table:
detection patches are drawn only on exhaustively annotated tumour slides (the README lists the other 20 slides,
adapter_args.non_exhaustive), and camelyon17's ITC-size rule (min_component_diameter_mm) still makes a patch with an
isolated small component ineligible. camelyon17._annotated reads that permission from its slide dict's 'stage' (detection
only for 'micro' / 'macro'), so it is handed 'macro' for exhaustive slides and 'itc' for the others; the records carry
annotation = exhaustive | non_exhaustive instead of a stage, never a stage value. Negative patches come from normal_*
slides only.

Groups and holdout: group = adapter_args.group_prefix + the slide's PCam name (adapter_args.group_aliases maps tumor_111 to
normal_086: README 'normal_86: Originally misclassified, renamed to tumor_111', and pcam keeps the old name), so a slide has
the group string of the pcam meta 'wsi' column; the train/holdout side is core's group hash under holdout_namespace (pcam),
so every slide falls on the same side in both entries. Extra record fields as camelyon17 (kind, slide, mpp, level_mpp,
patch_box_level0, tumor_fraction / tissue_fraction) plus annotation, centre (RUMC / UMCU from the CAMELYON16 numbering:
normal_001-100, tumor_001-070 and tumor_111 = RUMC; checked against the scanner, 3D Histech = RUMC, Hamamatsu = UMCU,
mismatches counted), scanner and level0_mpp. The converted TIFFs carry no resolution tags: the level-0 pixel size and the
scanner come from level 0's ImageDescription XML (scanner_and_mpp).
"""
from __future__ import annotations

import re
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.camelyon17 import Pyramid, _annotated, _negative, _params, mpp_from_meta
from data_engine.guard import assert_not_quarantined

SLIDE = re.compile(r"^(?P<kind>normal|tumor|test)_(?P<n>\d{3})$")
TEST = re.compile(r"(?:^|/)test_\d{3}")
ATTR = re.compile(r'Name="(DICOM_PIXEL_SPACING|PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS|DICOM_MANUFACTURER)"[^>]*>\s*'
                  r'(?:"|&quot;)?([^<"&]*)')
SCANNERS = {"3D Histech": "RUMC", "Hamamatsu": "UMCU"}


def scanner_and_mpp(meta: dict) -> tuple[str | None, float | None]:
    """(DICOM_MANUFACTURER, level-0 um/px) of a converted CAMELYON16 TIFF. The files carry no resolution tags; level 0's
    ImageDescription (kept by tiff_levels keep_description) is the converter's XML with HTML-escaped quotes, in which every
    pixel-data representation lists its DICOM_PIXEL_SPACING (mm) before its PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS: the
    spacing of the representation as wide as level 0 is used (else the first spacing; resolution tags first if present)."""
    desc = meta.get("level0_description") or ""
    scanner, spacing, first, level0 = None, None, None, None
    for name, value in ATTR.findall(desc):
        value = value.strip()
        if name == "DICOM_MANUFACTURER" and scanner is None:
            scanner = value
        elif name == "DICOM_PIXEL_SPACING":
            spacing = float(value)
            first = spacing if first is None else first
        elif name == "PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS" and spacing is not None and int(value) == int(meta["level0"][0]):
            level0 = level0 or spacing
    mpp = mpp_from_meta(meta)
    if mpp is None and (level0 or first):
        mpp = (level0 or first) * 1000.0
    return scanner, mpp


def centre(stem: str) -> str:
    """RUMC or UMCU from the CAMELYON16 file numbering (checked against the level-0 pixel size in the stats)."""
    kind, n = stem.split("_")
    n = int(n)
    return "RUMC" if (kind == "normal" and n <= 100) or (kind == "tumor" and (n <= 70 or n == 111)) else "UMCU"


def slide_table(ctx: Context) -> list[dict]:
    """The training slides with their role, decided from file names before any image is read."""
    a = ctx.args
    raw = ctx.raw
    for d in {a["slides_root"], a["xml_root"], a["masks_root"]}:
        bad = [p.name for p in (raw / d).iterdir() if TEST.search(p.name)]
        if bad:
            raise AdapterError(f"official test material on disk in {d}: {bad[:3]}")
    non_ex = set(a.get("non_exhaustive") or [])
    xml_dir, mask_dir = raw / a["xml_root"], raw / a["masks_root"]
    slides = []
    for lpath in sorted((raw / a["slides_root"]).glob("*.levels.tif")):
        stem = lpath.name.removesuffix(".levels.tif")
        m = SLIDE.match(stem)
        if not m:
            raise AdapterError(f"not a CAMELYON16 slide name: {lpath.name}")
        rel = lpath.relative_to(raw).as_posix()
        split = "train"                                      # normal_* / tumor_* = official training slides
        if not ctx.usable(split):
            continue
        xml, mask = xml_dir / f"{stem}.xml", mask_dir / f"{stem}_mask.tif"
        if m["kind"] == "tumor":
            if not xml.exists():
                raise AdapterError(f"{stem}: tumour slide without its annotation XML")
            role = "annotated"
        else:
            if xml.exists():
                raise AdapterError(f"{stem}: normal slide with an annotation XML")
            if not mask.exists():
                raise AdapterError(f"{stem}: normal slide without its mask")
            role = "negative"
        slides.append({"stem": stem, "path": lpath, "rel": rel, "split": split, "role": role, "xml": xml, "mask": mask,
                       "exhaustive": stem not in non_ex})
    unknown = non_ex - {s["stem"] for s in slides if s["role"] == "annotated"}
    if unknown:
        raise AdapterError(f"adapter_args.non_exhaustive names slides that are not annotated slides on disk: {sorted(unknown)}")
    want = a.get("expected_slides") or {}
    for role in ("annotated", "negative"):
        got = sum(s["role"] == role for s in slides)
        if role in want and got != int(want[role]):
            raise AdapterError(f"{got} {role} slides on disk, adapter_args.expected_slides.{role} is {want[role]}: "
                               "partial or changed raw copy")
    return slides


def iter_records(ctx: Context) -> Iterator[dict]:
    assert_not_quarantined(ctx.raw)
    a = ctx.args
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    lv = {str(k): v for k, v in (a.get("label_values") or {}).items()}
    if set(lv.values()) != natives or set(lv) != {"Tumor", "normal"}:
        raise AdapterError("label_values must map 'Tumor' and 'normal' to exactly the registry natives")
    p = _params(a)
    key = (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]
    ns = a.get("holdout_namespace")
    side_ctx = Context({"id": ns}, ctx.raw, ctx.work, a) if ns else ctx
    aliases = {str(k): str(v) for k, v in (a.get("group_aliases") or {}).items()}
    prefix = str(a.get("group_prefix", ""))
    out_root = ctx.raw / "_derived" / "patches"
    for s in slide_table(ctx):
        g0 = ctx.group(s["rel"])
        if g0 != s["stem"]:
            raise AdapterError(f"group_from gave {g0!r} for {s['rel']}, expected {s['stem']!r}")
        g = prefix + aliases.get(s["stem"], s["stem"])
        side = side_ctx.assign(g)
        pyr = Pyramid(s["path"])
        scanner, pyr.mpp0 = scanner_and_mpp(pyr.meta)
        if pyr.mpp0 is None or not 0.2 <= pyr.mpp0 <= 0.3:
            raise AdapterError(f"{s['stem']}: level-0 pixel size {pyr.mpp0} um outside 0.2-0.3")
        c = centre(s["stem"])
        ctx.stats[f"centre_scanner:{c}:{scanner}:{pyr.mpp0:.4f}"] += 1
        if SCANNERS.get(scanner) != c:
            ctx.stats["centre_scanner_mismatch"] += 1
        ctx.stats["frame_non_nominal_downsample"] += pyr.non_nominal
        ctx.stats[f"slides:{s['role']}"] += 1
        base = {"slide": s["stem"], "centre": c, "scanner": scanner, "level0_mpp": round(pyr.mpp0, 4),
                "annotation": ("exhaustive" if s["exhaustive"] else "non_exhaustive") if s["role"] == "annotated" else None}
        if s["role"] == "annotated":
            # camelyon17._annotated allows detection for stage micro / macro only (see the module docstring)
            sd = {**s, "stage": "macro" if s["exhaustive"] else "itc"}
            recs = _annotated(ctx, sd, pyr, p, key, out_root, g, base, lv["Tumor"])
        else:
            recs = _negative(ctx, s, pyr, p, key, out_root, g, base, lv["normal"])
        for rec in recs:
            rec["split"] = side                              # the pcam-namespace side of this slide
            yield rec
