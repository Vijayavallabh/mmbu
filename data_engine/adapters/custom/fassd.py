"""FASSD adapter (registry entry fassd_fetal_abdomen; download_group fassd).

Layout (verified 2026-11-27 on the Mendeley zip, bytes and sha256 as registered; member list reviewed before extraction,
fetch_config fassd.extract), below <raw>/:
  IMAGES/P<s>_IMG<k>.png        1,588 ultrasound images, 1024 x 768: 1,507 RGB (grey scan with coloured scanner text)
                                and 81 L; s = '0' + subject number (P01-P0169: 169 subjects, 3-17 images each)
  ARRAY_FORMAT/P<s>_IMG<k>.npy  one per image: a 0-d object array holding {'image': the PNG's pixels (RGB in reversed
                                channel order, or grey), 'structures': {'artery', 'liver', 'stomach', 'vein': HxW uint8
                                0/1 masks}}
  _downloads/                   the kept archive and its member list (manual-group rule)
No other entry may be on disk; a name outside the patterns or an image without its .npy (or the reverse) raises. The
record defines no split: every image is official 'train', decided before any file is opened.

Annotations are never unpickled in this process: data_engine/adapters/custom/fassd_npy.py runs as a separate python -I
process (restricted unpickler, numpy array globals only), checks every dictionary (keys, dtypes, 0/1 masks of the image's
size, embedded image equal to the PNG) and writes plain masks to <raw>/_derived/npz_v<CONVERTER_VERSION>/<stem>.npz;
this adapter reads only those, with numpy.load(allow_pickle=False). Files already converted from an unchanged .npy (size,
mtime) are reused.

Masks (measured on all 1,588): the structure keys are exactly artery, liver, stomach and vein in every file; empty masks:
stomach 70, artery 16, vein 6, liver 1. 8-connected components under min_area (16) px are erased (one 1-px vein speck);
the vein has a second real part in 121 of the 1,588 files (72-3,237 px; a third in one) and the stomach in one, kept.
Structures overlap at their borders (liver & vein in 568 images, a median 2.2% of the vein; stomach & vein 3, artery &
stomach 2, liver & stomach 1, artery & liver 1): the label map (uint8, value = 1 + position in label_values) gives a pixel
the first structure of mask_priority (artery, vein, stomach, liver), so a vessel on the liver border stays a vessel; it is
written once to <raw>/_derived/labelmaps_<tag>/<stem>.png. Boxes are the components of each structure's own mask (not the
priority-cut map) with at least min_area px, largest first.

Duplicates (md5 of the PNGs): 25 byte-identical pairs, 13 across subjects (P019 = P0119: 4 images, P058 = P0128: 5,
P031 = P033: 4) and 12 within a subject. A pair yields one record, the first in (subject number, image number) order,
when every structure's masks agree (IoU >= dup_min_iou, 0.5, or both empty; measured 0.56-1.0); P058_IMG5 / P0128_IMG5
disagree (artery and stomach IoU 0), so neither yields a record (skip:duplicate_conflict).

Near copies (adapter_args.near_copy; audit 2026-11-28): subjects P03 and P04 share three frames that were re-exported,
so their bytes differ: P03_IMG7 = P04_IMG7, P03_IMG8 = P04_IMG8 and P03_IMG1 (= P03_IMG9) = P04_IMG9, P03's copies grey,
without P04's top 60 px (the line 'GA 40w6d', '3TRI-KA', 'TIB', 'MI') and stretched back to 768 rows. near_copies()
compares every image with every image of another group (groups after the byte-identical merge) on the sector box (x
0.2-0.8, y 0.12-0.88 of the frame: the scan without the side text and the top line), as grey frames at 1 / reduce (4)
size, tolerating a crop and resize of each axis by a scale in scale_range (0.8-1.25, a crop of up to 20% of an axis) and
a shift of up to MAX_SHIFT (a quarter of the box). Three stages: (1) every pair: the highest Pearson correlation of
blurred THUMB (32) x 32 samples of the box over a 5 x 5 grid of per-axis scales and a 3 x 3 grid of shifts (+-4% of the
frame); each image keeps its TOP_K (5) best partners of other groups; (2) those pairs: the phase-only correlation (POC)
peak of COARSE (64) x 64 samples over the per-axis scale grid in SCALE_STEP (0.05) steps, and pairs at REFINE_MIN (0.3)
or more go on; (3) the POC peak of FINE (128) x 128 samples on a local grid of +-0.03 around the stage-2 scales, both
directions; a pair links at min_peak (0.3) or more. The box must span FINE px per axis at the reduced size (an upsampled
box matches noise), else the adapter raises. Linked subjects merge as byte-identical ones do; both copies keep their
records (separate renderings with separately drawn masks, in one group, so on one side of the split). Measured
2026-11-28 on all 1,588 images (about 40 s): stage 1 keeps 6,859 pairs and stage 2 passes 14; the three copy pairs (four
links with P03_IMG9) peak at 0.832-0.842, the other P03 x P04 frame pairs (neighbouring frames of the same examination,
which share the group anyway) at 0.148-0.308 (P03_IMG7 ~ P04_IMG8 links at 0.308), any two other subjects at most 0.135.
Recall on 800 synthetic re-exports of random release images (each axis cropped by up to 9-10% per side, resized back,
grey, alternately JPEG q80 or blurred, each in a new group): every one links to its source's group (lowest peak 0.354),
none to another subject. An independent all-pairs POC scan of the audit found no other cross-subject pair either.

Groups: the subject token 'P<s>' of the file name, merged (union-find) over subjects sharing a byte-identical image or a
near copy and named by its tokens in subject-number order joined by '+': 'P019+P0119', 'P03+P04', 'P031+P033' and
'P058+P0128' (adapter_args.expected_merges: any other result raises), 165 groups. Core's holdout hash is keyed by the
download group 'fassd'.

Records: one per unique image with at least one structure (1,562): mask + mask_values (present structures) +
mask_labels; boxes + box_labels; labels = mask_labels; size [w, h]; count = number of boxes; subject and image number.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
import scipy.fft as sfft
from PIL import Image
from scipy import ndimage

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.fassd_npy import CONVERTER_VERSION
from data_engine.adapters.masks import EIGHT, components
from data_engine.guard import assert_not_quarantined

IMAGES, ARRAYS = "IMAGES", "ARRAY_FORMAT"
ALLOWED_TOP = {IMAGES, ARRAYS, "_downloads", "_derived", "download_log.jsonl"}
NAME = re.compile(r"^P(?P<s>0[1-9]\d*)_IMG(?P<k>[1-9]\d*)\.(?P<ext>png|npy)$")
CONVERTER = Path(__file__).with_name("fassd_npy.py")
# near_copies() stages (module docstring): thumbnail size, scales per axis and shifts (image fractions) of stage 1, the
# candidates kept per image; POC sizes, the stage-2 scale step and refine bar, the stage-3 local grid; the largest shift
# searched (fraction of the sample); FFT threads.
THUMB, THUMB_SCALES, THUMB_SHIFTS, TOP_K = 32, 5, (-0.04, 0.0, 0.04), 5
COARSE, SCALE_STEP, REFINE_MIN = 64, 0.05, 0.3
FINE, FINE_STEPS = 128, (-0.03, -0.015, 0.0, 0.015, 0.03)
MAX_SHIFT, FFT_WORKERS = 0.25, 8


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(dst: Path, write) -> None:
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp{dst.suffix}")
    write(tmp)
    tmp.replace(dst)


def list_pairs(raw: Path) -> list[tuple[str, str, int, int]]:
    """[(stem, subject token, subject number, image number)] in (subject, image) order. Layout drift raises."""
    extra = sorted(p.name for p in raw.iterdir() if p.name not in ALLOWED_TOP)
    if extra:
        raise AdapterError(f"fassd: unexpected entries in {raw}: {extra[:5]}")
    found = {}
    for sub, ext in ((IMAGES, "png"), (ARRAYS, "npy")):
        names = {}
        for p in (raw / sub).iterdir():
            m = NAME.match(p.name)
            if not m or m["ext"] != ext or not p.is_file():
                raise AdapterError(f"fassd: unexpected entry {p}")
            names[p.stem] = m
        found[sub] = names
    if set(found[IMAGES]) != set(found[ARRAYS]):
        raise AdapterError(f"fassd: images without annotations {sorted(set(found[IMAGES]) - set(found[ARRAYS]))[:5]}, "
                           f"annotations without images {sorted(set(found[ARRAYS]) - set(found[IMAGES]))[:5]}")
    tokens = defaultdict(set)
    for m in found[IMAGES].values():
        tokens[int(m["s"])].add(m["s"])
    clash = {k: sorted(v) for k, v in tokens.items() if len(v) > 1}
    if clash:
        raise AdapterError(f"fassd: one subject number under several tokens: {clash}")
    out = [(stem, f"P{m['s']}", int(m["s"]), int(m["k"])) for stem, m in found[IMAGES].items()]
    return sorted(out, key=lambda t: (t[2], t[3]))


def convert_annotations(raw: Path, stems: list[str], out: Path, run=subprocess.run) -> dict:
    """The converter manifest ({stem: {...}}) for `stems`, converting in a separate python -I process every stem whose
    .npz is missing or whose .npy changed (size, mtime) since its conversion."""
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else {}
    have = manifest.get("stems", {}) if manifest.get("converter_version") == CONVERTER_VERSION else {}
    todo = []
    for s in stems:
        st = (raw / ARRAYS / f"{s}.npy").stat()
        m = have.get(s)
        if not m or m.get("npy_bytes") != st.st_size or m.get("npy_mtime_ns") != st.st_mtime_ns or \
                not (out / f"{s}.npz").exists():
            todo.append(s)
    if todo:
        out.mkdir(parents=True, exist_ok=True)
        r = run([sys.executable, "-I", str(CONVERTER), str(raw / ARRAYS), str(raw / IMAGES), str(out), *todo],
                cwd=str(out), capture_output=True, text=True, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
        if r.returncode != 0:
            raise AdapterError(f"fassd: annotation converter failed ({r.returncode}): {(r.stderr or r.stdout)[-500:]}")
        manifest = json.loads(mf.read_text())
    missing = [s for s in stems if s not in manifest.get("stems", {})]
    if missing:
        raise AdapterError(f"fassd: the converter did not convert {missing[:5]}")
    return manifest["stems"]


def load_masks(path: Path, names: list[str], min_area: int) -> tuple[dict[str, np.ndarray], int]:
    """{structure: bool mask} from one converted .npz (plain arrays only), with 8-connected components under min_area
    erased, and the number erased. Keys other than `names` raise."""
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(names):
            raise AdapterError(f"fassd: {path.name} holds structures {sorted(z.files)}, expected {sorted(names)}")
        masks = {k: z[k].astype(bool) for k in names}
    erased = 0
    for k, m in masks.items():
        lab, n = ndimage.label(m, structure=EIGHT)
        if not n:
            continue
        areas = np.bincount(lab.ravel())
        small = np.nonzero(areas < min_area)[0]
        small = small[small > 0]
        if len(small):
            m[np.isin(lab, small)] = False
            erased += len(small)
    return masks, erased


def load_frames(paths: list[Path], reduce: int) -> np.ndarray:
    """(N, H / reduce, W / reduce) uint8 grey frames (PIL box reduction); images of different sizes raise."""
    frames = []
    for p in paths:
        with Image.open(p) as im:
            g = im.convert("L")
            frames.append(np.asarray(g.reduce(reduce) if reduce > 1 else g, np.uint8))
    shapes = sorted({f.shape for f in frames})
    if len(shapes) > 1:
        raise AdapterError(f"fassd: near-copy frames differ in size {shapes[:3]}")
    return np.stack(frames)


def _interp(n_out: int, lo: float, hi: float, scale: float, shift: float, n_src: int) -> np.ndarray:
    """(n_out, n_src) bilinear sampling matrix: sample k sits at the centre c of [lo, hi) plus scale x (centre of cell k
    - c) plus shift (pixel units; pixel i covers [i, i + 1); clamped at the image edge)."""
    c = (lo + hi) / 2
    t = lo + (np.arange(n_out) + 0.5) * (hi - lo) / n_out
    pos = np.clip(c + (t - c) * scale + shift - 0.5, 0, n_src - 1)
    k0 = np.floor(pos).astype(int)
    k1 = np.minimum(k0 + 1, n_src - 1)
    w = (pos - k0).astype(np.float32)
    m = np.zeros((n_out, n_src), np.float32)
    np.add.at(m, (np.arange(n_out), k0), 1 - w)
    np.add.at(m, (np.arange(n_out), k1), w)
    return m


def sample_box(imgs: np.ndarray, n: int, box, sxs=(1.0,), sys_=(1.0,), ex: float = 0.0, ey: float = 0.0) -> np.ndarray:
    """imgs (B, H, W) -> (B, len(sys_), len(sxs), n, n): an n x n grid over box (x0, x1, y0, y1 as image fractions),
    scaled about the box centre by each (sy, sx) and shifted by (ex, ey) image fractions."""
    h, w = imgs.shape[-2:]
    ry = np.concatenate([_interp(n, box[2] * h, box[3] * h, s, ey * h, h) for s in sys_])
    rx = np.concatenate([_interp(n, box[0] * w, box[1] * w, s, ex * w, w) for s in sxs])
    out = np.einsum("yh,bhw,xw->byx", ry, imgs, rx, optimize=True)
    return out.reshape(len(imgs), len(sys_), n, len(sxs), n).transpose(0, 1, 3, 2, 4)


def _blur(frames: np.ndarray, sigma: float) -> np.ndarray:
    return np.stack([ndimage.gaussian_filter(f.astype(np.float32), sigma) for f in frames])


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.reshape(len(v), -1)
    v = v - v.mean(1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


def _phase(blocks: np.ndarray, hann: np.ndarray) -> np.ndarray:
    """Unit-magnitude spectra of the mean-free, Hann-windowed blocks (phase-only correlation)."""
    f = sfft.rfft2((blocks - blocks.mean(axis=(-2, -1), keepdims=True)) * hann, workers=FFT_WORKERS)
    return f / np.maximum(np.abs(f), 1e-9)


def _peaks(fa: np.ndarray, fb: np.ndarray, size: int) -> np.ndarray:
    """Peak of the POC surface of query spectra fa against reference spectra fb (broadcast together) over shifts of up
    to MAX_SHIFT of the sample per axis; 1.0 for identical blocks."""
    lim = int(round(size * MAX_SHIFT))
    keep = np.r_[0:lim + 1, size - lim:size]
    r = sfft.irfft2(fb * np.conj(fa), s=(size, size), workers=FFT_WORKERS)[..., keep, :][..., keep]
    return r.reshape(r.shape[:-2] + (-1,)).max(-1)


def near_copies(frames: np.ndarray, groups: list[str], box, scale_range, min_peak: float,
                stats: Counter | None = None) -> list[tuple[int, int, float, float, float]]:
    """[(i, j, peak, sx, sy)] with i < j for the images of different groups that are copies of each other up to a crop
    and resize: copy i's box matches image j's box scaled by (sx, sy) at a stage-3 POC peak >= min_peak (module
    docstring). stats gets the candidate, refined and linked pair counts and the highest unlinked stage-3 peak (x 1000)."""
    stats = stats if stats is not None else Counter()
    n = len(frames)
    groups = np.asarray(groups)
    span, rows = (box[1] - box[0]) * frames.shape[-1], (box[3] - box[2]) * frames.shape[-2]
    if min(span, rows) < FINE:               # an upsampled box matches noise: refuse rather than link
        raise AdapterError(f"fassd: the near_copy box spans {span:.0f} x {rows:.0f} px at this reduce; it needs at least "
                           f"{FINE} per axis")
    if n < 2 or len(set(groups.tolist())) < 2:
        return []
    lo, hi = scale_range
    # stage 1: every pair; max over the (scale, shift) grid of the Pearson correlation of blurred thumbnails
    b = _blur(frames, span / THUMB * 0.6)
    q = _unit(sample_box(b, THUMB, box)[:, 0, 0])
    sim = np.full((n, n), -2.0, np.float32)
    scales = np.geomspace(lo, hi, THUMB_SCALES)
    for ey in THUMB_SHIFTS:
        for ex in THUMB_SHIFTS:
            refs = sample_box(b, THUMB, box, scales, scales, ex, ey)
            for a in range(len(scales)):
                for c in range(len(scales)):
                    np.maximum(sim, q @ _unit(refs[:, a, c]).T, out=sim)
    del b, refs
    sim = np.maximum(sim, sim.T)
    cand = set()
    for i in range(n):
        js = np.nonzero(groups != groups[i])[0]
        for j in js[np.argsort(-sim[i, js], kind="stable")[:TOP_K]]:
            cand.add((min(i, int(j)), max(i, int(j))))
    # stage 2: POC over the full scale grid; the reference's spectra are computed once for all its queries
    grid = np.round(np.arange(lo, hi + SCALE_STEP / 2, SCALE_STEP), 4)
    b = _blur(frames, span / COARSE * 0.5)
    hann = np.outer(np.hanning(COARSE), np.hanning(COARSE)).astype(np.float32)
    fq = _phase(sample_box(b, COARSE, box)[:, 0, 0], hann)
    by_ref: dict[int, list[int]] = defaultdict(list)
    for i, j in cand:
        by_ref[j].append(i)
    refine = []
    for j, qs in sorted(by_ref.items()):
        qs = sorted(qs)
        fr = _phase(sample_box(b[j:j + 1], COARSE, box, grid, grid)[0], hann)
        for i, p in zip(qs, _peaks(fq[qs][:, None, None], fr[None], COARSE)):
            a, c = np.unravel_index(int(p.argmax()), p.shape)
            if p[a, c] >= REFINE_MIN:
                refine.append((i, j, float(grid[c]), float(grid[a])))
    del b
    # stage 3: POC at FINE px on a local grid around the stage-2 scales, both directions
    links, best_unlinked = [], 0.0
    need = sorted({x for i, j, *_ in refine for x in (i, j)})
    fine = dict(zip(need, _blur(frames[need], span / FINE * 0.5))) if need else {}
    hann = np.outer(np.hanning(FINE), np.hanning(FINE)).astype(np.float32)
    steps = np.asarray(FINE_STEPS)
    for i, j, sx, sy in sorted(refine):
        best = (-1.0, sx, sy)
        for qi, ri, bx, by, inv in ((i, j, sx, sy, False), (j, i, 1 / sx, 1 / sy, True)):
            fa = _phase(sample_box(fine[qi][None], FINE, box)[0, 0, 0], hann)
            fb = _phase(sample_box(fine[ri][None], FINE, box, bx + steps, by + steps)[0], hann)
            p = _peaks(fa, fb, FINE)
            a, c = np.unravel_index(int(p.argmax()), p.shape)
            if p[a, c] > best[0]:
                fx, fy = bx + steps[c], by + steps[a]
                best = (float(p[a, c]), 1 / fx if inv else fx, 1 / fy if inv else fy)
        if best[0] >= min_peak:
            links.append((i, j, *best))
        else:
            best_unlinked = max(best_unlinked, best[0])
    stats["near_copy_candidates"] += len(cand)
    stats["near_copy_refined"] += len(refine)
    stats["near_copy_links"] += len(links)
    stats["near_copy_max_unlinked_peak_x1000"] = max(stats["near_copy_max_unlinked_peak_x1000"],
                                                     int(round(best_unlinked * 1000)))
    return links


def merge_subjects(copy_sets: list[list[tuple[int, str]]], subjects: dict[int, str]) -> dict[int, str]:
    """{subject number: group}: union-find over the subjects of each set of copies (byte-identical images, or a linked
    re-exported pair); a group is named by its tokens in number order joined by '+'."""
    parent = {s: s for s in subjects}

    def find(s: int) -> int:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for cs in copy_sets:
        for s, _ in cs[1:]:
            ra, rb = find(cs[0][0]), find(s)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    members: dict[int, list[int]] = defaultdict(list)
    for s in parent:
        members[find(s)].append(s)
    return {s: "+".join(subjects[x] for x in sorted(members[find(s)])) for s in parent}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else 1.0


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    if not ctx.usable("train"):              # no official split: every image is official train, decided before any read
        return
    names = list(a["label_values"])          # dictionary key -> native, in label-map value order
    natives = {str(k): v for k, v in a["label_values"].items()}
    priority = list(a["mask_priority"])
    if sorted(priority) != sorted(names):
        raise AdapterError("fassd: mask_priority must order exactly the label_values keys")
    min_area, dup_iou = int(a["min_area"]), float(a.get("dup_min_iou", 0.5))
    pairs = list_pairs(ctx.raw)
    subjects = {n: tok for _, tok, n, _ in pairs}
    found = {"images": len(pairs), "subjects": len(subjects)}
    for key, n in (a.get("expected_counts") or {}).items():
        if key not in found or found[key] != int(n):
            raise AdapterError(f"fassd: {found.get(key)} {key}, expected_counts says {n}")
    npz_dir = ctx.raw / "_derived" / f"npz_v{CONVERTER_VERSION}"
    manifest = convert_annotations(ctx.raw, [p[0] for p in pairs], npz_dir)
    for stem, *_ in pairs:
        m = manifest[stem]
        if sorted(m["structures"]) != sorted(names):
            raise AdapterError(f"fassd: {stem} annotates {m['structures']}, expected {sorted(names)}")
        ctx.stats[f"image_order:{m['image_order']}"] += 1

    copies: dict[str, list[int]] = defaultdict(list)
    for i, (stem, *_rest) in enumerate(pairs):
        copies[_md5(ctx.raw / IMAGES / f"{stem}.png")].append(i)
    sets = [idx for idx in copies.values() if len(idx) > 1]
    link_sets = [[(pairs[i][2], pairs[i][1]) for i in idx] for idx in sets]
    group_of = merge_subjects(link_sets, subjects)
    nc = a.get("near_copy")
    if nc:                                   # re-exported (cropped and resized) copies across groups merge them too
        frames = load_frames([ctx.raw / IMAGES / f"{p[0]}.png" for p in pairs], int(nc["reduce"]))
        links = near_copies(frames, [group_of[p[2]] for p in pairs], tuple(nc["box"]), tuple(nc["scale_range"]),
                            float(nc["min_peak"]), ctx.stats)
        del frames
        link_sets += [[(pairs[i][2], pairs[i][1]), (pairs[j][2], pairs[j][1])] for i, j, *_ in links]
        group_of = merge_subjects(link_sets, subjects)
        for i, j, *_ in links:
            ctx.stats[f"near_copy_pairs:{group_of[pairs[i][2]]}"] += 1
    merged = sorted({g for g in group_of.values() if "+" in g})
    if a.get("expected_merges") is not None and merged != sorted(a["expected_merges"]):
        raise AdapterError(f"fassd: merged groups {merged}, expected_merges says {sorted(a['expected_merges'])}")
    ctx.stats["groups"] += len(set(group_of.values()))
    ctx.stats["merged_groups"] += len(merged)

    def masks_of(i: int) -> tuple[dict[str, np.ndarray], int]:
        return load_masks(npz_dir / f"{pairs[i][0]}.npz", names, min_area)

    drop: set[int] = set()
    for idx in sets:
        ctx.stats["duplicate_sets"] += 1
        ms = [masks_of(i)[0] for i in idx]
        if all(_iou(ms[0][k], other[k]) >= dup_iou for other in ms[1:] for k in names):
            drop.update(idx[1:])
            ctx.stats["skip:duplicate_image"] += len(idx) - 1
        else:
            drop.update(idx)
            ctx.stats["skip:duplicate_conflict"] += len(idx)

    settings = {"names": names, "priority": priority, "min_area": min_area, "converter": CONVERTER_VERSION}
    tag = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    derived = ctx.raw / "_derived" / f"labelmaps_{tag}"
    derived.mkdir(parents=True, exist_ok=True)
    value = {k: i + 1 for i, k in enumerate(names)}
    for i, (stem, tok, subj, k) in enumerate(pairs):
        if i in drop:
            continue
        masks, erased = masks_of(i)
        ctx.stats["erased_components"] += erased
        present = [n for n in names if masks[n].any()]
        if not present:
            ctx.stats["skip:no_structure"] += 1
            continue
        img = ctx.raw / IMAGES / f"{stem}.png"
        with Image.open(img) as im:
            w, h = im.size
        if masks[names[0]].shape != (h, w):
            raise AdapterError(f"fassd: {stem} masks are {masks[names[0]].shape}, the image {w} x {h}")
        dst = derived / f"{stem}.png"
        if not dst.exists():
            lm = np.zeros((h, w), np.uint8)
            for n in reversed(priority):         # the first structure of mask_priority is painted last and wins
                lm[masks[n]] = value[n]
            _atomic_write(dst, lambda p: Image.fromarray(lm).save(p, format="PNG"))
            ctx.stats["overlap_px"] += int(sum(masks[n].sum() for n in names) - (lm > 0).sum())
        lm = np.asarray(Image.open(dst))
        shown = [n for n in present if (lm == value[n]).any()]   # a structure fully covered by a higher one is not shown
        boxes, box_labels = [], []
        for n in present:
            for b in components(masks[n].astype(np.uint8), 1, min_area):
                boxes.append([float(t) for t in b])
                box_labels.append(natives[n])
        labs = sorted(natives[n] for n in present)
        for n in present:
            ctx.stats[f"images_with:{natives[n]}"] += 1
        if len(shown) < len(present):
            ctx.stats["structure_hidden_by_priority"] += 1
        yield ctx.record(img, f"{IMAGES}/{stem}.png", "train", labels=labs, mask=str(dst),
                         mask_values={str(value[n]): natives[n] for n in shown},
                         mask_labels=sorted(natives[n] for n in shown), boxes=boxes, box_labels=box_labels,
                         count=len(boxes), size=[w, h], group_override=group_of[subj], subject=subj, image_number=k)
