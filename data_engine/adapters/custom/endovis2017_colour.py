"""Colour check of the EndoVis 2017 RIS training release: it derives adapter_args.skip_frames of endovis2017_ris_binary,
_parts and _types (one list in the three entries). Numbers only (tier C): frames and label images are decoded to arrays;
nothing is rendered, written as an image or viewed. The adapter does not import this module; it skips the listed frames
(skip:listed_frame), and this module recomputes the list from the release on disk.

  uv run python -m data_engine.adapters.custom.endovis2017_colour [--workers 4] [--check]

Model, per sequence, on the camera window at 1/4 scale (means of 4 x 4 pixel blocks: 256 x 320 blocks per frame):
  bins      the RGB of each block mean quantized to 16 levels per channel (4,096 colour bins)
  labelled  blocks holding a label pixel after the adapter's cleaning (endovis2017_ris.snap with value_tolerance,
            remove_specks with speck_px): 'robotic' for the robotic instance folders, 'other' for the 'Other' folders
  fit       the frames that adapter_args annotation_gaps / annotation_partial do not name (their label sets are known to
            be incomplete)
  P(b)      P(robotic instrument | colour bin b) = (n_robotic(b) + 5 prior) / (n_robotic(b) + n_unlabelled(b) + 5) over
            the fit frames ('other' blocks counted in neither; prior = the robotic share of the counted blocks)
  U(f)      the sum of P over the blocks of frame f that no label covers: instrument-coloured mass without a label
  T         the median, over the robotic instances and the frames that label them, of the sum of P over the instance's
            blocks: the mass of a typical instrument of the sequence
  E(f)      (U(f) - the median of U over the other 2 x WINDOW frames of f's baseline window) / T; the window
            (baseline_window) is f - WINDOW ... f + WINDOW, shifted, not cut, at the sequence edges: frames 0 ... 40 for
            the first 20 frames and the last 41 frames for the last 20
A frame is listed when E(f) >= THRESHOLD and the adapter keeps it otherwise: not a byte copy of an earlier frame
(skip:duplicate_frame), a robotic union of at least min_area pixels (skip:no_instrument), not named by the gap or
partial rule (skip:annotation_gap / _partial).

Baseline (2026-12-01, second rule, edges fixed the same day): the median of the 40 frames nearest f. A run of up to
WINDOW (20) frames that carry the same unlabelled object fills at most 19 of the 40 places, wherever it lies, so every
frame of such a run is scored against frames outside the run (tests: runs of 13 and 20 frames at the start, in the middle
and at the end are listed in full). A run of more than 20 frames can fill half of its middle frames' windows and raise
their baseline; the release has one stretch of more than 20 frames whose U stays >= 0.9 T above the sequence median,
sequence 7 frames 000-025 (1.06-2.64 T), and it holds no object: its largest unlabelled instrument-coloured component
(P >= 0.5, 8-connected) has at most 82 blocks (0.04 T), while the sequence's vessel sealer, labelled from frame 024 on
(entering at the right edge), shows a P >= 0.5 component of 968 blocks or more on 90% of its labelled frames (median
1,776). As merged, the second rule cut the window at the edges (frames 0 ... f + 20 near the start), so a run of 11
or more frames within 20 frames of an edge raised its own baseline: a 13-frame run at frames 0-12 was listed on 8 of its
frames, a 20-frame run at 0-19 on 1, and the same at the end (the re-verification of 2026-12-01). Shifting the window
changes E only on the first and last 20 frames of a sequence; on the release it lists sequence 7 frames 000-003 and 006
besides the 49 of the cut window (their cut windows lay in frames 000-026, all but 026 inside the stretch above; the
median of frames 000-040 lies on the stretch's lower level, 013-025 at 1.06-1.33 T, against which 000-012 at 1.78-2.64 T
are scored) and drops none.
The first rule (2026-12-01, scratch build_endovis2017_r) compared each frame with the median of its +-6 kept neighbours;
there a run of elevated frames raised its own baseline and only its peak was listed (sequence 4 frames 009-015: frame 015
listed at 1.16, frames 009-014 kept at -0.01 to 0.82). Over the 1,701 frames the adapter keeps without skip_frames, the
median of the 40 frames nearest f gives 45 frames at E >= 1.0 (54 at 0.9, 62 at 0.8; median -0.01, p95 0.58, p99 1.43);
the 20th percentile of the same 40 frames (f excluded) gives 114 at 1.0 (109 with the window as merged, cut at the edges;
the 104 quoted before counted f in the window): it sits below the median by 0.06-0.34 T (per-sequence medians), so noisy
sequences are listed in long runs (57 frames of sequence 7; 53 with the cut window). One baseline per sequence (its 20th
percentile) gives 255 (scene changes dominate it).
Threshold: the 19 frames where the labels themselves show an unlabelled instrument (sequence 8's static retractor,
empty on 18 frames between identical labels, and sequence 5 frame 213; endovis2017_ris docstring 'Annotation gaps')
score E = 0.96-2.27 under this baseline (5/213, near the end of its sequence, 2.14 with the cut window). THRESHOLD = 0.9
lists every one of them (1.0 would miss sequence 8 frame 069 at 0.96), so the check finds an unlabelled instrument at the
level of the confirmed ones.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.core import AdapterError
from data_engine.adapters.custom import endovis2017_ris as ris
from data_engine.adapters.custom.endovis2017_common import (CROP_BOX, FRAME_SIZE, MAX_WORKERS, frame_number, mp_context,
                                                            read_gray_window)
from data_engine.guard import assert_not_quarantined

BLOCK = 4                                 # block side in pixels (1/4 scale)
LEVELS = 16                               # quantization levels per RGB channel
SMOOTH = 5.0                              # pseudo-count of the P model (towards the prior)
WINDOW = 20                               # E(f): the median of U over f - WINDOW ... f + WINDOW, f excluded
THRESHOLD = 0.9                           # E(f) >= THRESHOLD lists the frame (module docstring: calibration)
ENTRY = "endovis2017_ris_binary"          # the three RIS entries carry the same skip_frames


def colour_bins(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 image -> (H // 4, W // 4) int32 colour bin of each 4 x 4 block mean (16 levels per channel)."""
    h, w = rgb.shape[0] // BLOCK, rgb.shape[1] // BLOCK
    a = rgb[: h * BLOCK, : w * BLOCK].astype(np.float32).reshape(h, BLOCK, w, BLOCK, 3).mean(axis=(1, 3))
    q = np.clip(a // (256 // LEVELS), 0, LEVELS - 1).astype(np.int32)
    return q[..., 0] * LEVELS * LEVELS + q[..., 1] * LEVELS + q[..., 2]


def block_any(m: np.ndarray) -> np.ndarray:
    """(H, W) bool -> (H // 4, W // 4): a block is set when any of its pixels is."""
    h, w = m.shape[0] // BLOCK, m.shape[1] // BLOCK
    return m[: h * BLOCK, : w * BLOCK].reshape(h, BLOCK, w, BLOCK).any(axis=(1, 3))


def colour_model(bins: np.ndarray, robotic: np.ndarray, other: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """P(robotic | colour bin) (LEVELS**3,) from frames[fit]: bins, robotic and other are (n, h, w), fit is (n,) bool."""
    unl = ~(robotic | other)
    nr = np.bincount(bins[fit][robotic[fit]], minlength=LEVELS ** 3).astype(np.float64)
    nu = np.bincount(bins[fit][unl[fit]], minlength=LEVELS ** 3).astype(np.float64)
    prior = nr.sum() / max(1.0, nr.sum() + nu.sum())
    return (nr + SMOOTH * prior) / (nr + nu + SMOOTH)


def baseline_window(f: int, n: int, window: int = WINDOW) -> tuple[int, int]:
    """[lo, hi) of the 2 * window + 1 frames whose others are frame f's baseline in a sequence of n frames:
    f - window ... f + window, shifted (not cut) at the sequence edges, i.e. frames 0 ... 2 * window for the first
    `window` frames and the last 2 * window + 1 frames for the last `window`; all n frames when n <= 2 * window + 1."""
    span = 2 * window + 1
    lo = min(max(0, f - window), max(0, n - span))
    return lo, min(n, lo + span)


def excess(U: np.ndarray, T: float, window: int = WINDOW) -> np.ndarray:
    """E(f) = (U(f) - median of U over the other frames of baseline_window(f)) / T (0 for a frame without neighbours).
    Every frame has 2 * window others (fewer only in a sequence of at most 2 * window frames), so a run of up to `window`
    frames fills at most window - 1 of them and each of its frames is scored against frames outside the run, at the
    sequence edges as in the middle. A longer run can fill half of its middle frames' windows and raise their baseline."""
    out = np.zeros(len(U))
    for f in range(len(U)):
        lo, hi = baseline_window(f, len(U), window)
        nb = np.concatenate([U[lo:f], U[f + 1:hi]])
        out[f] = (U[f] - float(np.median(nb))) / T if len(nb) and T > 0 else 0.0
    return out


def sequence_scores(job: dict) -> dict:
    """One sequence: {"seq", "frames", "E", "U", "T", "union_area", "md5"} (frames in order). job: seq, dir, instances
    [(folder, is_other)], fit_out (frames named by the gap and partial rules), tol, speck_px, window."""
    d = Path(job["dir"])
    frames = sorted(f for f in (frame_number(p.name) for p in (d / "left_frames").glob("frame*.png"))
                    if f is not None and f <= job["max_frame"])
    n, (w, h) = len(frames), (CROP_BOX[2] - CROP_BOX[0], CROP_BOX[3] - CROP_BOX[1])
    bins = np.zeros((n, h // BLOCK, w // BLOCK), np.int32)
    robotic = np.zeros(bins.shape, bool)
    other = np.zeros(bins.shape, bool)
    inst = {folder: np.zeros(bins.shape, bool) for folder, is_other in job["instances"] if not is_other}
    union_area, md5 = [], []
    for i, f in enumerate(frames):
        data = (d / "left_frames" / f"frame{f:03d}.png").read_bytes()
        md5.append(hashlib.md5(data).hexdigest())
        with Image.open(io.BytesIO(data)) as im:
            if im.size != FRAME_SIZE:
                raise AdapterError(f"{d.name} frame {f}: size {im.size}, expected {FRAME_SIZE}")
            bins[i] = colour_bins(np.asarray(im.convert("RGB").crop(CROP_BOX)))
        union = np.zeros((h, w), bool)
        for folder, is_other in job["instances"]:
            g, _ = read_gray_window(d / "ground_truth" / folder / f"frame{f:03d}.png")
            m = ris.snap(g, (ris.OTHER_VALUE,) if is_other else ris.PART_VALUES, job["tol"])
            m, _ = ris.remove_specks(m, job["speck_px"])
            if is_other:
                other[i] |= block_any(m > 0)
            else:
                union |= m > 0
                inst[folder][i] = block_any(m > 0)
                robotic[i] |= inst[folder][i]
        union_area.append(int(union.sum()))
    fit_out = set(job["fit_out"])
    fit = np.array([f not in fit_out for f in frames])
    P = colour_model(bins, robotic, other, fit).astype(np.float32)
    Pm = P[bins]
    U = np.array([float(Pm[i][~(robotic[i] | other[i])].sum()) for i in range(n)])
    masses = [float(Pm[i][m[i]].sum()) for m in inst.values() for i in range(n) if m[i].any()]
    T = float(np.median(masses)) if masses else 0.0
    E = excess(U, T, job["window"])
    return {"seq": job["seq"], "frames": frames, "E": E.tolist(), "U": U.tolist(), "T": T, "union_area": union_area,
            "md5": md5}


def flagged_frames(args: dict) -> dict[int, set[int]]:
    """{sequence: frames named by adapter_args annotation_gaps or annotation_partial}."""
    out: dict[int, set[int]] = {}
    for key in ("annotation_gaps", "annotation_partial"):
        for s, d in (args.get(key) or {}).items():
            for fs in (d or {}).values():
                out.setdefault(int(s), set()).update(int(f) for f in fs or [])
    return out


def listed_frames(results: list[dict], args: dict, threshold: float = THRESHOLD) -> dict[int, list[int]]:
    """{sequence: [frames]} the check lists: E >= threshold on the frames the adapter keeps otherwise (release order)."""
    flagged, min_area, seen = flagged_frames(args), int(args.get("min_area", 1000)), set()
    out: dict[int, list[int]] = {}
    for r in sorted(results, key=lambda r: r["seq"]):
        for f, e, area, md5 in zip(r["frames"], r["E"], r["union_area"], r["md5"]):
            dup = md5 in seen
            seen.add(md5)
            if dup or area < min_area or f in flagged.get(r["seq"], set()):
                continue
            if e >= threshold:
                out.setdefault(r["seq"], []).append(f)
    return out


def scores(raw: Path, args: dict, workers: int = 4, window: int = WINDOW) -> list[dict]:
    """sequence_scores() for the training sequences of the release in raw (1 ... max_sequence but exclude_sequences,
    frames <= max_frame: the adapter's training split; nothing else is opened)."""
    assert_not_quarantined(raw)
    flagged, exclude = flagged_frames(args), {int(s) for s in args.get("exclude_sequences") or []}
    jobs = []
    for seq in range(1, int(args.get("max_sequence", 8)) + 1):
        d = raw / f"instrument_dataset_{seq}"
        if seq in exclude or not d.is_dir():
            continue
        assert_not_quarantined(d)
        folders = sorted((args.get("expected_folders") or {}).get(seq) or [])
        jobs.append({"seq": seq, "dir": str(d), "window": window, "max_frame": int(args.get("max_frame", 224)),
                     "instances": [(fo, args["folder_types"][fo] == "Other") for fo in folders],
                     "fit_out": sorted(flagged.get(seq, set())), "tol": int(args.get("value_tolerance", 1)),
                     "speck_px": int(args.get("speck_px", 64))})
    workers = max(1, min(MAX_WORKERS, int(workers), len(jobs)))
    if workers == 1:
        return [sequence_scores(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context()) as ex:
        return list(ex.map(sequence_scores, jobs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4, help="process pool (the parent adds one process)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--check", action="store_true", help="exit 1 when the list differs from the registry's skip_frames")
    a = ap.parse_args(argv)
    from data_engine.download import raw_dir
    from data_engine.registry.ledger import load_entries
    entry = load_entries()[ENTRY]
    args = entry["adapter_args"]
    res = scores(raw_dir(entry), args, a.workers, a.window)
    found = listed_frames(res, args, a.threshold)
    by_seq = {r["seq"]: r for r in res}
    print(json.dumps({"T": {r["seq"]: round(r["T"], 1) for r in res}, "listed": sum(len(v) for v in found.values())}))
    for s, fs in sorted(found.items()):
        r = by_seq[s]
        print(f"  {s}: {fs}   # E " + ", ".join(f"{f:03d} {r['E'][r['frames'].index(f)]:.2f}" for f in fs))
    if a.check:
        want = {int(s): sorted(int(f) for f in fs) for s, fs in (args.get("skip_frames") or {}).items() if fs}
        if want != {s: sorted(v) for s, v in found.items()}:
            print("skip_frames differs from the registry", file=sys.stderr)
            return 1
        print("skip_frames matches the registry")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
