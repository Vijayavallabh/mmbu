"""BraTS-PEDs 2023 adapter (registry brats_ped_subregion; download_group brats_ped).

Release: ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData.zip (Synapse syn51615054 version 1, 2,007,935,213 bytes, md5
ba476f92ebf3517a52d9b501c8e2f195), the official TRAINING data of the CBTN-CONNECT-DIPGR-ASNR-MICCAI BraTS-PEDs 2023
challenge (paediatric high-grade glioma: astrocytoma and diffuse midline glioma, treatment-naive mpMRI). Layout from the
zip's central directory (read 2026-12-03 by HTTP range requests of the user's copy, jvv7/mmbu-user @ 53ae8fa5; 595 entries,
no other member): <root> = ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData/ with 99 case folders BraTS-PED-<NNNNN>-000/
(adapter_args.case_list: data_engine/fetch_lists/brats_ped_cases.json lists them), each holding
BraTS-PED-<NNNNN>-000-{t1c,t1n,t2f,t2w,seg}.nii.gz. The validation data (syn51929861, images only) is never
fetched; a ValidationData zip or folder below <raw> or <raw>/_downloads stops the run (adapter_args.never_open). The 24 test
cases were never released.

Volumes: co-registered to the SRI24 template, resampled to 1 mm isotropic and skull-stripped (BraTS-PEDs papers), checked
here per case from the label map's header (adapter_args.expected_shape, expected_zooms; anything else raises). Label maps:
1 = NC (non-enhancing component: non-enhancing tumour, cystic component and necrosis), 2 = ED (peritumoral edema), 3 = ET
(enhancing tumour) (results paper, MELBA 2025, section 2.2: 'non-enhancing component (NC ...; label 1), ED (label 2), and
ET (label 3)'); a map holding any other value is skipped and counted (skip:unlisted_mask_values), as in brats2021.

Slices, rendering, speck cleanup, boxes and the signal guard are brats2021's (its _process_case, _run and render_key are
reused unchanged, with this release's file suffixes as sequence keys): per case the axial slices with >= min_area labelled
voxels, thinned to max_slices (rule 'ends'), rendered in all four sequences (records carry 'sequence' T2-FLAIR, T1, T1Gd,
T2) with one window per volume (percentiles drawn from a generator seeded by download group, case and sequence); slice PNGs
under <raw>/_derived/slices/<render key>/, label maps under <raw>/_derived/masks/<entry id>/.

Groups: the subject, i.e. the case folder without its '-000' time-point suffix (one treatment-naive session per patient;
every case of the release is time point 000; any other suffix raises). Side: core's group hash keyed by the download group
(holdout_frac 0.08). No subject of this release is in another registry entry (adult BraTS entries hold adult gliomas).

Duplicates inside the release (build of 2026-12-03, registry adapter_args): every file is hashed (sha256) at build time.
  - identical_cases {copy: kept case}: a case whose five files are byte-identical to another case's is that case's copy and
    is skipped (stat skip:identical_copy); the kept case is the lowest ID of the set. An identical set that is not declared,
    or a declared pair that is not identical, stops the run.
  - same_patient [[case, case, ...]]: cases that are one patient under several IDs (pixel evidence recorded in the
    registry) share one group, the lowest ID's subject, and train (the brain-tumour family's rule for same-patient IDs,
    data_engine/fetch_lists/brain_tumour_crosswalk.py).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from data_engine.adapters.core import AdapterError, Context
from data_engine.adapters.custom.brats2021 import MAX_WORKERS, SLICE_RULES, _run, render_key, sha256_file
from data_engine.guard import assert_not_quarantined

SEQUENCES = ("t2f", "t1n", "t1c", "t2w")             # release file suffixes
SEQUENCE_NAMES = {"t2f": "T2-FLAIR", "t1n": "T1", "t1c": "T1Gd", "t2w": "T2"}
ROOT = "ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData"
CASE = re.compile(r"^BraTS-PED-(\d{5})-(\d{3})$")
ALLOWED_TOP_LEVEL = {"_downloads", "_derived", "download_log.jsonl"}
LIST_DIR = Path(__file__).resolve().parents[2] / "fetch_lists"


def check_layout(raw: Path, root: str, never_open: list[str]) -> Path:
    for name in never_open:
        for base in (raw, raw / "_downloads"):
            hits = sorted(base.glob(name)) if base.is_dir() else []
            if hits:
                raise AdapterError(f"brats_ped: {hits[0]} is official validation or test material, never read")
    top = {p.name for p in raw.iterdir()}
    if root not in top or top - ALLOWED_TOP_LEVEL - {root}:
        raise AdapterError(f"brats_ped: {raw} holds {sorted(top)}; expected {root!r} (and _downloads)")
    return raw / root


def discover(root: Path) -> dict[str, dict[str, Path]]:
    """Case folder -> {suffix: file}; each folder must hold exactly the five files of its case."""
    cases = {}
    for d in sorted(root.iterdir()):
        m = CASE.match(d.name)
        if not d.is_dir() or not m:
            raise AdapterError(f"brats_ped: {d.name!r} in {root} is not a case folder BraTS-PED-<NNNNN>-<TTT>")
        files = {p.name for p in d.iterdir()}
        want = {f"{d.name}-{s}.nii.gz" for s in (*SEQUENCES, "seg")}
        if files != want:
            raise AdapterError(f"brats_ped: {d.name} holds {sorted(files - want)[:3]} beyond / lacks "
                               f"{sorted(want - files)[:3]} of its five files")
        cases[d.name] = {s: d / f"{d.name}-{s}.nii.gz" for s in (*SEQUENCES, "seg")}
    return cases


def params_for(ctx: Context) -> dict:
    a = ctx.args
    if a.get("mode", "subregion") != "subregion" or a.get("parts"):
        raise AdapterError("brats_ped: mode subregion only, no parts")
    natives = {lab["native"] for lab in ctx.entry["labels"]}
    seqs = list(a.get("sequences") or SEQUENCES)
    if not seqs or set(seqs) - set(SEQUENCES) or len(set(seqs)) != len(seqs):
        raise AdapterError(f"brats_ped: sequences must be distinct members of {SEQUENCES}, got {seqs}")
    p = {"mode": "subregion", "sequences": seqs, "min_area": int(a.get("min_area", 30)),
         "max_slices": int(a.get("max_slices", 12)), "box_min_area": int(a.get("box_min_area", 16)),
         "slice_rule": a.get("slice_rule", "ends"), "min_signal_frac": float(a.get("min_signal_frac", 0.5)),
         "affine_atol": float(a.get("affine_atol", 1e-3)),
         "seed_key": (ctx.entry.get("source") or {}).get("download_group") or ctx.entry["id"]}
    if p["slice_rule"] not in SLICE_RULES:
        raise AdapterError(f"brats_ped: slice_rule must be one of {SLICE_RULES}, got {p['slice_rule']!r}")
    p["speck_area"] = int(a.get("speck_area", p["box_min_area"]))
    if p["speck_area"] < p["box_min_area"]:
        raise AdapterError("brats_ped: speck_area must be >= box_min_area, so that every component left is boxed")
    pct = a.get("mri_percentiles") or {"lo": [0.0, 1.0], "hi": [99.0, 99.9]}
    p["lo_pct"], p["hi_pct"] = [float(x) for x in pct["lo"]], [float(x) for x in pct["hi"]]
    p["label_values"] = sorted(int(v) for v in (a.get("label_map_values") or [1, 2, 3]))
    p["select_values"] = sorted(int(v) for v in (a.get("select_values") or p["label_values"]))
    if not p["select_values"] or set(p["select_values"]) - set(p["label_values"]):
        raise AdapterError("brats_ped: select_values (label-map values that pick slices) must be label-map values")
    names = ctx.mask_value_map()
    if set(names.values()) != natives or len(names) != len(natives) or set(names) != set(p["label_values"]):
        raise AdapterError(f"brats_ped: mask_values must map each label-map value {p['label_values']} to one native "
                           f"{sorted(natives)}, got {names}")
    p["names"] = names
    return p


def identical_copies(cases: dict[str, dict[str, Path]], declared: dict[str, str]) -> set[str]:
    """Cases whose five files are byte-identical to a lower case's (sha256 of every file); they must be exactly the
    declared copies (copy -> kept case, the lowest ID of its set). Returns the copies to skip."""
    by_sig: dict[tuple, list[str]] = {}
    for case in sorted(cases):
        files = cases[case]
        by_sig.setdefault(tuple(sha256_file(files[s]) for s in (*SEQUENCES, "seg")), []).append(case)
    found = {c: same[0] for same in by_sig.values() if len(same) > 1 for c in same[1:]}
    if found != declared:
        raise AdapterError(f"brats_ped: identical cases {found} differ from adapter_args.identical_cases {declared} "
                           "(review: an undeclared copy, or a declared pair that is not byte-identical)")
    return set(found)


def patient_links(links: list, cases: dict, copies: set[str]) -> dict[str, str]:
    """Case -> the subject of the lowest case of its same-patient set (adapter_args.same_patient)."""
    out = {}
    for link in links:
        link = sorted(link)
        if len(link) < 2 or set(link) - set(cases) or set(link) & (copies | set(out)):
            raise AdapterError(f"brats_ped: same_patient set {link} must name two or more distinct case folders of the "
                               "release, none of them a skipped copy or in another set")
        out.update({c: link[0].rsplit("-", 1)[0] for c in link})
    return out


def check_geometry(case: str, seg: Path, shape: list[int], zooms: list[float]) -> None:
    import nibabel as nib
    img = nib.load(str(seg))                                   # header only
    got_zooms = [round(float(z), 3) for z in img.header.get_zooms()[:3]]
    if list(img.shape) != list(shape) or got_zooms != [round(float(z), 3) for z in zooms]:
        raise AdapterError(f"brats_ped: {case} label map is {img.shape} at {got_zooms} mm; expected {shape} at {zooms}")


def iter_records(ctx: Context) -> Iterator[dict]:
    a = ctx.args
    assert_not_quarantined(ctx.raw)
    params = params_for(ctx)
    if not ctx.usable("train"):              # the zip holds the official training cohort only
        return
    root = check_layout(ctx.raw, a.get("root", ROOT), list(a.get("never_open") or []))
    cases = discover(root)
    if len(cases) != int(a["expected_cases"]):
        raise AdapterError(f"brats_ped: {len(cases)} case folders, expected_cases {a['expected_cases']}")
    if a.get("case_list"):                   # the case folders of the zip's central directory (data_engine/fetch_lists/)
        listed = set(json.loads((LIST_DIR / a["case_list"]).read_text())["cases"])
        if set(cases) != listed:
            raise AdapterError(f"brats_ped: case folders differ from {a['case_list']}: missing "
                               f"{sorted(listed - set(cases))[:3]}, unknown {sorted(set(cases) - listed)[:3]}")
    timepoints = {CASE.match(c).group(2) for c in cases}
    if timepoints != {"000"}:
        raise AdapterError(f"brats_ped: time points {sorted(timepoints)}; this registration expects one session per "
                           "patient (000)")
    for files in cases.values():
        for path in files.values():
            assert_not_quarantined(path)
    copies = identical_copies(cases, {str(k): str(v) for k, v in (a.get("identical_cases") or {}).items()})
    links = patient_links(list(a.get("same_patient") or []), cases, copies)
    ctx.stats["skip:identical_copy"] += len(copies)
    ctx.stats["same_patient_cases"] += len(links)
    out_dir = str(ctx.raw / "_derived" / "slices" / render_key(params))
    mask_dir = str(ctx.raw / "_derived" / "masks" / ctx.entry["id"])
    jobs = []
    for case, files in cases.items():
        if case in copies:
            continue
        check_geometry(case, files["seg"], a["expected_shape"], a["expected_zooms"])
        subject = links.get(case) or case.rsplit("-", 1)[0]
        jobs.append({"case": case, "subject": subject, "mode": "subregion", "label": str(files["seg"]),
                     "images": {s: str(files[s]) for s in params["sequences"]},
                     "rels": {s: files[s].relative_to(ctx.raw).as_posix() for s in params["sequences"]},
                     "params": params, "out_dir": out_dir, "mask_dir": mask_dir})
    workers = max(1, min(MAX_WORKERS, int(a.get("workers", MAX_WORKERS))))
    for job, (slices, st) in _run(jobs, workers):
        ctx.stats.update(st)
        ctx.stats["cases"] += 1
        if not slices:
            ctx.stats["cases_without_records"] += 1
            continue
        for s in slices:
            for seq in params["sequences"]:
                if seq not in s["images"]:
                    continue
                fields = {k: s[k] for k in ("mask", "mask_values", "mask_labels", "labels", "boxes", "box_labels",
                                            "detection_ok")}
                rec = ctx.record(Path(s["images"][seq]), f"{job['rels'][seq]}#axial{s['z']}", "train",
                                 group_override=job["subject"], count=None, size=s["size"], **fields)
                rec.update(sequence=SEQUENCE_NAMES[seq], window=s["windows"][seq], case=job["case"])
                if job["case"] in links:         # one patient under several IDs trains (crosswalk rule)
                    rec["split"] = "train"
                yield rec
