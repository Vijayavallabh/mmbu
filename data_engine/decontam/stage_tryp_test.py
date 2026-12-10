"""Stage the reference set tryp_test (docs/compliance.md section 4, the Tryp line of 2026-12-06, user approval) without
registering it, and delete the received frames once the staged hashes are proven equal to them.

  uv run python -m data_engine.decontam.stage_tryp_test plan      # dry run: gate, what is on disk, the next step
  uv run python -m data_engine.decontam.stage_tryp_test build     # received frames -> STAGING/tryp_test.{npz,json}
  uv run python -m data_engine.decontam.stage_tryp_test check     # the staged npz (+ an exact re-hash while frames exist)
  uv run python -m data_engine.decontam.stage_tryp_test overlap   # both Tryp caches (and trypanosome look-alikes) vs it
  uv run python -m data_engine.decontam.stage_tryp_test sample    # a sample of every compact cache vs the staged set
  uv run python -m data_engine.decontam.stage_tryp_test delete    # re-hash = npz, then delete the frames and confirm
  uv run python -m data_engine.decontam.stage_tryp_test left      # what build_shards keeps (installed set only)
  uv run python -m data_engine.decontam.stage_tryp_test entry     # print the TEST_SPLIT_SETS entry

As for corn_pro_test (data_engine/decontam/stage_corn_pro_test.py; the shared steps live in data_engine/decontam/staging.py):
build_shards and build_msv refuse to start while a set registered in build_reference_hashes.TEST_SPLIT_SETS has no .npz in
reference_hashes/, so the set is built from the explicit SPEC (the exact TEST_SPLIT_SETS entry, ENTRY_CODE) into STAGING by
build_reference_hashes.build_test_split_spec: hash_files with every reference variant (raw, depad, nooverlay /
depad_nooverlay when overlay-coloured pixels are found, and the 7 dihedral transforms of each base) and opaque ids keyed by
the frame's path below the reference-only folder, i.e. its member name. Install order: STAGING/tryp_test.npz into
reference_hashes/ first, then the entry (a coordinator step; this module never writes reference_hashes/).

The frames come from data_engine.fetch_lists.tryp_test_reference (reference-only folder REF_DIR; the expected names are
the ones its last fetch line lists, so they stay known after the frames are deleted). Every test frame belongs to one
reference group, 'test' (hits are never attributed to a video or a microscope). build runs only while both Tryp ledger
rows are approved (the receiver's gate, which also guards the fetch, so no frame is on disk before the stamp); delete is
never gated, so received frames can always be removed.

delete is the end of the frames' life: it re-checks the staged npz (exactly the received ids with every reference
variant) and re-hashes every received frame on disk (hash_image, reference=True: the builder's call), and only when all
rows are equal it deletes exactly the received frames and the fetch state (tryp_test_reference.delete_received: literal
paths; any other file below REF_DIR stops it before anything is removed), then records confirm_deleted (nothing left
below REF_DIR) in the download log and the staged summary.

overlap applies build_shards' decision rule exactly (staging.score: Deduper over the staged index, per-row SET_MATCH_RULES
with the dihedral rows, the near-exact rule and the candidate-side de-padded hash; whole-group drops, the group being the
video) to the compact-cache records of both Tryp entries and of every other registry training entry with a trypanosome
label (a hit there is a Tryp test frame re-hosted by that dataset or a false positive of the rule). Counts only
(docs/compliance.md section 4: hit statistics are logged only as counts), printed and written to OVERLAP_LOG, with each
candidate's nearest long-hash distance to the set. left runs build_shards' own record path on both entries without
rendering (the training_hold refusal reported, split and official-split filter, apply_exclusions, Deduper.filter) with the
INSTALLED tryp_test.npz as the only reference set. sample estimates what the install changes elsewhere. check, overlap,
left, sample and delete merge their counts into STAGING/tryp_test.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam import staging as G
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, set_rule
from data_engine.fetch_lists import tryp_test_reference as F
from data_engine.guard import ComplianceError

SET_NAME = F.SET_NAME
SPEC = F.SPEC
ENTRY_CODE = '''    # Tryp official test frames (docs/compliance.md section 4, user approval 2026-12-06; user ruling 2026-12-04
    # 'Hash test frames'): the 612 JPEG frames Tryp/positive_images/test/images/positive_video_<NNN>_<frame>.jpg of the
    # approved Tryp.zip (figshare 22825787 v1; images only, never the label files or test.json), range-fetched alone
    # into this reference-only folder by `uv run python -m data_engine.fetch_lists.tryp_test_reference`, hashed, then
    # deleted by `uv run python -m data_engine.decontam.stage_tryp_test delete` (exact re-hash first; the receiver's
    # `--confirm-deleted` checks it). Tryp's official partition is by frame, not by video: 85 of its 88 training videos
    # also give frames to the test partition, so a training frame can be a near-copy of a test frame.
    # tryp_trypanosome_dic and tryp_trypanosome_phase enter training only after the dedup against this set.
    "tryp_test": ("images", "tryp_trypanosome_dic",
                  "/home/prachh/work/mmbu/raw/tryp/_reference_only/tryp_test",
                  "Tryp/positive_images/test/images/*.jpg"),
'''
STAGING = G.STAGING
OVERLAP_LOG = Path("/home/prachh/work/mmbu/logs/tryp_test_overlap.json")
WORKERS = 4                              # shared node: at most 4 hashing processes
GROUP = "test"                           # the one reference group: hits are never attributed to a video or microscope
LM, BLOOD, TRYP = "light microscopy", "blood", "trypanosom"


def require_stamped(ledger: dict | None = None, entries: dict | None = None) -> None:
    """The receiver's ledger gate of both Tryp rows (ComplianceError while either is not approved)."""
    F.gate(F.registered_ref(entries)[0], ledger, entries)


def expected_ids(names: list[str] | None = None) -> dict[str, str]:
    """{opaque id: 'test'} of the received frames: hash_files keys a frame by its path below REF_DIR, its member name."""
    names = F.received_names() if names is None else names
    return {B._opaque(SET_NAME, n): GROUP for n in names}


def check_npz(npz: Path, names: list[str] | None = None) -> dict:
    """Hash-only checks of a staged tryp_test npz (staging.check_npz): exactly the received ids with every reference
    variant. Raises ValueError on the first failure."""
    return G.check_npz(npz, SET_NAME, expected_ids(names), label="group")


def rehash_check(npz: Path, ref_dir: Path = F.REF_DIR, names: list[str] | None = None, workers: int = 1) -> dict:
    """While the frames are on disk: every received frame is there (and nothing else matches the glob), and its re-hash
    equals its npz rows (staging.rehash_check: variant names, pHash, dHash, long hash)."""
    names = F.received_names() if names is None else names
    return G.rehash_check(npz, SET_NAME, ref_dir, F.images_on_disk(ref_dir), names, noun="frames", workers=workers)


def build(out_dir: Path = STAGING, workers: int = WORKERS, ref_dir: Path = F.REF_DIR, group_dir: Path = F.GROUP_DIR,
          ledger: dict | None = None, entries: dict | None = None) -> dict:
    """Hash the received frames into out_dir/tryp_test.npz (never the live reference_hashes/) and write the json summary
    beside it. The frames on disk must be exactly the ones the last fetch line lists."""
    require_stamped(ledger, entries)
    line = F.received_line(group_dir)
    names = sorted(line["names"])
    on_disk = F.images_on_disk(ref_dir)
    if on_disk != names:
        raise SystemExit(f"{len(set(names) - set(on_disk))} received frames missing below {ref_dir}, "
                         f"{len(set(on_disk) - set(names))} not received: fetch again (resumable) before the build")
    spec = ("images", F.ENTRY, str(ref_dir), F.IMAGE_GLOB)
    url, size = F.registered_ref(entries)
    return G.build(SET_NAME, spec, expected_ids(names), out_dir, workers, label="group",
                   extra={"registry": list(F.ENTRIES), "archive": url, "archive_bytes": size,
                          "names_count": line["names_count"], "names_sha256": line["names_sha256"],
                          "fetched": line["time"]}, entry_code=ENTRY_CODE)


def delete(npz: Path = STAGING / f"{SET_NAME}.npz", ref_dir: Path = F.REF_DIR, group_dir: Path = F.GROUP_DIR,
           staging: Path = STAGING, workers: int = 1) -> dict:
    """The staged npz must hold exactly the received ids (check_npz) and equal a re-hash of every received frame on disk
    (rehash_check); then exactly the received frames and the fetch state are deleted (tryp_test_reference.delete_received)
    and confirm_deleted is logged. Nothing is deleted when a check fails."""
    if not npz.exists():
        raise SystemExit(f"{npz}: no staged npz; run build (and check) before the frames are deleted")
    names = F.received_names(group_dir)
    chk = check_npz(npz, names)
    same = rehash_check(npz, ref_dir, names, workers)
    gone = F.delete_received(ref_dir, names)
    line = F.confirm_deleted(ref_dir, group_dir)
    res = {"npz": str(npz), "npz_sha256": G.sha256_file(npz), "images": chk["images"], "rows": chk["rows"], **same,
           **gone, "files_left": line["files_left"], "event": line["event"], "time": line["time"]}
    if (staging / f"{SET_NAME}.json").exists():
        record(staging, "images_deleted", res)
    return res


# ---- overlap -------------------------------------------------------------------------------------------------------
def score(index: RefIndex, records: list[dict], workers: int = WORKERS, names: list[str] | None = None) -> dict:
    """build_shards' dedup on `records` with attribution (staging.score). Counts only."""
    return G.score(index, records, expected_ids(names), workers, label="group", noun="frames")


def lookalike_entries(entries: dict | None = None) -> list[str]:
    """Registry light-microscopy blood training entries with a trypanosome label (native, target, rendering or synonym)
    other than the two Tryp entries."""
    from data_engine.registry.ledger import load_entries
    entries = load_entries() if entries is None else entries

    def tryp_label(e: dict) -> bool:
        words = [str(w) for lab in e.get("labels") or [] for w in [lab.get("native"), lab.get("target"),
                                                                    *(lab.get("renderings") or []),
                                                                    *(lab.get("synonyms") or [])]]
        return any(TRYP in w.lower() for w in words)
    return sorted(eid for eid, e in entries.items() if (e.get("metadata") or {}).get("modality") == LM
                  and (e.get("metadata") or {}).get("body_part") == BLOOD and e.get("role", "train") == "train"
                  and eid not in F.ENTRIES and tryp_label(e))


def overlap(npz: Path = STAGING / f"{SET_NAME}.npz", out: Path | None = OVERLAP_LOG, workers: int = WORKERS,
            names: list[str] | None = None) -> dict:
    index = RefIndex.load([npz])
    names = F.received_names() if names is None else names
    res = {"set": SET_NAME, "npz": str(npz), "npz_sha256": G.sha256_file(npz), "reference_rows": len(index),
           "rule": dict(zip(("long_t", "near_exact", "long_t_dihedral", "near_exact_dihedral"), set_rule(SET_NAME))),
           "candidate_depad_rule": candidate_depad_rule(), "tryp_cache": {}, "lookalike_cache": {}}
    for part, eids in (("tryp_cache", F.ENTRIES), ("lookalike_cache", lookalike_entries())):
        for eid in eids:
            recs, how = G.cache_split_records(eid)
            res[part][eid] = {"records": 0 if recs is None else len(recs), "read": how}
            for split in sorted({r["split"] for r in recs or []}):
                res[part][eid][split] = score(index, [r for r in recs if r["split"] == split], workers, names)
    res["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def overlap_counts(res: dict) -> dict:
    """{'<where>': {records, image_hits, groups_dropped, records_dropped}} of an overlap result."""
    out = {}
    for part in ("tryp_cache", "lookalike_cache"):
        for eid, splits in res[part].items():
            out |= {f"{eid} {s}": v for s, v in splits.items() if isinstance(v, dict)}
            if splits.get("records") == 0:
                out[eid] = {"records": 0, "read": splits.get("read")}
    keep = ("records", "image_hits", "groups_dropped", "records_dropped", "read")
    return {k: {f: v[f] for f in keep if f in v} for k, v in out.items()}


# ---- what build_shards keeps ---------------------------------------------------------------------------------------
def training_left(npz: Path = B.OUT_DIR / f"{SET_NAME}.npz", workers: int = WORKERS, entries: dict | None = None,
                  recs: dict[str, list[dict]] | None = None) -> dict:
    """build_shards.build_dataset's record path on both Tryp entries without rendering: the training_hold refusal
    (reported, not raised), the records with split 'train' and an official split in MixConfig.train_official_splits,
    build_shards.apply_exclusions, then Deduper.filter with this set's npz as the ONLY reference set (no other set, and
    never the dev set's hashes, is loaded). Kept and dropped counts only, per entry."""
    from data_engine.build_shards import MixConfig, apply_exclusions
    from data_engine.decontam.index import candidate_variants
    if npz.name != f"{SET_NAME}.npz":
        raise SystemExit(f"left: {SET_NAME}.npz only, not {npz.name}")
    if not npz.exists():
        raise SystemExit(f"{npz}: not installed yet")
    entries = F.tryp_entries() if entries is None else entries
    allowed = set(MixConfig().train_official_splits)
    index = RefIndex.load([npz])
    out = {"reference_sets": [npz.stem], "npz": str(npz), "npz_sha256": G.sha256_file(npz)}
    for eid in F.ENTRIES:
        entry = entries[eid]
        how = "given"
        rs = (recs or {}).get(eid)
        if rs is None:
            rs, how = G.cache_split_records(eid)
        train = [r for r in rs or [] if r["split"] == "train" and r.get("official_split", "train") in allowed]
        stats = Counter()
        after = apply_exclusions(entry, train, stats)
        variants = candidate_variants(entry)
        dd = Deduper(index, workers=workers)
        kept = dd.filter(after) if variants is None else dd.filter(after, candidate_variants=variants)
        out[eid] = {"read": how, "candidate_variants": variants is not None,
                    "training_hold": (entry.get("training_hold") or {}).get("since"), "records": len(rs or []),
                    "train_records": len(train), "after_apply_exclusions": len(after),
                    "image_hits": dd.stats["image_hits"], "groups_dropped": dd.stats["groups_dropped"],
                    "records_dropped": dd.stats["records_dropped"],
                    "unreadable_dropped": dd.stats["unreadable_dropped"],
                    "records_kept": len(kept), "groups_kept": len({r["group"] for r in kept})}
    return out


def sample(npz: Path = STAGING / f"{SET_NAME}.npz", per: int = G.SAMPLE_PER_CACHE, workers: int = WORKERS) -> dict:
    """Collateral estimate for the install (staging.sample). Counts only."""
    return G.sample(npz, SET_NAME, per, workers)


def record(staging: Path, key: str, value) -> None:
    G.record(staging, SET_NAME, key, value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["plan", "build", "check", "overlap", "left", "sample", "delete", "entry"])
    ap.add_argument("--staging", default=str(STAGING))
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--per-cache", type=int, default=G.SAMPLE_PER_CACHE, help="sample: records per compact cache")
    a = ap.parse_args(argv)
    if a.workers > WORKERS:
        raise SystemExit(f"--workers {a.workers}: at most {WORKERS} (shared node)")
    staging = Path(a.staging)
    npz = staging / f"{SET_NAME}.npz"
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        if a.step == "plan":
            print(json.dumps(F.plan(staging=staging), indent=1))
            return 0
        if a.step == "entry":
            print(ENTRY_CODE)
            if (staging / f"{SET_NAME}.json").exists():
                record(staging, "test_split_sets_entry", ENTRY_CODE)
            return 0
        # build runs only while both Tryp rows are approved (require_stamped); the receiver's fetch is gated the same
        # way, so no frame can be on disk before the stamp. delete is never gated: received frames can always go.
        if a.step == "build":
            s = build(staging, a.workers)
            print(json.dumps({k: v for k, v in s.items() if k != "test_split_sets_entry"}, indent=1))
        elif a.step == "check":
            res = check_npz(npz)
            if F.images_on_disk():
                res |= rehash_check(npz, workers=a.workers)
                record(staging, "rehash_before_deletion", {k: res[k] for k in ("frames_rehashed", "rows_equal")}
                       | {"time": now})
            else:
                res["frames_rehashed"] = 0
            record(staging, "check", {**res, "time": now})
            print(json.dumps(res, indent=1))
        elif a.step == "delete":
            print(json.dumps(delete(npz, staging=staging, workers=a.workers), indent=1))
        elif a.step == "sample":
            res = sample(npz, a.per_cache, a.workers)
            record(staging, "collateral_sample", res)
            print(json.dumps(res, indent=1))
        elif a.step == "left":
            res = training_left(workers=a.workers)
            record(staging, "training_left", {**res, "time": now})
            print(json.dumps(res, indent=1))
        else:
            res = overlap(npz, workers=a.workers)
            record(staging, "overlap", {"counts": overlap_counts(res), "log": str(OVERLAP_LOG), "time": res["time"]})
            print(json.dumps(res, indent=1))
    except ComplianceError as e:                          # reported and the run stops (exit 2); never ignored
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
