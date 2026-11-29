"""Opt-in candidate-side dedup variants (registry `dedup.candidate_variants`; coordinator decision 2026-11-28, option a,
for the mhsma_* entries): re-crops of a training crop 1-3 px away, its centre crop and the centre crop re-cut the same
way are hashed and matched against every reference set under the entry's calibrated cap.

Every other entry must be deduplicated exactly as before, byte for byte:
  - DEFAULT_DIGEST is the digest of the standard path's outputs (candidate hashes, hits, kept records, stats) on a fixed
    synthetic fixture, computed with the code of commit 9e75e51 (before the variants); the current code must reproduce it;
  - _OldDeduper is the pre-variant Deduper verbatim; the current Deduper without variants must give identical hashes, hits,
    kept records and stats, and build_dataset must write byte-identical shards, images and manifest with either;
  - only the four mhsma_* registry entries carry the key.
The helpers above the tests use only the API that existed at 9e75e51, so the digest can be recomputed against that tree.
"""
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import zoom

from data_engine.decontam.hashing import hash_image
from data_engine.decontam.index import Deduper, RefIndex, candidate_depad_rule, open_image
from eval.harness_replica.images import pad_to_512

REGISTRY = Path(__file__).resolve().parents[1] / "data_engine" / "registry" / "datasets"


# The fixture images (verbatim copies of tests/test_dedup_dihedral.py image() and jpeg() as of 9e75e51, kept here so
# that DEFAULT_DIGEST depends on nothing outside this file and the code under test).
def image(seed: int, size=(300, 220)) -> Image.Image:
    """Smooth random texture (no symmetry) with a bright blob and an intensity ramp at random places / directions:
    every dihedral transform changes it, and different seeds give unrelated images."""
    rng = np.random.default_rng(seed)
    w, h = size
    tex = zoom(rng.random((h // 12 + 1, w // 12 + 1)), 12, order=3)[:h, :w]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
    blob = ((xx - cx) ** 2 + (yy - cy) ** 2) < (min(w, h) * rng.uniform(0.08, 0.2)) ** 2
    ang = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(ang) * xx / w + np.sin(ang) * yy / h) * 60
    a = np.clip(60 + 140 * tex + 60 * blob + ramp, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([a, a, (a * 0.8).astype(np.uint8)], -1))


def jpeg(img: Image.Image, q: int = 85) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


MHSMA = ("mhsma_acrosome", "mhsma_head", "mhsma_tail", "mhsma_vacuole")
# sha256 of _default_outputs on _default_fixture, computed with the tree of commit 9e75e51 (data_engine/ and eval/ as of
# that commit; run 2026-11-28): the standard dedup path before the candidate variants existed.
DEFAULT_DIGEST = "259a805b47f9ff67e343ae0ddcc0d76d340b6530997359910ac545e62f08f020"


def _grey_texture(seed: int, size: int) -> Image.Image:
    """A grey smooth texture with a bright blob, like the MHSMA crops' plain grey background around a sperm head."""
    return image(seed, size=(size, size)).convert("L")


def _default_fixture(root: Path) -> tuple[list[dict], RefIndex]:
    """Records over synthetic images written to root and an index of benchmark-style reference copies covering the
    standard path's branches: a padded / JPEG copy (raw hit, whole group dropped), an intensity-inverted copy, a copy that
    only the candidate's de-padded hash meets, a 3 px diagonal re-crop and a centre crop (both missed by the standard
    rule), unrelated images and an unreadable file."""
    root.mkdir(parents=True, exist_ok=True)
    refs = []
    hit = image(101)
    refs.append(("r_hit", jpeg(pad_to_512(hit.resize((240, 176), Image.BICUBIC)), 85)))
    inv = image(102)
    refs.append(("r_inv", Image.fromarray(255 - np.asarray(inv))))
    bb = np.zeros((300, 300, 3), np.uint8)
    bb[:200, :210] = np.asarray(image(103, size=(210, 200)))
    bordered = Image.fromarray(bb)
    refs.append(("r_depad", jpeg(pad_to_512(bordered.resize((240, 240), Image.BICUBIC)), 90)))
    big = _grey_texture(104, 140)
    crop = big.crop((6, 6, 134, 134))
    refs.append(("r_recrop", big.crop((9, 9, 137, 137))))
    big2 = _grey_texture(105, 140)
    crop2 = big2.crop((6, 6, 134, 134))
    refs.append(("r_centre", crop2.crop((32, 32, 96, 96))))
    refs.append(("r_other", image(199)))
    rows = [("bench", rid, v, p, d, lh) for rid, im in refs for v, p, d, lh in hash_image(im, reference=True)]
    files = {"hit": hit, "sibling": image(201), "inv": inv, "bordered": bordered, "crop": crop, "crop2": crop2,
             "clean_a": image(202), "clean_b": _grey_texture(203, 128)}
    paths = {}
    for k, im in files.items():
        paths[k] = root / f"{k}.png"
        im.save(paths[k])
    paths["broken"] = root / "broken.png"
    paths["broken"].write_bytes(b"\x89PNG\r\n\x1a\n not an image")
    groups = {"hit": "g1", "sibling": "g1", "inv": "g2", "bordered": "g3", "crop": "g4", "crop2": "g5", "clean_a": "g6",
              "clean_b": "g7", "broken": "g8"}
    recs = [{"dataset_id": "toy", "group": groups[k], "image": str(p), "id": k} for k, p in paths.items()]
    return recs, RefIndex.from_rows(rows)


def _default_outputs(dd, records: list[dict]) -> tuple[list, set, list[str], dict]:
    """(candidate hashes, hits, kept record ids, stats) of a fresh standard-path run (API common to old and new code)."""
    hs = dd._hashes(records)
    found = dd.hits(records, hs)
    kept = dd.filter(records)
    return hs, found, [r["id"] for r in kept], dict(dd.stats)


def _digest(hs: list, found: set, kept: list[str], stats: dict) -> str:
    h = hashlib.sha256()
    for x in hs:
        if x is None:
            h.update(b"None|")
            continue
        h.update(f"{x[0]}|{x[1]}|{x[2]}|".encode() + bytes(np.asarray(x[3], np.uint8)))
        for v in (x[4] if len(x) > 4 else []):
            h.update(f"{v[0]}|{v[1]}|{v[2]}|".encode() + bytes(np.asarray(v[3], np.uint8)))
    h.update(repr(sorted(found)).encode() + repr(kept).encode() + repr(sorted(stats.items())).encode())
    return h.hexdigest()


# ---- the pre-variant Deduper, verbatim from data_engine/decontam/index.py at commit 9e75e51 --------------------------
def _old_hash_one(args) -> tuple | None:
    from data_engine.decontam.hashing import candidate_hashes
    load, path = args
    try:
        hs = candidate_hashes(load(path))
    except Exception:                    # truncated / corrupt file: it cannot be verified clean, so it is dropped
        return None
    return (*hs[0], hs[1:])


@dataclass
class _OldDeduper:
    index: RefIndex
    load: Callable[[str], Image.Image] = open_image
    embed_hits: Callable[[list[dict]], set[int]] | None = None
    stats: Counter = field(default_factory=Counter)
    workers: int = 1

    def _hashes(self, records: list[dict]) -> list[tuple | None]:
        jobs = [(self.load, r["image"]) for r in records]
        return [_old_hash_one(j) for j in jobs]

    def hits(self, records: list[dict], hashes: list[tuple | None] | None = None) -> set[int]:
        if not records or len(self.index) == 0:
            return set()
        hs = self._hashes(records) if hashes is None else hashes
        found = set()
        raw = [(i, h[1], h[2], h[3]) for i, h in enumerate(hs) if h is not None]
        extra = [(i, v[1], v[2], v[3]) for i, h in enumerate(hs) if h is not None for v in (h[4] if len(h) > 4 else [])]
        for rows, kw in ((raw, {}), (extra, candidate_depad_rule())):
            if rows:
                ph = np.array([r[1] for r in rows], dtype=np.uint64)
                dh = np.array([r[2] for r in rows], dtype=np.uint64)
                lh = np.stack([r[3] for r in rows])
                found |= {rows[j][0] for j, m in enumerate(self.index.match(ph, dh, lh, **kw)) if m}
        if self.embed_hits is not None:
            found |= self.embed_hits(records)
        return found

    def filter(self, records: list[dict]) -> list[dict]:
        hs = self._hashes(records) if records else []
        hit = self.hits(records, hs)
        unreadable = {i for i, h in enumerate(hs) if h is None}
        bad_groups = {(records[i]["dataset_id"], records[i]["group"]) for i in hit}
        kept = [r for i, r in enumerate(records)
                if (r["dataset_id"], r["group"]) not in bad_groups and i not in unreadable]
        self.stats["records_in"] += len(records)
        self.stats["image_hits"] += len(hit)
        self.stats["groups_dropped"] += len(bad_groups)
        self.stats["unreadable_dropped"] += len(unreadable)
        self.stats["records_dropped"] += len(records) - len(kept)
        return kept
# ---------------------------------------------------------------------------------------------------------------------


def _spec(**over):
    cv = {"shifts_px": [1, 2, 3], "centre_crop_px": 64, "long_t": 0.18, "near_exact": False, "provenance": "test"}
    cv.update(over)
    return {"id": "toy", "dedup": {"candidate_variants": cv}}


def _mhsma_spec():
    import yaml
    from data_engine.decontam.index import candidate_variants
    return candidate_variants(yaml.safe_load((REGISTRY / "mhsma_acrosome.yaml").read_text()))


def test_standard_path_reproduces_the_pre_variant_digest(tmp_path):
    recs, idx = _default_fixture(tmp_path / "img")
    hs, found, kept, stats = _default_outputs(Deduper(idx), recs)
    by_id = {r["id"]: i for i, r in enumerate(recs)}
    # the fixture exercises every branch of the standard path
    assert {by_id["hit"], by_id["inv"], by_id["bordered"]} <= found and by_id["crop"] not in found
    assert by_id["crop2"] not in found and hs[by_id["broken"]] is None and len(hs[by_id["bordered"]][4]) == 1
    assert kept == ["crop", "crop2", "clean_a", "clean_b"]
    assert stats == {"records_in": 9, "image_hits": 3, "groups_dropped": 3, "unreadable_dropped": 1, "records_dropped": 5}
    assert _digest(hs, found, kept, stats) == DEFAULT_DIGEST


def test_standard_path_equals_the_verbatim_pre_variant_deduper(tmp_path):
    recs, idx = _default_fixture(tmp_path / "img")
    new, old = Deduper(idx), _OldDeduper(idx)
    hn, ho = new._hashes(recs), old._hashes(recs)
    assert [h is None for h in hn] == [h is None for h in ho]
    for a, b in zip(hn, ho):
        if a is not None:
            assert a[:3] == b[:3] and bytes(a[3]) == bytes(b[3]) and len(a) == len(b) == 5
            assert [(v[0], v[1], v[2], bytes(v[3])) for v in a[4]] == [(v[0], v[1], v[2], bytes(v[3])) for v in b[4]]
    assert new.hits(recs, hn) == old.hits(recs, ho)
    kn, ko = new.filter(recs), old.filter(recs)
    assert kn == ko and all(a is b for a, b in zip(kn, ko)) and new.stats == old.stats
    explicit = Deduper(idx)
    assert explicit.filter(recs, candidate_variants=None) == ko and explicit.stats == old.stats    # None = standard


def _toy_build(tmp_path, deduper, entry_extra=None):
    from data_engine.build_shards import MixConfig, build_dataset
    from tests.test_build_shards import PLAIN, _entry, _make_imagefolder
    raw = tmp_path / "raw" / "toyset"
    if not raw.exists():
        _make_imagefolder(raw)
    entry = _entry({"split_from": "dir", "holdout_frac": 0.2}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    entry.update(entry_extra or {})
    cfg = MixConfig(per_class={"ungrounded_classification": 10}, max_repeats=3, metadata_frac=0.15, workers=1, shard_size=7)
    out = tmp_path / f"out_{len(list(tmp_path.glob('out_*')))}"
    m = build_dataset(entry, raw, out, cfg, deduper, PLAIN, reference_sets=["bench"])
    return raw, out, m


def _tree_bytes(out: Path) -> dict[str, bytes]:
    """Every file below out, keyed by its relative path; the out prefix inside shard text is normalised."""
    res = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and "work" not in p.relative_to(out).parts:
            b = p.read_bytes()
            res[p.relative_to(out).as_posix()] = b.replace(str(out).encode(), b"<OUT>") if p.suffix == ".jsonl" else b
    return res


def test_build_dataset_without_the_key_is_byte_identical_to_the_pre_variant_deduper(tmp_path):
    from tests.test_build_shards import _make_imagefolder
    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    hit = Image.open(raw / "train" / "class_a" / "class_a_3.png")
    idx = RefIndex.from_rows([("bench", "r0", v, p, d, lh) for v, p, d, lh in hash_image(hit, reference=True)])
    calls = []

    class Spy(Deduper):
        def filter(self, records, *args, **kw):
            calls.append((args, kw))
            return super().filter(records, *args, **kw)

    _, out_new, m_new = _toy_build(tmp_path, Spy(idx))
    _, out_old, m_old = _toy_build(tmp_path, _OldDeduper(idx))
    assert calls == [((), {})]                          # the standard call, exactly as before: filter(records)
    assert m_new == m_old and "dedup_candidate_variants" not in m_new and m_new["dedup"]["groups_dropped"] == 1
    a, b = _tree_bytes(out_new), _tree_bytes(out_old)
    assert a.keys() == b.keys() and a == b and any(k.endswith("manifest.json") for k in a)


def test_shift_offsets_recrop_and_centre_crop_geometry():
    from data_engine.decontam.hashing import centre_crop, recrop, shift_offsets
    offs = shift_offsets([1, 2, 3])
    assert len(offs) == len(set(offs)) == 48 and (0, 0) not in offs
    assert set(offs) == {(dx, dy) for dx in range(-3, 4) for dy in range(-3, 4)} - {(0, 0)}
    assert shift_offsets([2]) == [(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if max(abs(dx), abs(dy)) == 2]
    a = (np.arange(128 * 128, dtype=np.uint32).reshape(128, 128) % 251).astype(np.uint8)
    im = Image.fromarray(a)
    r = np.asarray(recrop(im, 2, -3))
    assert r.shape == a.shape and np.array_equal(r[3:, :-2], a[:-3, 2:])          # out[y, x] = a[y - 3, x + 2]
    assert np.array_equal(r[:3, :-2], np.repeat(a[:1, 2:], 3, axis=0))             # uncovered rows edge-replicated
    assert np.array_equal(r[3:, -2:], np.repeat(a[:-3, -1:], 2, axis=1))
    assert np.array_equal(np.asarray(centre_crop(im, 64)), a[32:96, 32:96])        # the form of MHSMA's x_64 crops
    assert np.array_equal(np.asarray(centre_crop(im, 64, 3, -1)), a[31:95, 35:99])
    assert centre_crop(im, 128) is None and centre_crop(im, 64, 40, 0) is None
    assert centre_crop(Image.fromarray(a[:60, :60]), 64) is None


def test_candidate_variant_images_names_and_pixels():
    from data_engine.decontam.hashing import candidate_variant_hashes, candidate_variant_images, shift_offsets
    a = (np.arange(128 * 128, dtype=np.uint32).reshape(128, 128) * 7 % 253).astype(np.uint8)
    vs = candidate_variant_images(Image.fromarray(a), [1, 2, 3], 64)
    names = [n for n, _ in vs]
    offs = shift_offsets([1, 2, 3])
    assert names == [f"recrop{dx:+d}{dy:+d}" for dx, dy in offs] + ["centre64"] + \
        [f"centre64{dx:+d}{dy:+d}" for dx, dy in offs]
    got = dict(vs)
    assert np.array_equal(np.asarray(got["centre64+1-2"].convert("L")), a[30:94, 33:97])
    assert np.array_equal(np.asarray(got["recrop-1+0"].convert("L"))[:, 1:], a[:, :-1])
    assert len(candidate_variant_images(Image.fromarray(a), [1], None)) == 8                 # no centre crop
    assert len(candidate_variant_images(Image.fromarray(a[:64, :64]), [1, 2], 64)) == 24     # too small to centre-crop
    hs = candidate_variant_hashes(Image.fromarray(a), [1], 64)
    assert [h[0] for h in hs] == [n for n, _ in candidate_variant_images(Image.fromarray(a), [1], 64)]
    assert all(h[3].dtype == np.uint8 and h[3].shape == (128,) for h in hs)


def test_candidate_variants_parser_and_registry_validation():
    from data_engine.decontam.index import LONG_T, CandidateVariants, candidate_variants
    from data_engine.registry.validate import validate_entry
    assert candidate_variants({"id": "x"}) is None
    assert candidate_variants(_spec()) == CandidateVariants((1, 2, 3), 64, 0.18, False)
    assert candidate_variants(_spec(centre_crop_px=None, near_exact=True)).centre_crop_px is None
    bad = [{"id": "x", "dedup": {}}, {"id": "x", "dedup": {"candidate_variants": {}, "other": 1}},
           _spec(shifts_px=[]), _spec(shifts_px=[1, 1]), _spec(shifts_px=[0, 1]), _spec(shifts_px=[1.5]),
           _spec(shifts_px=[17]), _spec(centre_crop_px=4), _spec(centre_crop_px=64.0), _spec(long_t=LONG_T + 0.01),
           _spec(long_t=0), _spec(long_t=True), _spec(near_exact="no"), _spec(provenance=" ")]
    extra = _spec()
    extra["dedup"]["candidate_variants"]["cap"] = 0.1
    bad.append(extra)
    for e in bad:
        with pytest.raises(ValueError):
            candidate_variants(e)
    import yaml
    good = yaml.safe_load((REGISTRY / "mhsma_acrosome.yaml").read_text())
    assert validate_entry(good, "mhsma_acrosome") == []
    broken = dict(good, dedup={"candidate_variants": dict(good["dedup"]["candidate_variants"], long_t=0.5)})
    assert any("long_t" in e for e in validate_entry(broken, "mhsma_acrosome"))


def test_registry_only_the_mhsma_entries_opt_in():
    import yaml
    from data_engine.decontam.index import candidate_variants
    entries = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(REGISTRY.glob("*.yaml"))}
    assert sorted(k for k, e in entries.items() if "dedup" in e) == sorted(MHSMA)     # a new opt-in needs its own calibration
    specs = {k: candidate_variants(entries[k]) for k in MHSMA}
    assert len(set(specs.values())) == 1
    s = specs["mhsma_acrosome"]
    assert s == candidate_variants(_spec(long_t=0.20)) and s.long_t == 0.2                # calibration 2026-11-28
    for k in MHSMA:
        assert entries[k]["dedup"] == entries["mhsma_acrosome"]["dedup"], k


def test_mhsma_training_holds_lifted_only_with_the_variants():
    """The four training holds of 2026-11-28 were lifted 2026-11-29, after the dedup with the variants ran for the four
    entries against every installed reference set (mhsma_acrosome notes): an mhsma_* entry may go without a training_hold
    only while it carries the variants, and its notes record the lift."""
    import yaml
    from data_engine.decontam.index import candidate_variants
    for k in MHSMA:
        e = yaml.safe_load((REGISTRY / f"{k}.yaml").read_text())
        assert "training_hold" not in e and candidate_variants(e) is not None, k
        assert "lifted 2026-11-29" in e["notes"], k


def _mhsma_like_fixture(root: Path):
    """Grey 128 px crops cut at (6, 6) from 140 px textures; references are copies the standard rule misses: a 3 px
    diagonal re-crop and a 3 px axial re-crop (real pixels), a centre 64 px crop and the centre crop of a (1, -2) re-crop."""
    root.mkdir(parents=True, exist_ok=True)
    refs, recs = [], []
    makers = {"diag3": lambda b: b.crop((9, 9, 137, 137)), "axial3": lambda b: b.crop((3, 6, 131, 134)),
              "centre": lambda b: b.crop((38, 38, 102, 102)), "centre_shift": lambda b: b.crop((39, 36, 103, 100))}
    for k, (name, make) in enumerate(makers.items()):
        big = _grey_texture(300 + k, 140)
        refs.append((name, make(big)))
        p = root / f"{name}.png"
        big.crop((6, 6, 134, 134)).save(p)
        recs.append({"dataset_id": "toy", "group": f"g_{name}", "image": str(p), "id": name})
    for k in range(3):                                   # crops whose copies are not referenced
        p = root / f"clean{k}.png"
        _grey_texture(400 + k, 140).crop((6, 6, 134, 134)).save(p)
        recs.append({"dataset_id": "toy", "group": f"g_clean{k}", "image": str(p), "id": f"clean{k}"})
    recs.append({"dataset_id": "toy", "group": "g_diag3", "image": str(root / "clean0.png"), "id": "diag3_sibling"})
    rows = [("bench", rid, v, p, d, lh) for rid, im in refs for v, p, d, lh in hash_image(im, reference=True)]
    return recs, RefIndex.from_rows(rows)


def test_variants_catch_recrops_and_centre_crops_the_standard_rule_misses(tmp_path):
    from data_engine.decontam.index import candidate_variants
    recs, idx = _mhsma_like_fixture(tmp_path / "img")
    std = Deduper(idx)
    assert [r["id"] for r in std.filter(recs)] == [r["id"] for r in recs]          # the standard rule misses them all
    dd = Deduper(idx)
    spec = candidate_variants(_spec(long_t=0.12))
    kept = dd.filter(recs, candidate_variants=spec)
    assert [r["id"] for r in kept] == ["clean0", "clean1", "clean2"]              # diag3_sibling goes with its group
    assert dd.stats["candidate_variant_image_hits"] == 4 and dd.stats["groups_dropped"] == 4
    assert dd.stats["records_dropped"] == 5
    by_id = {r["id"]: i for i, r in enumerate(recs)}
    assert dd.variant_hits(recs, spec) == {by_id[k] for k in ("diag3", "axial3", "centre", "centre_shift")}
    no_centre = candidate_variants(_spec(long_t=0.12, centre_crop_px=None))
    assert dd.variant_hits(recs, no_centre) == {by_id["diag3"], by_id["axial3"]}  # centre crops need the centre variants


def test_variant_hits_respect_the_cap_and_unreadable_files(tmp_path):
    from data_engine.decontam.index import candidate_variants
    recs, idx = _mhsma_like_fixture(tmp_path / "img")
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    recs.append({"dataset_id": "toy", "group": "g_broken", "image": str(broken), "id": "broken"})
    dd = Deduper(idx)
    hs = dd._variant_hashes(recs, candidate_variants(_spec()))
    assert hs[-1] is None and all(len(h) == 97 for h in hs[:-1])
    tiny = candidate_variants(_spec(long_t=0.001))                                   # admits a 1-bit distance at most
    by_id = {r["id"]: i for i, r in enumerate(recs)}
    # the cap is applied: the exact pixel copies of a variant (the two centre crops, distance 0) still match, the re-crops
    # with their real border pixels (distance > 1 / 1023) no longer do
    assert dd.variant_hits(recs, tiny, hs) == {by_id["centre"], by_id["centre_shift"]}
    kept = dd.filter(recs, candidate_variants=tiny)
    assert "broken" not in [r["id"] for r in kept] and dd.stats["unreadable_dropped"] == 1
    assert {"diag3", "axial3"} <= {r["id"] for r in kept}
    assert Deduper(RefIndex.from_rows([])).variant_hits(recs, tiny) == set()


def test_variant_hashes_process_pool_equals_serial(tmp_path):
    from data_engine.decontam.index import candidate_variants
    spec = candidate_variants(_spec(shifts_px=[1], centre_crop_px=None))
    recs = []
    for k in range(260):
        p = tmp_path / f"{k}.png"
        Image.fromarray(np.random.default_rng(k).integers(0, 255, (24, 24), dtype=np.uint8)).save(p)
        recs.append({"dataset_id": "toy", "group": str(k), "image": str(p)})
    idx = RefIndex.from_rows([])
    serial, pooled = Deduper(idx)._variant_hashes(recs, spec), Deduper(idx, workers=2)._variant_hashes(recs, spec)
    assert [[(v[0], v[1], v[2], bytes(v[3])) for v in h] for h in serial] == \
        [[(v[0], v[1], v[2], bytes(v[3])) for v in h] for h in pooled]


def test_build_dataset_and_msv_pass_the_entry_variants(tmp_path):
    import random

    import yaml
    from data_engine.msv.build_msv import BANK, build_dataset_items
    from tests.test_build_shards import _entry, _make_imagefolder
    calls = []

    class Spy(Deduper):
        def filter(self, records, *args, **kw):
            calls.append(kw)
            return super().filter(records, *args, **kw)

    raw = tmp_path / "raw" / "toyset"
    _make_imagefolder(raw)
    idx = RefIndex.from_rows([("bench", "r0", v, p, d, lh) for v, p, d, lh in hash_image(image(9), reference=True)])
    opt_in = _spec()
    _, out, m = _toy_build(tmp_path, Spy(idx), {"dedup": opt_in["dedup"]})
    want = {"candidate_variants": _mhsma_like_spec(opt_in)}
    assert calls == [want] and m["dedup_candidate_variants"] == {"shifts_px": [1, 2, 3], "centre_crop_px": 64,
                                                                 "long_t": 0.18, "near_exact": False}
    assert json.loads((out / "shards" / "toyset" / "manifest.json").read_text())["dedup_candidate_variants"]["long_t"] == 0.18
    calls.clear()
    entry = _entry({"split_from": "dir", "holdout_frac": 0.3}, [{"type": "ungrounded_classification"}],
                   ["class_a", "class_b", "class_c"])
    bank = yaml.safe_load(BANK.read_text())
    build_dataset_items(entry, raw, tmp_path / "msv", bank, random.Random(0), per_class=3, ref_dedup=Spy(idx))
    build_dataset_items(dict(entry, dedup=opt_in["dedup"]), raw, tmp_path / "msv2", bank, random.Random(0), per_class=3,
                        ref_dedup=Spy(idx))
    assert calls == [{}, want]


def _mhsma_like_spec(e):
    from data_engine.decontam.index import candidate_variants
    return candidate_variants(e)


@pytest.mark.skipif(not (Path("/home/prachh/work/mmbu/compact/mhsma_acrosome") / "records.jsonl").is_file(),
                    reason="MHSMA compact cache not on disk")
def test_real_mhsma_crops_under_the_registry_cap(tmp_path):
    """Training crops only (no reference set): with real pixels on both sides (candidate = a crop's central 122 px window,
    copies = 122 px windows 2-3 px away and the centre 64 px crop of a window 1 px away), lossless copies of 16 crops are
    matched under the registry cap and the standard rule alone misses most; no other crop of the sample is matched."""
    import random
    cache = Path("/home/prachh/work/mmbu/compact/mhsma_acrosome")
    recs = [json.loads(ln) for ln in (cache / "records.jsonl").read_text().splitlines()]
    groups = {}
    for r in recs:
        groups.setdefault(r["group"], r)
    sample = random.Random(7).sample(sorted(groups.values(), key=lambda r: r["index"]), 32)
    spec = _mhsma_spec()
    refs, cands = [], []
    for k, r in enumerate(sample):
        a = np.asarray(Image.open(cache / r["image"]).convert("L"))
        p = tmp_path / f"{k}.png"
        Image.fromarray(a[3:125, 3:125]).save(p)
        cands.append({"dataset_id": "mhsma", "group": r["group"], "image": str(p), "id": k})
        if k < 16:
            dx, dy = [(3, 0), (2, 2), (-3, 1), (1, -2)][k % 4]
            refs.append((f"w{k}", Image.fromarray(a[3 + dy:125 + dy, 3 + dx:125 + dx])))
            refs.append((f"c{k}", Image.fromarray(a[32 + 1:96 + 1, 32 - 1:96 - 1])))
    idx = RefIndex.from_rows([("bench", rid, v, p, d, lh) for rid, im in refs for v, p, d, lh in hash_image(im, reference=True)])
    dd = Deduper(idx)
    hit = dd.hits(cands) | dd.variant_hits(cands, spec)
    assert hit == set(range(16))
    assert len(Deduper(idx).hits(cands)) <= 8
