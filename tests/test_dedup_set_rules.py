"""Per-reference-set match rules (data_engine.decontam.index; build_reference_hashes.SET_MATCH_RULES).

msd01_test (user approval 2026-11-26) matches on the long hash alone at normalized distance <= 0.12 (both polarities);
every other reference set keeps the standard rule (near-exact pHash/dHash, or long hash <= 0.28 / >= 0.72)."""
import numpy as np
import pytest

from data_engine.decontam import build_reference_hashes as B
from data_engine.decontam.hashing import LONG_BITS
from data_engine.decontam.index import LONG_T, Deduper, RefIndex, set_rule

RULES = {"strict": {"long_t": 0.12, "near_exact": False}}


def _bits(rng):
    return rng.random(LONG_BITS) < 0.5


def _flip(bits, k, rng):
    out = bits.copy()
    idx = rng.choice(LONG_BITS, size=k, replace=False)
    out[idx] = ~out[idx]
    return out


def _row(name, rid, bits, ph=0, dh=0):
    return (name, rid, "raw", np.uint64(ph), np.uint64(dh), np.packbits(bits))


def _index(rows, rules=RULES):
    idx = RefIndex.from_rows(rows)
    idx.rules = rules
    return idx


def test_default_rules_msd01_test_only():
    assert set(B.SET_MATCH_RULES) <= set(B.TEST_SPLIT_SETS) | set(B.REFERENCE_SETS) | {B.DEV_SET, "*"}
    # msd01_test: long hash only at 0.12 (also on its dihedral rows; re-checked 2026-11-26)
    assert set_rule("msd01_test") == (0.12, False, 0.12, False)
    # every other set: the standard rule with the cutoff recalibrated for the dihedral rows (2026-11-26)
    assert set_rule("*") == (0.275, True, 0.275, True)
    for name in list(B.REFERENCE_SETS) + ["chestx_det_test", "nih_cxr14_test", B.DEV_SET]:
        assert set_rule(name) == (0.275, True, 0.275, True), name
    assert set_rule("anything", {}) == (LONG_T, True, LONG_T, True)       # no rules at all: the plain standard rule
    with pytest.raises(ValueError, match="stricter"):
        set_rule("x", {"x": {"long_t": 0.3}})


def test_strict_set_long_hash_only_at_its_cutoff():
    rng = np.random.default_rng(0)
    base = _bits(rng)
    # the same reference image in a standard set and in the strict set, interleaved with unrelated rows
    far64 = 0xFFFFFFFFFFFFFFFF                         # 64 bits from the candidates' 0: no near-exact hit anywhere
    rows = [_row("std", "s0", base, ph=far64, dh=far64), _row("strict", "t0", base, ph=far64, dh=far64),
            _row("std", "s1", _bits(rng), ph=far64, dh=far64), _row("strict", "t1", _bits(rng), ph=far64, dh=far64)]
    idx = _index(rows)
    lt, runs, standard = idx.row_rules()
    assert not standard and runs == [(0, 1), (2, 3)] and lt.tolist() == pytest.approx([LONG_T, 0.12, LONG_T, 0.12])
    cands = {
        "copy": _flip(base, 60, rng),                 # 0.059: both sets
        "edge": _flip(base, 122, rng),                # 0.119: both sets
        "over": _flip(base, 124, rng),                # 0.121: standard set only
        "mid": _flip(base, 200, rng),                 # 0.196: standard set only
        "inverted": _flip(~base, 50, rng),            # 1 - 0.049: both sets (intensity-inverted copy)
        "inv_mid": _flip(~base, 200, rng),            # 1 - 0.196: standard set only
        "far": _flip(base, 450, rng),                 # 0.44: neither
    }
    names = list(cands)
    ph = np.zeros(len(names), np.uint64)
    dh = np.zeros(len(names), np.uint64)
    m = idx.match(ph, dh, np.stack([np.packbits(cands[n]) for n in names]))
    got = {n: sorted(str(idx.ref_id[i]) for i in hits) for n, hits in zip(names, m)}
    assert got == {"copy": ["s0", "t0"], "edge": ["s0", "t0"], "over": ["s0"], "mid": ["s0"],
                   "inverted": ["s0", "t0"], "inv_mid": ["s0"], "far": []}


def test_strict_set_ignores_near_exact_64bit_collisions():
    rng = np.random.default_rng(1)
    ref = _bits(rng)
    rows = [_row("std", "s0", ref, ph=0xABCD, dh=0x1234), _row("strict", "t0", ref, ph=0xABCD, dh=0x1234)]
    idx = _index(rows)
    far = _flip(ref, 450, rng)                         # long hash far away, 64-bit hashes identical
    m = idx.match(np.array([0xABCD], np.uint64), np.array([0x1234], np.uint64), np.packbits(far)[None])
    assert [str(idx.ref_id[i]) for i in m[0]] == ["s0"]


def test_standard_index_unchanged_and_deduper_drops_whole_group(tmp_path):
    rng = np.random.default_rng(2)
    base = _bits(rng)
    idx = _index([_row("std", "s0", base, ph=2**64 - 1, dh=2**64 - 1)], rules={})
    assert idx.row_rules()[2]                          # all rows standard: the fast path
    assert idx.match(np.zeros(1, np.uint64), np.zeros(1, np.uint64), np.packbits(_flip(base, 200, rng))[None]) == [[0]]

    class FakeDeduper(Deduper):                        # candidate hashes injected, no image files needed
        def _hashes(self, records):
            return [("raw", 0, 0, np.packbits(r["bits"])) for r in records]

    strict = _index([_row("strict", "t0", base)])
    recs = [{"dataset_id": "d", "group": "case1", "image": "a", "bits": _flip(base, 200, rng)},     # 0.196: no hit
            {"dataset_id": "d", "group": "case2", "image": "b", "bits": _flip(base, 100, rng)},     # 0.098: hit
            {"dataset_id": "d", "group": "case2", "image": "c", "bits": _flip(base, 500, rng)}]     # same case: dropped
    dd = FakeDeduper(strict)
    kept = dd.filter(recs)
    assert [r["image"] for r in kept] == ["a"] and dd.stats["groups_dropped"] == 1 and dd.stats["image_hits"] == 1


def test_loaded_index_applies_default_rules(tmp_path):
    rng = np.random.default_rng(3)
    base = _bits(rng)
    RefIndex.from_rows([_row("msd01_test", "m0", base)]).save(tmp_path / "msd01_test.npz")
    RefIndex.from_rows([_row("gmai_test", "g0", base)]).save(tmp_path / "gmai_test.npz")
    idx = RefIndex.load([tmp_path / "gmai_test.npz", tmp_path / "msd01_test.npz"])
    mid = np.packbits(_flip(base, 200, rng))[None]
    assert [str(idx.ref_set[i]) for i in idx.match(np.zeros(1, np.uint64), np.zeros(1, np.uint64), mid)[0]] == ["gmai_test"]
    copy = np.packbits(_flip(base, 30, rng))[None]
    assert sorted(str(idx.ref_set[i]) for i in idx.match(np.zeros(1, np.uint64), np.zeros(1, np.uint64), copy)[0]) == \
        ["gmai_test", "msd01_test"]


def test_shared_signs_memory_map_gives_identical_matches(tmp_path, monkeypatch):
    """MMBU_REF_SIGNS_CACHE: the reference sign matrix is written once to a .npy and memory-mapped (shared by worker
    processes); matches are identical to the private matrix."""
    from data_engine.decontam import index as I
    rng = np.random.default_rng(5)
    rows = [_row("std", f"s{i}", _bits(rng), ph=2**64 - 1, dh=2**64 - 1) for i in range(50)]
    cands = np.stack([np.packbits(_flip(np.unpackbits(r[5])[:LONG_BITS].astype(bool), 60 * (i % 5), rng))
                      for i, r in enumerate(rows[:20])])
    z = np.zeros(len(cands), np.uint64)
    private = _index(rows, rules={}).match(z, z, cands)
    monkeypatch.setenv(I.SIGNS_CACHE_ENV, str(tmp_path / "signs"))
    monkeypatch.setattr(I, "SIGNS_CACHE_MIN_ROWS", 1)
    idx = _index(rows, rules={})
    assert idx.match(z, z, cands) == private
    assert isinstance(idx.signs_matrix(), np.memmap) and len(list((tmp_path / "signs").glob("signs_*.npy"))) == 1
    again = _index(rows, rules={})                             # a second process: reuses the same file
    assert again.match(z, z, cands) == private and not list((tmp_path / "signs").glob("*.lock"))
