"""Red Lesion Endoscopy: the Set 1-only member list (no Set 2 member can be listed), the ZipCrypto range fetch
(fetchers.zipcrypto_opener and the download hook fetch_config extract.zip_password), and the adapter on a synthetic
release (labels from the masks, mask cleaning, exact duplicates, frame-block groups merged over duplicates, the Set 2
guard decided before any file is listed)."""
import copy
import io
import json
import struct
import zipfile
import zlib
from collections import Counter

import pytest
import yaml

from data_engine import download as DL
from data_engine import fetchers as F
from data_engine.fetch_lists import red_lesion_endoscopy_members as members
from data_engine.registry.ledger import DATASETS

ENTRY = yaml.safe_load((DATASETS / "red_lesion_endoscopy.yaml").read_text())
PASSWORD = ENTRY["adapter_args"]["zip_password"]


# ---- a hand-written ZipCrypto archive (zipfile can decrypt, not encrypt) --------------------------------------------
def _crc_table() -> list[int]:
    out = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0xEDB88320 if c & 1 else c >> 1
        out.append(c)
    return out


CRC_TABLE = _crc_table()


class _Keys:
    """Traditional PKWARE encryption keys (APPNOTE 6.1)."""

    def __init__(self, pwd: bytes):
        self.k0, self.k1, self.k2 = 0x12345678, 0x23456789, 0x34567890
        for b in pwd:
            self.update(b)

    def update(self, b: int) -> None:
        self.k0 = (self.k0 >> 8) ^ CRC_TABLE[(self.k0 ^ b) & 0xFF]
        self.k1 = ((self.k1 + (self.k0 & 0xFF)) * 134775813 + 1) & 0xFFFFFFFF
        self.k2 = (self.k2 >> 8) ^ CRC_TABLE[(self.k2 ^ (self.k1 >> 24)) & 0xFF]

    def encrypt(self, data: bytes) -> bytes:
        out = bytearray()
        for p in data:
            t = (self.k2 | 2) & 0xFFFF
            out.append(p ^ (((t * (t ^ 1)) >> 8) & 0xFF))
            self.update(p)
        return bytes(out)


def zipcrypto_zip(members_: dict[str, bytes], pwd: bytes, deflate=()) -> bytes:
    """A zip whose every member carries traditional PKWARE encryption (flag bit 0), stored or deflated."""
    local, central = bytearray(), bytearray()
    for k, (name, data) in enumerate(members_.items()):
        crc, method = zlib.crc32(data), 8 if name in deflate else 0
        if method:
            co = zlib.compressobj(9, zlib.DEFLATED, -15)
            data_c = co.compress(data) + co.flush()
        else:
            data_c = data
        keys = _Keys(pwd)
        enc = keys.encrypt(bytes((k + i) % 256 for i in range(11)) + bytes([crc >> 24])) + keys.encrypt(data_c)
        fn, offset = name.encode(), len(local)
        local += struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 1, method, 0, 0x21, crc, len(enc), len(data), len(fn), 0)
        local += fn + enc
        central += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 1, method, 0, 0x21, crc, len(enc), len(data),
                               len(fn), 0, 0, 0, 0, 0, offset) + fn
    eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(members_), len(members_), len(central), len(local), 0)
    return bytes(local + central + eocd)


def _served(blob: bytes, reads: list):
    def fetch(a, b):
        reads.append((a, b))
        return blob[a:b + 1]
    return fetch


def _span(blob: bytes, name: str) -> tuple[int, int]:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        info = z.getinfo(name)
    start = info.header_offset
    return start, start + 30 + len(info.filename.encode()) + info.compress_size


ZMEMBERS = {"Set 1/A/Set1_1.png": bytes(range(256)) * 40, "Set 2/Set2_1.png": b"T" * 9000,
            "Set 1/B/Set1_1.png": b"\x00" * 5000 + b"\xff" * 300, "Set 1/A/Set1_2.png": b"frame two " * 700}
WANT = ["Set 1/A/Set1_1.png", "Set 1/B/Set1_1.png", "/Set 1/A/Set1_2.png"]


@pytest.mark.parametrize("prime", [0, 1 << 20])
def test_zipcrypto_opener_decrypts_only_listed_members(tmp_path, prime):
    blob = zipcrypto_zip(ZMEMBERS, PASSWORD.encode(), deflate={"Set 1/B/Set1_1.png", "Set 1/A/Set1_2.png"})
    with zipfile.ZipFile(io.BytesIO(blob)) as z:                       # the helper writes real ZipCrypto members
        assert all(i.flag_bits & 1 for i in z.infolist())
        assert z.read("Set 2/Set2_1.png", pwd=PASSWORD.encode()) == ZMEMBERS["Set 2/Set2_1.png"]
    reads = []
    out = F.remote_zip_members("https://rdm.example.org/dataset.zip", WANT, tmp_path / "raw", tmp_path / "state.json",
                               fetch=_served(blob, reads), size=len(blob), workers=1, prime_bytes=prime,
                               opener=F.zipcrypto_opener(PASSWORD))
    assert (out["selected"], out["fetched"], out["deferred"]) == (3, 3, 0)
    for n in WANT:
        assert (tmp_path / "raw" / n.lstrip("/")).read_bytes() == ZMEMBERS[n.lstrip("/")]
    assert not (tmp_path / "raw" / "Set 2").exists()
    lo, hi = _span(blob, "Set 2/Set2_1.png")                           # no byte of the Set 2 member was requested
    assert not any(a < hi and b >= lo for a, b in reads)


def test_zipcrypto_wrong_or_missing_password_writes_nothing(tmp_path):
    blob = zipcrypto_zip(ZMEMBERS, PASSWORD.encode())
    with pytest.raises(RuntimeError, match="Bad password"):
        F.remote_zip_members("https://rdm.example.org/dataset.zip", WANT[:1], tmp_path / "raw", tmp_path / "s.json",
                             fetch=_served(blob, []), size=len(blob), workers=1, opener=F.zipcrypto_opener("wrong"))
    with pytest.raises(RuntimeError, match="password required"):        # default opener unchanged: no password
        F.remote_zip_members("https://rdm.example.org/dataset.zip", WANT[:1], tmp_path / "raw", tmp_path / "s.json",
                             fetch=_served(blob, []), size=len(blob), workers=1)
    assert not [p for p in (tmp_path / "raw").rglob("*") if p.is_file()] and not (tmp_path / "s.json").exists()


def test_download_hook_passes_the_zip_password(tmp_path, monkeypatch):
    from data_engine.registry.ledger import row_for
    from tests.test_registry import GOOD
    e = copy.deepcopy(GOOD)
    e["source"]["download"] = [{"method": "http", "ref": "https://example.org/dataset.zip", "size_gb": 0.5}]
    lst = tmp_path / "members.json"
    lst.write_text(json.dumps({"members": ["Set 1/A/Set1_1.png"]}))
    cfg = {"include_from": str(lst), "range_members": True, "range_workers": 1, "zip_password": PASSWORD}
    monkeypatch.setattr(DL, "_extract_cfg", lambda group: cfg)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    monkeypatch.setattr(DL, "fetch_http", lambda *a: pytest.fail("the archive must never be downloaded"))
    blob = zipcrypto_zip(ZMEMBERS, PASSWORD.encode())
    calls = []

    def fake(url, names, dest, state, budget, max_bytes, workers, opener=None):
        with opener(io.BytesIO(blob)) as z:                            # the opener the hook built decrypts
            calls.append((url, sorted(names), workers, z.read("Set 1/A/Set1_1.png")))
        return {"ref": url, "members_listed": len(names), "selected": 1, "fetched": 1, "already": 0, "deferred": 0,
                "bytes": 10}
    monkeypatch.setattr(F, "remote_zip_members", fake)
    r = row_for(e)
    r.update(status="approved", approved_by="human", approved_date="2026-11-26")
    log = DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert calls == [("https://example.org/dataset.zip", ["Set 1/A/Set1_1.png"], 1, ZMEMBERS["Set 1/A/Set1_1.png"])]
    assert log["files"][0]["fetched"] == 1 and not log["flags"] and not log["human_actions"]
    del cfg["zip_password"]                                            # without the key no opener is passed at all
    seen = []
    monkeypatch.setattr(F, "remote_zip_members", lambda url, names, dest, state, budget, max_bytes, workers:
                        seen.append(url) or {"ref": url, "members_listed": 1, "selected": 1, "fetched": 1,
                                             "already": 0, "deferred": 0, "bytes": 1})
    (tmp_path / "raw" / e["id"] / "_downloads" / "dataset.zip.done").unlink()
    DL.download_dataset(e["id"], tmp_path / "raw", {e["id"]: r}, {e["id"]: e})
    assert seen == ["https://example.org/dataset.zip"]


# ---- member list ----------------------------------------------------------------------------------------------------
def _ext(n: int) -> str:
    return "png" if n <= 2108 else "jpg" if n <= 2827 else "bmp"


def _names(n1=3295, n2=600, extra=(), drop=()):
    out = ["Set 1/", "Set 1/A/", "Set 1/B/", "Set 2/"]
    out += [f"Set 1/{s}/Set1_{n}.{_ext(n)}" for s in ("A", "B") for n in range(1, n1 + 1)]
    out += [f"Set 2/Set2_{n}.png" for n in range(1, n2 + 1)]
    return [n for n in out if n not in set(drop)] + list(extra)


def test_select_keeps_set1_only():
    keep, counts = members.select(_names())
    assert len(keep) == 6590 and all(n.startswith("Set 1/") for n in keep)
    assert counts["set2_frames_never_listed"] == 600 and counts["set1_masks_bmp"] == 468
    assert counts["set1_frames_png"] == 2108 and counts["set1_frames_jpg"] == 719
    assert members.block_of(2108) == "png" and members.block_of(2109) == "jpg" and members.block_of(2828) == "bmp"
    assert members.FORMAT_BLOCKS == {k: tuple(v) for k, v in ENTRY["adapter_args"]["format_blocks"].items()}


@pytest.mark.parametrize("kw", [
    {"extra": ["Set 1/C/Set1_1.png"]},                               # unexpected folder
    {"extra": ["Set 2/Set2_1_mask.png"]},                            # unexpected Set 2 name
    {"extra": ["Set 1/A/Set1_3296.bmp"]},                            # beyond the frame range
    {"drop": ["Set 1/A/Set1_2109.jpg"], "extra": ["Set 1/A/Set1_2109.png"]},   # wrong extension for its block
    {"drop": ["Set 1/B/Set1_17.png"]},                               # a frame without its mask
    {"drop": ["Set 2/Set2_600.png"]},                                # Set 2 count drift
])
def test_select_rejects_layout_drift(kw):
    with pytest.raises(ValueError):
        members.select(_names(**kw))


def test_committed_member_list_and_fetch_config():
    from data_engine.download import _extract_cfg, include_names
    cfg = _extract_cfg("red_lesion_endoscopy")
    names = include_names(cfg)
    data = json.loads(members.OUT.read_text())
    assert data["n_members"] == len(names) == 6590 and data["archive_bytes"] == ENTRY["source"]["download"][0]["bytes"]
    assert data["archive_files"] == 7190 and data["encryption"]["zipcrypto_flag_files"] == 7190
    assert all(members.SET1.match(n) for n in names) and not any(n.startswith("Set 2") for n in names)
    assert cfg["range_members"] is True and cfg["include_from"] == "fetch_lists/red_lesion_endoscopy_members.json"
    assert cfg["zip_password"] == PASSWORD and "manual_reviewed" not in cfg      # server-fetched, not a manual drop
    assert members.excluded("Set 2/Set2_1.png", cfg["exclude"]) and not [n for n in names
                                                                         if members.excluded(n, cfg["exclude"])]
    assert data["source"] == ENTRY["source"]["download"][0]["ref"]




# ---- adapter on a synthetic release ---------------------------------------------------------------------------------
from pathlib import Path                                          # noqa: E402

import numpy as np                                                # noqa: E402
from PIL import Image                                             # noqa: E402

from data_engine.adapters.core import AdapterError, iter_dataset  # noqa: E402
from data_engine.adapters.custom import red_lesion_endoscopy as m  # noqa: E402

SMALL = {"format_blocks": {"png": [1, 6], "jpg": [7, 8], "bmp": [9, 10]}, "block_size": 2, "expected_frames": 10,
         "min_area": 10, "near_dup_max_dist": 0.10, "near_dup_max_mad": 3.0, "near_dup_thumb": 64}


def _frame(path: Path, seed: int, base: np.ndarray | None = None) -> np.ndarray:
    """A random RGB frame, or `base` itself (e.g. re-encoded); the format follows the suffix (JPEG at q100, 4:4:4)."""
    a = np.random.default_rng(seed).integers(0, 256, (48, 64, 3), dtype=np.uint8) if base is None else base
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, **({"quality": 100, "subsampling": 0} if path.suffix == ".jpg" else {}))
    return a


def _mask(path: Path, rects=(), specks=(), mode: str = "L") -> None:
    a = np.zeros((48, 64), dtype=np.uint8)
    for x0, y0, x1, y1 in rects:
        a[y0:y1, x0:x1] = 255
    for x, y in specks:
        a[y, x] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(a)
    (im.convert("1") if mode == "1" else im).save(path, **({"quality": 75} if path.suffix == ".jpg" else {}))


def make_raw(tmp: Path) -> Path:
    """Blocks of 2 frames: png_0 = {1, 2}, png_1 = {3, 4}, png_2 = {5, 6}, jpg_3 = {7, 8}, bmp_4 = {9, 10}."""
    raw = tmp / "raw"
    A, B = raw / "Set 1" / "A", raw / "Set 1" / "B"
    _frame(A / "Set1_1.png", 1)
    _mask(B / "Set1_1.png", rects=[(5, 5, 25, 20), (40, 30, 46, 36)], specks=[(60, 2)])   # 2 lesions + a speck
    _frame(A / "Set1_2.png", 2)
    _mask(B / "Set1_2.png", specks=[(10, 10), (11, 10)])                                 # specks only: no lesion
    f3 = _frame(A / "Set1_3.png", 3)
    _mask(B / "Set1_3.png")
    _frame(A / "Set1_4.png", 4)
    _mask(B / "Set1_4.png")
    (A / "Set1_5.png").write_bytes((A / "Set1_1.png").read_bytes())                      # exact copy of frame 1
    _mask(B / "Set1_5.png", rects=[(5, 5, 25, 20), (40, 30, 46, 36)])                     # same mask once cleaned
    f6 = _frame(A / "Set1_6.png", 6)
    _mask(B / "Set1_6.png", rects=[(0, 0, 10, 10)])
    _frame(A / "Set1_7.jpg", 7, base=f6)                                                 # frame 6 re-exported
    _mask(B / "Set1_7.jpg", rects=[(16, 8, 40, 32)])                                     # JPEG mask
    _frame(A / "Set1_8.jpg", 8, base=(f3 * 0.5 + 60).astype(np.uint8))                   # hash lookalike of 3
    _mask(B / "Set1_8.jpg")
    _frame(A / "Set1_9.bmp", 9)
    _mask(B / "Set1_9.bmp", rects=[(30, 20, 50, 40)], mode="1")                          # 1-bit BMP mask
    (A / "Set1_10.bmp").write_bytes((A / "Set1_9.bmp").read_bytes())                     # copy of 9, other mask
    _mask(B / "Set1_10.bmp", mode="1")
    return raw


def _entry(**args) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"].update({**SMALL, **args})
    return e


def _run(raw: Path, entry: dict | None = None):
    st = Counter()
    recs = list(iter_dataset(entry or _entry(), raw, raw.parent / "work", st, source="raw"))
    return {r["frame"]: r for r in recs}, st


def test_records_labels_masks_and_boxes(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert sorted(by) == [1, 2, 3, 4, 6, 7, 8]                     # 5 = copy of 1; 9 and 10 copies with other masks
    r1 = by[1]
    assert r1["labels"] == ["Lesion"] and r1["mask_labels"] == ["Lesion"] and r1["mask_values"] == {"1": "Lesion"}
    assert r1["boxes"] == [[5.0, 5.0, 20.0, 15.0], [40.0, 30.0, 6.0, 6.0]] and r1["box_labels"] == ["Lesion"] * 2
    lm = np.asarray(Image.open(r1["mask"]))
    assert lm.shape == (48, 64) and set(np.unique(lm)) == {0, 1} and lm[2, 60] == 0      # the speck is erased
    assert Path(r1["mask"]).parent.name == "masks_t128_a10"
    assert by[2]["labels"] == ["No lesion"] and not by[2]["boxes"] and by[2]["mask"] is None
    assert by[7]["labels"] == ["Lesion"] and by[7]["boxes"] == [[16.0, 8.0, 24.0, 24.0]]   # JPEG mask thresholded
    assert by[8]["labels"] == ["No lesion"] and {r["official_split"] for r in by.values()} == {"train"}
    assert all(r["size"] == [64, 48] for r in by.values())
    assert st["skip:duplicate_frame"] == 1 and st["skip:duplicate_mask_conflict"] == 2 and st["duplicate_frame_sets"] == 2
    assert st["frames:png:64x48"] == 5 and not st.get("invalid_records")


def test_groups_merge_blocks_over_duplicates_and_near_identical_frames(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw)
    assert by[1]["block"] == "png_0" and by[7]["block"] == "jpg_3"
    merged = "png_0+png_2+jpg_3"                 # 1 = 5 (byte-identical), 6 ~ 7 (re-exported: near-identical)
    assert {by[k]["group"] for k in (1, 2, 6, 7, 8)} == {merged} and len({by[k]["split"] for k in (1, 2, 6, 7, 8)}) == 1
    assert by[3]["group"] == by[4]["group"] == "png_1"            # 8 hashes like 3 but its pixels differ: no link
    assert (st["groups"], st["merged_groups"], st["frames_in_merged_groups"]) == (2, 1, 5)
    assert (st["near_identical_pairs"], st["near_identical_pairs_across_blocks"]) == (3, 2)   # 1/5, 6/7, 9/10
    pairs = json.loads((raw / "_derived" / "near_identical_pairs.json").read_text())["pairs"]
    assert {(a, b) for a, b, _, _ in pairs} == {("Set 1/A/Set1_1.png", "Set 1/A/Set1_5.png"),
                                               ("Set 1/A/Set1_6.png", "Set 1/A/Set1_7.jpg"),
                                               ("Set 1/A/Set1_10.bmp", "Set 1/A/Set1_9.bmp")}
    by2, _ = _run(raw)                                             # cached pairs and masks: same output
    assert {k: (r["group"], r["split"], r["labels"]) for k, r in by2.items()} == \
        {k: (r["group"], r["split"], r["labels"]) for k, r in by.items()}


def test_exact_duplicates_only_without_near_dup_setting(tmp_path):
    raw = make_raw(tmp_path)
    by, st = _run(raw, _entry(near_dup_max_mad=None))
    assert by[1]["group"] == by[6]["group"] == "png_0+png_2" and by[7]["group"] == "jpg_3"
    assert st["near_identical_pairs"] == 0 and not (raw / "_derived" / "near_identical_pairs.json").exists()


def test_merge_blocks_unit():
    block_of = {"a": "png_0", "b": "png_1", "c": "jpg_42", "d": "bmp_56", "e": "png_42"}
    got = m.merge_blocks(block_of, [("a", "c"), ("e", "b"), ("d", "d")])
    assert got == {"png_0": "png_0+jpg_42", "jpg_42": "png_0+jpg_42", "png_1": "png_1+png_42",
                   "png_42": "png_1+png_42", "bmp_56": "bmp_56"}
    assert m.block_name(2108, "png", 50) == "png_42" and m.block_name(2109, "jpg", 50) == "jpg_42"
    assert sorted(["bmp_56", "png_42", "jpg_42", "png_7"], key=m.block_key) == ["png_7", "png_42", "jpg_42", "bmp_56"]


def test_set2_on_disk_raises_before_anything_is_listed(tmp_path):
    raw = tmp_path / "raw"
    (raw / "Set 2").mkdir(parents=True)                            # not even Set 1 exists: the check comes first
    with pytest.raises(AdapterError, match="official test folder"):
        _run(raw)


@pytest.mark.parametrize("damage", ["extra", "part", "no_mask", "wrong_ext"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    A, B = raw / "Set 1" / "A", raw / "Set 1" / "B"
    if damage == "extra":
        (A / "Thumbs.db").write_bytes(b"x")
    elif damage == "part":
        (B / "Set1_4.png").rename(B / "Set1_4.png.part")          # an interrupted fetch
    elif damage == "no_mask":
        (B / "Set1_3.png").unlink()
    else:
        (A / "Set1_8.jpg").rename(A / "Set1_8.png")
        (B / "Set1_8.jpg").rename(B / "Set1_8.png")
    with pytest.raises(AdapterError):
        _run(raw)


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry()
    e["split"]["use"] = ["val"]
    by, st = _run(tmp_path / "missing_raw", e)                    # the raw dir is never listed
    assert not by and st["skipped_split:train"] == 1


def test_registry_entry():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["split"]["use"] == ["train"]
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values()) == {"Lesion", "No lesion"}
    assert a["expected_frames"] == members.N_SET1 and a["block_size"] == 50 and a["never_open"] == ["Set 2/"]
    assert a["min_area"] >= 1 and 0 < a["near_dup_max_dist"] < 0.5 and a["near_dup_max_mad"] > 0
    assert {t["type"] for t in ENTRY["tasks"]} == {"grounded_mask", "detection", "grounded_box",
                                                   "ungrounded_classification"}
    assert not a["status"].startswith("PROPOSED") and "read_in_place" not in a
