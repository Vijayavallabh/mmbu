"""EMPIAR-11464 (registry empiar_11464): the MRC header checks, the section byte ranges, the range-request slice fetcher
(data_engine/fetch_lists/empiar_11464_slices.py: the ledger gate before every request, exact ranges, resume, the HEAD
checks and the log line) and the adapter (data_engine/adapters/custom/empiar_11464.py: the cell content map, the view
plan with one section per grid position, the windowing, one group and no holdout), on a synthetic int16 stack; plus
the registry entry and its ledger row."""
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import empiar_11464 as m
from data_engine.fetch_lists import empiar_11464_slices as fs
from data_engine.guard import ComplianceError

NX, NY, NZ = 640, 480, 6
STEM = "SYNTH_stack"
URL = "https://ftp.ebi.ac.uk/empiar/world_availability/11464/data/SYNTH_stack.mrc"


def header(nx=NX, ny=NY, nz=NZ, mode=1, nsymbt=0, stamp=b"\x44\x44\x00\x00", tag=b"MAP ") -> bytes:
    h = bytearray(1024)
    struct.pack_into("<4i", h, 0, nx, ny, nz, mode)
    struct.pack_into("<3i", h, 28, nx, ny, nz)
    struct.pack_into("<3f", h, 40, nx * 50.0, ny * 50.0, nz * 1000.0)
    struct.pack_into("<3i", h, 64, 1, 2, 3)
    struct.pack_into("<3f", h, 76, -100.0, 5000.0, 2000.0)
    struct.pack_into("<i", h, 92, nsymbt)
    h[208:212], h[212:216] = tag, stamp
    struct.pack_into("<i", h, 220, 1)
    h[224:224 + 15] = b"synthetic stack"
    return bytes(h)


CELL_BOX = (288, 192, 256, 224)                 # x, y, w, h: block-aligned for pool 4 x block 8 = 32 px blocks
BAND_ROWS = (64, 128)


def section(z: int, cells: bool = True) -> np.ndarray:
    """A light, noisy resin field with a darker textured 'cell' rectangle and a smooth dark 'plastic' band."""
    rng = np.random.default_rng(z)
    a = rng.normal(3000, 150, (NY, NX))
    y0, y1 = BAND_ROWS
    a[y0:y1, :] = 1800 + rng.normal(0, 20, (y1 - y0, NX))                  # smooth dark band: dark, not textured
    if cells:
        x, y, w, h = CELL_BOX
        yy, xx = np.mgrid[0:h, 0:w]
        a[y:y + h, x:x + w] = 1500 + 900 * ((yy // 6 + xx // 6) % 2) + rng.normal(0, 150, (h, w))
    return a.astype("<i2")


def stack_bytes() -> bytes:
    return header() + b"".join(section(z).tobytes() for z in range(NZ))


def adapter_args(**kw) -> dict:
    a = {"volume_stem": STEM, "volume_shape": [NX, NY, NZ], "mode": 1, "slices": {"start": 1, "step": 2},
         "window_percentiles": [0.5, 99.5], "content": {"pool": 4, "block": 8, "k_mad": 6.0}, "max_side": 300,
         "views": [{"kind": "overview", "slices": [3], "min_cell_frac": 0.02},
                   {"kind": "tile", "size": 256, "step": 128, "min_cell_frac": 0.2, "offset": 0}],
         "group_from": f"re:(?P<g>{STEM})", "holdout_frac": 0}
    a.update(kw)
    return a


def entry(**kw) -> dict:
    return {"id": "empiar_11464", "adapter": "custom", "adapter_args": adapter_args(**kw),
            "source": {"download": [{"method": "http", "ref": URL, "bytes": len(stack_bytes())}]},
            "split": {"official": "none", "use": ["train"]},
            "labels": [{"field": "specimen", "native": "Leishmania haptomonad-like cells attached to plastic"}]}


def make_raw(tmp: Path, zs=(1, 3, 5)) -> Path:
    raw = tmp / "raw"
    (raw / "slices").mkdir(parents=True)
    (raw / "slices" / "header.bin").write_bytes(header())
    for z in zs:
        section(z).tofile(raw / "slices" / m.slice_name(STEM, z))
    return raw


# ---- header, ranges, plan -------------------------------------------------------------------------------------------
def test_header_checks():
    h = m.parse_header(header())
    assert (h["nx"], h["ny"], h["nz"], h["mode"], h["nsymbt"]) == (NX, NY, NZ, 1, 0)
    assert h["labels"] == ["synthetic stack"] and h["mxyz"] == [NX, NY, NZ]
    m.check_header(h, adapter_args(), 1024 + NX * NY * NZ * 2)
    for bad in (header(tag=b"XXXX"), header(stamp=b"\x11\x11\x00\x00"), header()[:512]):
        with pytest.raises(ValueError):
            m.parse_header(bad)
    for hdr, size in ((header(nz=7), None), (header(nsymbt=80), None), (header(mode=2), None),
                      (header(), 1024 + NX * NY * NZ * 2 + 1)):
        with pytest.raises(ValueError):
            m.check_header(m.parse_header(hdr), adapter_args(), size)


def test_selected_slices_and_byte_ranges():
    assert m.selected_slices({"slices": {"start": 6, "step": 12}}, 252) == list(range(6, 252, 12))
    assert len(m.selected_slices({"slices": {"start": 6, "step": 12}}, 252)) == 21
    assert m.selected_slices({"slices": {"z": [5, 1, 5]}}, 6) == [1, 5]
    with pytest.raises(ValueError):
        m.selected_slices({"slices": {"z": [6]}}, 6)
    h = {"nx": 9980, "ny": 7180, "nz": 252}
    assert fs.slice_range(h, 0) == (1024, 1024 + 143_312_800 - 1)
    assert fs.slice_range(h, 251)[1] == 36_114_826_624 - 1                 # the registered file size, last byte
    with pytest.raises(ValueError):
        fs.slice_range(h, 252)
    with pytest.raises(ValueError):
        m.volume_stem({"volume_stem": "../x"})


def test_plan_views_one_section_per_position():
    zs = [1, 3, 5]
    plan = m.plan_views(adapter_args(), zs, NX, NY)
    tiles = [(z, t) for z, items in plan.items() for t in items if t[0].startswith("t256")]
    assert len(tiles) == 4 * 3                                             # x 0,128,256,384; y 0,112,224
    assert len({t[1][:2] for _, t in tiles}) == len(tiles)                 # no xy position repeats through z
    assert Counter(z for z, _ in tiles) == {1: 4, 3: 4, 5: 4}              # round-robin over the sections
    assert [t[0] for t in plan[3] if t[1] is None] == ["overview"]
    with pytest.raises(AdapterError):
        m.plan_views(adapter_args(views=[{"kind": "overview", "slices": [2], "min_cell_frac": 0}]), zs, NX, NY)
    with pytest.raises(AdapterError):
        m.plan_views(adapter_args(views=[{"kind": "ring", "min_cell_frac": 0}]), zs, NX, NY)


def test_cell_blocks_find_textured_dark_cells_not_the_smooth_band():
    unit = 32                                                              # pool 4 x block 8
    x, y, w, h = CELL_BOX
    cell_rows, cell_cols = slice(y // unit, (y + h) // unit), slice(x // unit, (x + w) // unit)
    cells = m.cell_blocks(section(1), pool=4, block=8, k_mad=6.0)
    assert cells.shape == (NY // unit, NX // unit)
    assert cells[cell_rows, cell_cols].mean() > 0.9                        # the cell rectangle
    assert cells.sum() == cells[cell_rows, cell_cols].sum()                # nothing in the resin or the band
    assert not cells[BAND_ROWS[0] // unit:BAND_ROWS[1] // unit, :].any()   # smooth dark band: not textured
    assert m.cell_fraction(cells, CELL_BOX, unit) > 0.9
    assert m.cell_fraction(cells, (0, 416, 256, 64), unit) == 0.0
    assert 0.0 < m.cell_fraction(cells, (x - 128, y, 256, 256), unit) < 0.6   # a tile half on the cells
    assert m.cell_fraction(cells, None, unit) == pytest.approx(cells.mean())
    assert not m.cell_blocks(section(1, cells=False), pool=4, block=8, k_mad=6.0).any()


# ---- adapter --------------------------------------------------------------------------------------------------------
def test_records_one_group_all_train_and_views(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", stats, source="raw"))
    assert recs and {r["split"] for r in recs} == {"train"} and {r["group"] for r in recs} == {STEM}
    assert {r["official_split"] for r in recs} == {"train"}
    assert {tuple(r["labels"]) for r in recs} == {("Leishmania haptomonad-like cells attached to plastic",)}
    over = [r for r in recs if r["relpath"].endswith("#overview")]
    assert len(over) == 1 and over[0]["size"] == [300, 225] and Image.open(over[0]["image"]).size == (300, 225)
    tiles = [r for r in recs if "#t256_" in r["relpath"]]
    assert 0 < len(tiles) < 12 and stats["skip:few_cells:t256"] == 12 - len(tiles)
    cx, cy, cw, ch = CELL_BOX
    for r in tiles:                                                        # every kept tile overlaps the cell rectangle
        x, y = (int(v[1:]) for v in r["relpath"].split("#t256_")[1].split("_"))
        assert x + 256 > cx and x < cx + cw and y + 256 > cy and y < cy + ch
        im = Image.open(r["image"])
        assert im.mode == "L" and im.size == (256, 256) and r["size"] == [256, 256]
    z, x, y = int(tiles[0]["relpath"].split("_z")[1][:3]), *(int(v[1:]) for v in
                                                              tiles[0]["relpath"].split("#t256_")[1].split("_"))
    lo, hi = m.window_params(section(z), 0.5, 99.5)
    want = m.to_u8(section(z)[y:y + 256, x:x + 256], lo, hi)
    assert np.array_equal(np.asarray(Image.open(tiles[0]["image"])), want)  # PNG: the windowed section, lossless
    again = list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))
    assert [r["relpath"] for r in again] == [r["relpath"] for r in recs]


def test_missing_section_is_counted_and_header_guard(tmp_path):
    raw = make_raw(tmp_path, zs=(1, 3))
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "w", stats, source="raw"))
    assert stats["skip:section_missing"] == 1 and all("_z005" not in r["relpath"] for r in recs)
    (raw / "slices" / "header.bin").write_bytes(header(nz=8))
    with pytest.raises(ValueError, match="registry"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))
    (raw / "slices" / "header.bin").write_bytes(header())
    (raw / "slices" / m.slice_name(STEM, 3)).write_bytes(b"\x00" * 10)
    with pytest.raises(AdapterError, match="bytes"):
        list(iter_dataset(entry(), raw, tmp_path / "w", Counter(), source="raw"))


# ---- fetcher --------------------------------------------------------------------------------------------------------
class FakeRemote:
    def __init__(self, data: bytes, events: list, etags=("e1",)):
        self.data, self.events, self.etags, self.heads = data, events, list(etags), 0

    def fetch(self, start: int, end: int) -> bytes:
        self.events.append(("get", start, end))
        return self.data[start:end + 1]

    def head(self, url: str) -> dict:
        assert url == URL
        etag = self.etags[min(self.heads, len(self.etags) - 1)]
        self.heads += 1
        return {"bytes": len(self.data), "etag": etag, "last_modified": "Fri, 17 Mar 2023 10:00:00 GMT"}


def gate(events, refuse=False):
    def g():
        events.append(("gate",))
        if refuse:
            raise ComplianceError("refused")
    return g


def test_fetch_gates_every_request_reads_exact_ranges_and_resumes(tmp_path):
    data = stack_bytes()
    raw = tmp_path / "raw"
    events = []
    remote = FakeRemote(data, events)
    s = NX * NY * 2
    (raw / "slices").mkdir(parents=True)
    part = raw / "slices" / (m.slice_name(STEM, 3) + ".part")
    part.write_bytes(data[1024 + 3 * s:1024 + 3 * s + 3 * 65536 + 100])     # an interrupted earlier run
    line = fs.fetch_slices(entry(), raw, workers=1, fetch=remote.fetch, http_head=remote.head, gate=gate(events),
                           chunk=65536)
    for z in (1, 3, 5):
        got = (raw / "slices" / m.slice_name(STEM, z)).read_bytes()
        assert got == data[1024 + z * s:1024 + (z + 1) * s]
    assert (raw / "slices" / "header.bin").read_bytes() == data[:1024] and not part.exists()
    for i, ev in enumerate(events):                                        # every request right after a gate call
        if ev[0] == "get":
            assert events[i - 1] == ("gate",)
    gets = [ev[1:] for ev in events if ev[0] == "get"]
    assert gets[0] == (0, 1023) and all(b - a + 1 <= 65536 for a, b in gets[1:])
    in_z3 = sorted(a for a, b in gets if 1024 + 3 * s <= a < 1024 + 4 * s)
    assert in_z3[0] == 1024 + 3 * s + 3 * 65536                            # resumed at the last whole chunk
    assert line["slices_planned"] == line["slices_on_disk"] == 3 and line["flags"] == [] and line["deferred"] == []
    assert [f["status"] for f in line["files"]] == ["ok", "ok", "ok"] and line["files"][1]["resumed_from"] == 3 * 65536
    logged = json.loads((raw / "download_log.jsonl").read_text().splitlines()[-1])
    assert logged["event"] == "range_slices" and [f["slice"] for f in logged["files"]] == [1, 3, 5]
    n = len(events)
    fs.fetch_slices(entry(), raw, fetch=remote.fetch, http_head=remote.head, gate=gate(events), chunk=65536)
    assert [ev for ev in events[n:] if ev[0] == "get"] == [("get", 0, 1023)]   # finished sections: header only


def test_fetch_refusals_and_changed_object(tmp_path):
    data = stack_bytes()
    events = []
    with pytest.raises(ComplianceError):                                  # refused gate: nothing requested
        fs.fetch_slices(entry(), tmp_path / "r1", fetch=FakeRemote(data, events).fetch,
                        http_head=FakeRemote(data, events).head, gate=gate(events, refuse=True))
    assert not [ev for ev in events if ev[0] == "get"]
    short = FakeRemote(data[:-2], [])
    with pytest.raises(SystemExit, match="registered"):                   # another file size: not read
        fs.fetch_slices(entry(), tmp_path / "r2", fetch=short.fetch, http_head=short.head, gate=lambda: None)
    changed = FakeRemote(data, [], etags=("e1", "e2"))
    line = fs.fetch_slices(entry(), tmp_path / "r3", fetch=changed.fetch, http_head=changed.head, gate=lambda: None,
                           chunk=1 << 20)
    assert line["flags"] and "changed" in line["flags"][0]


def test_main_refuses_more_than_two_workers():
    with pytest.raises(SystemExit):
        fs.main(["fetch", "--workers", "3"])


# ---- registry -------------------------------------------------------------------------------------------------------
def test_registry_entry_and_ledger_row():
    from data_engine.registry.ledger import load_entries, load_ledger, terms_hash
    e = load_entries()["empiar_11464"]
    (ref,) = e["source"]["download"]
    assert ref["bytes"] == 36_114_826_624 and ref["filename"] == "SBFSEM_Haptomonad-likeCellsOnPlastic.mrc"
    assert "range" in ref["needs_human"] and ref["ref"].startswith("https://ftp.ebi.ac.uk/empiar/world_availability/11464/")
    a = e["adapter_args"]
    nx, ny, nz = a["volume_shape"]
    assert 1024 + nx * ny * nz * 2 == ref["bytes"] and a["mode"] == 1
    assert a["holdout_frac"] == 0 and e["split"]["use"] == ["train"] and len(e["labels"]) == 1
    assert Context(e, Path("/x"), Path("/x"), a).group(f"slices/{m.slice_name(a['volume_stem'], 6)}#overview") == \
        a["volume_stem"]
    zs = m.selected_slices(a, nz)
    for spec in a["views"]:
        if spec["kind"] == "overview":
            assert set(spec["slices"]) <= set(zs)
    row = load_ledger()["empiar_11464"]
    assert row["status"] == "approved" and row["terms_hash"] == terms_hash(e)
