"""RxRx1 adapter: the rxrx1-utils composite (bit-identical to a verbatim transcription of convert_tensor_to_rgb, also
with the per-plate ranges of RENDER_VERSION 2), the plate gain normalisation (percentile, plate ranges, a brighter
plate rendered like the reference plate, plate statistics files and their reuse checks), the metadata checks, the
per-experiment split and label rules, the label-stratified experiment holdout, the pre-download split check and the
training-only re-fetch (data_engine/fetch_lists/rxrx1_split.py) and a small synthetic end-to-end run: the official test
rows are in metadata.csv but their files are absent and must never be touched, and a test experiment folder on disk
raises."""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import rxrx1 as m
from data_engine.fetch_lists import rxrx1_split as s

# rxrx1-utils rxrx/io.py RGB_MAP, transcribed (https://github.com/recursionpharma/rxrx1-utils)
OFFICIAL_RGB_MAP = {1: {"rgb": np.array([19, 0, 249]), "range": [0, 51]},
                    2: {"rgb": np.array([42, 255, 31]), "range": [0, 107]},
                    3: {"rgb": np.array([255, 0, 25]), "range": [0, 64]},
                    4: {"rgb": np.array([45, 255, 252]), "range": [0, 191]},
                    5: {"rgb": np.array([250, 0, 253]), "range": [0, 89]},
                    6: {"rgb": np.array([254, 255, 40]), "range": [0, 191]}}
# the 18 official test experiments of metadata.csv (registry split.official.test)
TEST_EXPERIMENTS = [f"HEPG2-{i:02d}" for i in range(8, 12)] + [f"HUVEC-{i:02d}" for i in range(17, 25)] + \
    [f"RPE-{i:02d}" for i in range(8, 12)] + ["U2OS-04", "U2OS-05"]


def convert_tensor_to_rgb(t, channels=(1, 2, 3, 4, 5, 6), vmax=255, rgb_map=OFFICIAL_RGB_MAP):
    """rxrx1-utils rxrx/io.py convert_tensor_to_rgb, verbatim (512 x 512 sites only, as in the original)."""
    colored_channels = []
    for i, channel in enumerate(channels):
        x = (t[:, :, i] / vmax) / \
            ((rgb_map[channel]['range'][1] - rgb_map[channel]['range'][0]) / 255) + \
            rgb_map[channel]['range'][0] / 255
        x = np.where(x > 1., 1., x)
        x_rgb = np.array(
            np.outer(x, rgb_map[channel]['rgb']).reshape(512, 512, 3),
            dtype=int)
        colored_channels.append(x_rgb)
    im = np.array(np.array(colored_channels).sum(axis=0), dtype=int)
    im = np.where(im > 255, 255, im)
    return im


# ---- composite -----------------------------------------------------------------------------------------------------
def test_rgb_map_is_the_official_one():
    assert {c: (list(v["rgb"]), v["range"]) for c, v in OFFICIAL_RGB_MAP.items()} == \
        {c: (list(rgb), list(rng)) for c, (rgb, rng) in m.RGB_MAP.items()}
    assert m.CHANNELS == (1, 2, 3, 4, 5, 6) and m.VMAX == 255


def test_composite_bit_identical_to_rxrx1_utils():
    rng = np.random.default_rng(0)
    for t in (rng.integers(0, 256, (512, 512, 6), dtype=np.uint8),              # saturates most pixels
              rng.integers(0, 40, (512, 512, 6), dtype=np.uint8)):              # the dark range real sites live in
        ref = convert_tensor_to_rgb(t)
        got = m.composite([t[..., i] for i in range(6)])
        assert got.dtype == np.uint8 and got.shape == (512, 512, 3)
        assert ref.min() >= 0 and ref.max() <= 255 and np.array_equal(got, ref)


def _official_map_with(ranges: dict) -> dict:
    """OFFICIAL_RGB_MAP (the verbatim transcription's own map) with other channel ranges."""
    return {c: {"rgb": v["rgb"], "range": list(ranges[c])} for c, v in OFFICIAL_RGB_MAP.items()}


def test_plate_ranges_composite_is_rxrx1_utils_with_those_ranges():
    """RENDER_VERSION 2 changes only the ranges handed to the rxrx1-utils formula: bit-identical to the verbatim
    transcription given the same (float) ranges."""
    rng = np.random.default_rng(1)
    t = rng.integers(0, 90, (512, 512, 6), dtype=np.uint8)
    hists = [np.bincount(t[..., i].ravel(), minlength=256) for i in range(6)]
    pmap, clamped = m.plate_rgb_map(hists)
    assert clamped == [] or all(c in m.CHANNELS for c in clamped)
    ref = convert_tensor_to_rgb(t, rgb_map=_official_map_with({c: r for c, (_, r) in pmap.items()}))
    assert np.array_equal(m.composite([t[..., i] for i in range(6)], rgb_map=pmap), ref)
    assert {c: rgb for c, (rgb, _) in pmap.items()} == {c: rgb for c, (rgb, _) in m.RGB_MAP.items()}


def test_percentile_interpolates_inside_the_integer_bin():
    h = np.zeros(256)
    h[10] = 100
    assert m.percentile(h, 99) == pytest.approx(10.99) and m.percentile(h, 50) == pytest.approx(10.5)
    h[20] = 100                                       # half the values at 10, half at 20
    assert m.percentile(h, 50) == pytest.approx(11.0) and m.percentile(h, 75) == pytest.approx(20.5)
    assert m.percentile(h, 100) == pytest.approx(21.0)
    for bad in (np.zeros(256), np.ones(255), -np.ones(256)):
        with pytest.raises(AdapterError):
            m.percentile(bad, 99)
    with pytest.raises(AdapterError):
        m.percentile(h, 0)


def test_plate_rgb_map_scales_range_tops_with_plate_brightness():
    rng = np.random.default_rng(2)
    hists = [np.bincount(rng.integers(0, 60, 10_000), minlength=256) for _ in m.CHANNELS]
    q = {c: m.percentile(hists[i], m.NORM_Q) for i, c in enumerate(m.CHANNELS)}
    same, clamped = m.plate_rgb_map(hists, ref=q)                         # a plate at the reference brightness
    assert same == m.RGB_MAP and clamped == []                            # ... keeps the standard ranges exactly
    half = {c: v / 2 for c, v in q.items()}                               # twice as bright as the reference
    double, _ = m.plate_rgb_map(hists, ref=half)
    assert {c: r for c, (_, r) in double.items()} == {c: (0, round(2 * hi, 3)) for c, (_, (_, hi)) in m.RGB_MAP.items()}
    tiny, clamped = m.plate_rgb_map(hists, ref={c: v * 100 for c, v in q.items()})
    assert clamped == list(m.CHANNELS)
    assert all(r == (0, round(m.RGB_MAP[c][1][1] * m.GAIN_LIMITS[0], 3)) for c, (_, r) in tiny.items())
    with pytest.raises(AdapterError):
        m.plate_rgb_map(hists, ref={c: None for c in m.CHANNELS})


def test_reference_values_are_set():
    assert set(m.NORM_REF) == set(m.CHANNELS)
    assert all(isinstance(v, float) and 1.0 < v < 255.0 for v in m.NORM_REF.values())
    assert 90.0 <= m.NORM_Q < 100.0 and m.GAIN_LIMITS[0] < 1.0 < m.GAIN_LIMITS[1]


def _field(seed: int, gain: float = 1.0) -> np.ndarray:
    """A six-channel toy site: dim background, 3% of the pixels stained around each channel's reference brightness
    (times `gain`, a batch's staining/exposure factor), so its plate's NORM_Q-th percentile lies inside the stain."""
    rng = np.random.default_rng(seed)
    out = np.empty((512, 512, 6), np.uint8)
    for i, c in enumerate(m.CHANNELS):
        stained = rng.random((512, 512)) < 0.03                         # each stain marks its own structures
        ref = m.NORM_REF[c]
        vals = rng.uniform(0.8 * ref, 1.2 * ref, (512, 512)) * gain
        bg = rng.integers(0, 4, (512, 512)) * gain
        out[..., i] = np.clip(np.where(stained, vals, bg), 0, 255).astype(np.uint8)
    return out


def test_a_brighter_plate_renders_like_the_reference_plate():
    """The batch cue: the same fields imaged 2.2x brighter blow out under the fixed ranges (v1) but render alike under
    the plate ranges (v2), because the brighter plate's range tops scale with its own percentile."""
    fields = [_field(s) for s in range(4)]
    bright = [np.clip(np.round(f.astype(np.float64) * 2.2), 0, 255).astype(np.uint8) for f in fields]  # 8-bit levels

    def plate_map(fs):
        hists = [sum(np.bincount(f[..., i].ravel(), minlength=256) for f in fs) for i in range(6)]
        pmap, clamped = m.plate_rgb_map(hists)
        assert clamped == []
        return pmap
    pa, pb = plate_map(fields), plate_map(bright)
    gap = {"v1": 0.0, "v2": 0.0}
    clip = {k: 0.0 for k in ("v1_ref", "v1_bright", "v2_ref", "v2_bright")}
    for a, b in zip(fields, bright):
        ca, cb = ([x[..., i] for i in range(6)] for x in (a, b))
        out = {"v1_ref": m.composite(ca), "v1_bright": m.composite(cb),
               "v2_ref": m.composite(ca, rgb_map=pa), "v2_bright": m.composite(cb, rgb_map=pb)}
        for v in ("v1", "v2"):
            gap[v] += np.abs(out[f"{v}_ref"].astype(float) - out[f"{v}_bright"]).mean() / len(fields)
        for k, rgb in out.items():
            clip[k] += (rgb == 255).any(axis=-1).mean() / len(fields)
    assert gap["v2"] < 1.0 and gap["v1"] > 8 * gap["v2"]          # v2: the same look; v1: the bright plate stands out
    assert clip["v1_bright"] > 2 * clip["v1_ref"]                   # v1: brighter plate -> more saturated pixels
    assert abs(clip["v2_bright"] - clip["v2_ref"]) < 0.1 * clip["v1_bright"]


def test_composite_hand_values_truncation_and_clipping():
    z = np.zeros((2, 2), np.uint8)

    def one(**vals):
        chans = [np.full((2, 2), vals.get(f"w{c}", 0), np.uint8) for c in m.CHANNELS]
        return tuple(int(v) for v in m.composite(chans)[0, 0])
    assert tuple(m.composite([z] * 6)[0, 0]) == (0, 0, 0)
    assert one(w1=51) == (19, 0, 249) and one(w1=255) == (19, 0, 249)     # range top -> full colour, then clipped
    assert one(w2=107) == (42, 255, 31)
    assert one(w1=51, w2=107) == (61, 255, 255)                           # stains add up; the sum is clipped at 255
    assert one(w4=1) == (0, 1, 1)                                          # 1/191 x (45, 255, 252), truncated
    with pytest.raises(AdapterError):
        m.composite([])
    with pytest.raises(AdapterError):
        m.composite([z] * 5)
    with pytest.raises(AdapterError, match="w3"):
        m.composite([z, z, z.astype(np.uint16), z, z, z])
    with pytest.raises(AdapterError, match="w2"):
        m.composite([z, np.zeros((2, 3), np.uint8), z, z, z, z])


# ---- metadata, sites, experiments, holdout -------------------------------------------------------------------------
HEADER = ["site_id", "well_id", "cell_type", "dataset", "experiment", "plate", "well", "site", "well_type", "sirna",
          "sirna_id"]


def _row(exp, plate, well, site, dataset, cell=None):
    cell = cell or exp.split("-")[0]
    return {"site_id": f"{exp}_{plate}_{well}_{site}", "well_id": f"{exp}_{plate}_{well}", "cell_type": cell,
            "dataset": dataset, "experiment": exp, "plate": str(plate), "well": well, "site": str(site),
            "well_type": "treatment", "sirna": "s21721", "sirna_id": "7"}


def _write_meta(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)


def test_read_metadata_strips_and_checks_columns(tmp_path):
    p = tmp_path / "metadata.csv"
    p.write_text("site_id ,cell_type,dataset,experiment,plate,well,site\n HUVEC-01_1_B02_1,HUVEC, train,HUVEC-01,1,"
                 "B02,1\n")
    assert m.read_metadata(p) == [{"site_id": "HUVEC-01_1_B02_1", "cell_type": "HUVEC", "dataset": "train",
                                   "experiment": "HUVEC-01", "plate": "1", "well": "B02", "site": "1"}]
    p.write_text("site_id,cell_type,experiment,plate,well,site\nHUVEC-01_1_B02_1,HUVEC,HUVEC-01,1,B02,1\n")
    with pytest.raises(AdapterError, match="missing columns"):
        m.read_metadata(p)
    p.write_text(",".join(HEADER) + "\n")
    with pytest.raises(AdapterError, match="no rows"):
        m.read_metadata(p)


def test_site_fields_validate_and_cross_check_site_id():
    assert m.site_fields(_row("HUVEC-09", 3, "M17", 2, "train")) == ("HUVEC-09", 3, "M17", 2)
    for bad in ({"experiment": "../HUVEC-09"}, {"experiment": "HUVEC-9"}, {"well": "M7"}, {"well": "M17/.."},
                {"plate": "x"}, {"plate": "²"}, {"site": ""}, {"site_id": "HUVEC-09_3_M17_1"}):
        r = {**_row("HUVEC-09", 3, "M17", 2, "train"), **bad}
        with pytest.raises(AdapterError):
            m.site_fields(r)
    rows = [_row("A-01", 10, "B02", 1, "train"), _row("A-01", 9, "B02", 2, "train"),
            {**_row("A-01", 1, "B02", 1, "train"), "plate": "x"}]
    assert [m.site_order(r)[1] for r in sorted(rows, key=m.site_order)] == [-1, 9, 10]      # numeric, never raises


def test_experiment_table_split_and_label_are_per_experiment():
    rows = [_row("HUVEC-01", 1, "B02", 1, "train"), _row("HUVEC-01", 1, "B02", 2, "train"),
            _row("U2OS-04", 1, "B02", 1, "test")]
    assert m.experiment_table(rows) == {"HUVEC-01": ("train", "HUVEC"), "U2OS-04": ("test", "U2OS")}
    with pytest.raises(AdapterError, match="several"):
        m.experiment_table(rows + [_row("HUVEC-01", 2, "B02", 1, "test")])
    with pytest.raises(AdapterError, match="several"):
        m.experiment_table(rows + [_row("HUVEC-01", 2, "B02", 1, "train", cell="RPE")])
    with pytest.raises(AdapterError, match="expected train or test"):
        m.experiment_table([_row("RPE-01", 1, "B02", 1, "val")])
    with pytest.raises(AdapterError, match="prefix"):
        m.experiment_table([_row("RPE-01", 1, "B02", 1, "train", cell="HEPG2")])


def _real_train_experiments() -> dict[str, str]:
    out = {}
    for cell, n in (("HEPG2", 7), ("HUVEC", 16), ("RPE", 7), ("U2OS", 3)):
        out.update({f"{cell}-{i:02d}": cell for i in range(1, n + 1)})
    return out


def test_holdout_is_one_whole_experiment_per_cell_type():
    lab = _real_train_experiments()
    held = m.holdout_experiments(lab, "rxrx1", 0.08)
    assert held == {"HEPG2-02", "HUVEC-09", "RPE-05", "U2OS-03"}                 # documented in the registry entry
    assert m.holdout_experiments(dict(reversed(list(lab.items()))), "rxrx1", 0.08) == held
    assert Counter(lab[e] for e in m.holdout_experiments(lab, "rxrx1", 0.25)) == {"HUVEC": 4, "HEPG2": 2, "RPE": 2,
                                                                                  "U2OS": 1}
    first = sorted((e for e in lab if lab[e] == "U2OS"),
                   key=lambda e: hashlib.sha1(f"other::{e}".encode()).hexdigest())[0]
    assert {e for e in m.holdout_experiments(lab, "other", 0.08) if lab[e] == "U2OS"} == {first}


# ---- pre-download split check (data_engine/fetch_lists/rxrx1_split.py) ---------------------------------------------
def _members(sites, channels=m.CHANNELS):
    names = {"rxrx1/", "rxrx1/images/", "rxrx1/LICENSE", "rxrx1/README.md"}
    for exp, plate, well, site in sites:
        names |= {f"rxrx1/images/{exp}/", f"rxrx1/images/{exp}/Plate{plate}/"}
        names |= {f"rxrx1/images/{exp}/Plate{plate}/{well}_s{site}_w{c}.png" for c in channels}
    return sorted(names)


def test_split_check_counts_and_globs():
    rows = [_row("HUVEC-01", 1, "B02", 1, "train"), _row("HUVEC-01", 1, "B02", 2, "train"),
            _row("HUVEC-17", 1, "B02", 1, "test"), _row("HUVEC-17", 2, "C03", 1, "test")]
    splits = s.experiment_splits(rows)
    assert splits == {"HUVEC-01": "train", "HUVEC-17": "test"}
    globs = s.exclude_globs(splits)
    assert globs == ["rxrx1/images/HUVEC-17/"]
    sites = [("HUVEC-01", 1, "B02", 1), ("HUVEC-01", 1, "B02", 2), ("HUVEC-17", 1, "B02", 1), ("HUVEC-17", 2, "C03", 1)]
    res = s.check_members(_members(sites), rows, globs, s.ALLOWED_OTHER)
    assert (res["train_files_kept"], res["test_files_excluded"], res["excluded_folders"]) == (12, 12, 3)
    assert res["train_sites"] == res["train_sites_with_six_channels"] == 2 and res["problems"] == {}
    assert res["other_files_kept"] == ["rxrx1/LICENSE", "rxrx1/README.md"]
    with pytest.raises(s.SplitCheckError, match="several|dataset values"):
        s.experiment_splits(rows + [_row("HUVEC-17", 3, "D04", 1, "train")])
    with pytest.raises(s.SplitCheckError, match="test_member_not_excluded"):        # a test folder left extractable
        s.check_members(_members(sites), rows, [], s.ALLOWED_OTHER)
    with pytest.raises(s.SplitCheckError, match="train_member_excluded"):
        s.check_members(_members(sites), rows, globs + ["rxrx1/images/HUVEC-01/"], s.ALLOWED_OTHER)
    with pytest.raises(s.SplitCheckError, match="train_site_without_six_channels"):
        s.check_members([n for n in _members(sites) if not n.endswith("B02_s2_w6.png")], rows, globs, s.ALLOWED_OTHER)
    with pytest.raises(s.SplitCheckError, match="unexpected_member"):
        s.check_members(_members(sites) + ["rxrx1/images/HUVEC-01/Plate1/notes.txt"], rows, globs, s.ALLOWED_OTHER)
    with pytest.raises(s.SplitCheckError, match="experiment_not_in_metadata"):
        s.check_members(_members(sites + [("RPE-01", 1, "B02", 1)]), rows, globs, s.ALLOWED_OTHER)


def _zip_blob(names: list[str], data_of, compression=zipfile.ZIP_STORED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as z:
        for n in names:
            z.writestr(n, b"" if n.endswith("/") else data_of(n))
    return buf.getvalue()


def _member_data(name: str) -> bytes:
    return hashlib.sha256(name.encode()).digest() * 40


def _refetch_setup(tmp_path, pin=None):
    """Toy rxrx1 archives (two training experiments around a test one, as the real archive interleaves them), a registry
    entry + approved ledger row for the real gate, recording range readers."""
    from data_engine.registry.ledger import terms_hash
    rows = [_row("HEPG2-01", 1, "B02", 1, "train"), _row("HUVEC-01", 1, "B02", 1, "train"),
            _row("HUVEC-01", 1, "B02", 2, "train"), _row("HUVEC-17", 1, "B02", 1, "test"),
            _row("HUVEC-17", 2, "C03", 1, "test")]
    csv_path = tmp_path / "meta_src" / "metadata.csv"
    _write_meta(csv_path, rows)
    table = csv_path.read_bytes()
    meta_blob = _zip_blob(["rxrx1/", "rxrx1/LICENSE", "rxrx1/README.md", "rxrx1/metadata.csv"],
                          lambda n: table if n.endswith(".csv") else b"doc " + n.encode(), zipfile.ZIP_DEFLATED)
    sites = [("HEPG2-01", 1, "B02", 1), ("HUVEC-01", 1, "B02", 1), ("HUVEC-01", 1, "B02", 2), ("HUVEC-17", 1, "B02", 1),
             ("HUVEC-17", 2, "C03", 1)]
    img_blob = _zip_blob(_members(sites), _member_data)
    entry = {"id": s.ENTRY, "name": "RxRx1 toy", "license": {"terms": "CC BY-NC-SA 4.0", "tier": "B"},
             "source": {"url": "https://www.rxrx.ai/rxrx1", "download": [{"method": "http", "ref": s.META_URL},
                                                                          {"method": "http", "ref": s.IMAGES_URL}]},
             "adapter_args": {"metadata_sha256": pin or hashlib.sha256(table).hexdigest()}}
    ledger = {s.ENTRY: {"status": "approved", "approved_by": "t", "approved_date": "2026-11-30",
                        "terms_hash": terms_hash(entry)}}
    reads = {"meta": [], "images": []}

    def reader(blob, key):
        def f(a, b):
            reads[key].append((a, b))
            return blob[a:b + 1]
        return f
    kw = dict(entries={s.ENTRY: entry}, ledger=ledger,
              config={"rxrx1": {"extract": {"exclude": s.exclude_globs(s.experiment_splits(rows))}}},
              meta_fetch=reader(meta_blob, "meta"), images_fetch=reader(img_blob, "images"),
              meta_size=len(meta_blob), images_size=len(img_blob), budget=lambda gb: None,
              member_budget=lambda gb: None)
    return kw, reads, img_blob, rows


def test_fetch_train_reads_training_members_only_and_unreleases(tmp_path):
    from data_engine.adapters.core import RAW_RELEASED, raw_available
    from data_engine.fetchers import member_spans
    kw, reads, img_blob, rows = _refetch_setup(tmp_path)
    raw = tmp_path / "rxrx1"
    raw.mkdir()
    (raw / "download_log.jsonl").write_text('{"old": 1}\n')
    (raw / RAW_RELEASED).write_text('{"time": "2026-11-27T05:53:41", "entries": ["rxrx1_cell_type"]}')
    assert not raw_available(raw)
    log = s.fetch_train(raw=raw, **kw)
    train = sorted(n for n in _members([("HEPG2-01", 1, "B02", 1), ("HUVEC-01", 1, "B02", 1),
                                        ("HUVEC-01", 1, "B02", 2)]) if n.endswith(".png"))
    assert log["complete"] and log["images"]["members_planned"] == 18 and log["images"]["fetched"] == 18
    assert log["images"]["experiments"] == ["HEPG2-01", "HUVEC-01"] and log["images"]["plates"] == 2
    assert log["on_disk"]["unexpected"] == 0 and log["images"]["plates_incomplete"] == []
    assert sorted(p.name for p in (raw / s.FETCH_STATE).iterdir()) == [
        "rxrx1-images.HEPG2-01.Plate1.members.json", "rxrx1-images.HUVEC-01.Plate1.members.json",
        "rxrx1-metadata.members.json"]
    assert log["raw_released_marker_removed"]["entries"] == ["rxrx1_cell_type"] and not (raw / RAW_RELEASED).exists()
    assert raw_available(raw)
    for n in train:
        assert (raw / n).read_bytes() == _member_data(n)
    assert (raw / "rxrx1" / "metadata.csv").is_file() and (raw / "rxrx1" / "LICENSE").is_file()
    assert not list((raw / "rxrx1" / "images").glob("HUVEC-17*"))
    assert sorted(p.relative_to(raw).as_posix() for p in (raw / "rxrx1" / "images").rglob("*") if p.is_file()) == train
    with zipfile.ZipFile(io.BytesIO(img_blob)) as z:
        spans = member_spans(z.infolist(), z.start_dir)
        start = z.start_dir
    allowed = [spans[n] for n in train]
    member_reads = [r for r in reads["images"] if r[0] < start]
    assert member_reads and all(any(lo <= a and b <= hi for lo, hi in _merge(allowed)) for a, b in member_reads)
    forbidden = [sp for n, sp in spans.items() if n not in train]      # test members, folders, LICENSE, README
    assert not any(a <= hi and b >= lo for a, b in member_reads for lo, hi in forbidden)
    lines = (raw / "download_log.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["method"] == "http-range training members"
    assert "HUVEC-01/Plate1" not in lines[1]                                # counts only, no member names
    # a rerun requests no member byte and reports everything as already there
    reads["images"].clear()
    again = s.fetch_train(raw=raw, **kw)
    assert again["complete"] and again["images"]["fetched"] == 0 and again["images"]["already"] == 18
    assert not [r for r in reads["images"] if r[0] < start]


def _merge(spans):
    out = []
    for lo, hi in sorted(spans):
        if out and lo == out[-1][1] + 1:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def test_fetch_train_refuses_a_changed_table_or_config_and_flags_strays(tmp_path):
    from data_engine.adapters.core import RAW_RELEASED
    kw, reads, _, rows = _refetch_setup(tmp_path, pin="0" * 64)
    with pytest.raises(s.SplitCheckError, match="registry pin"):
        s.fetch_train(raw=tmp_path / "a", **kw)
    assert reads["images"] == []                                            # nothing of the image archive was read
    kw, reads, _, rows = _refetch_setup(tmp_path)
    kw["config"] = {"rxrx1": {"extract": {"exclude": []}}}
    with pytest.raises(s.SplitCheckError, match="fetch_config"):
        s.fetch_train(raw=tmp_path / "b", **kw)
    assert reads["images"] == []
    kw, reads, _, rows = _refetch_setup(tmp_path)
    raw = tmp_path / "c"
    (raw / "rxrx1" / "images" / "HUVEC-01").mkdir(parents=True)
    (raw / "rxrx1" / "images" / "HUVEC-01" / "notes.txt").write_text("x")
    (raw / RAW_RELEASED).write_text("{}")
    log = s.fetch_train(raw=raw, **kw)
    assert not log["complete"] and log["on_disk"]["unexpected"] == 1 and (raw / RAW_RELEASED).exists()
    entries = dict(kw["entries"])
    entries[s.ENTRY] = {**entries[s.ENTRY], "source": {**entries[s.ENTRY]["source"], "download": []}}
    from data_engine.guard import ComplianceError
    with pytest.raises(ComplianceError):                                    # the ledger gate is the real one
        s.fetch_train(raw=tmp_path / "d", **{**kw, "entries": entries})


def test_train_members_are_the_six_channels_of_training_sites():
    rows = [_row("HUVEC-01", 1, "B02", 1, "train"), _row("HUVEC-17", 1, "B02", 1, "test")]
    names = _members([("HUVEC-01", 1, "B02", 1), ("HUVEC-17", 1, "B02", 1)])
    plan = s.train_members(names, rows, s.exclude_globs(s.experiment_splits(rows)))
    assert list(plan) == ["HUVEC-01/Plate1"] and plan["HUVEC-01/Plate1"] == [
        f"rxrx1/images/HUVEC-01/Plate1/B02_s1_w{c}.png" for c in m.CHANNELS]
    assert s.state_path(Path("/r"), "HUVEC-01/Plate1") == Path("/r/_fetch/rxrx1-images.HUVEC-01.Plate1.members.json")
    f = s.serve_tail(lambda a, b: b"N" * (b - a + 1), 10, b"0123456789")
    assert f(0, 3) == b"NNNN" and f(12, 14) == b"234"


def test_exclude_globs_cover_test_folders_only():
    from data_engine.download import _excluded
    globs = s.exclude_globs({e: "test" for e in TEST_EXPERIMENTS} | {"HUVEC-01": "train", "HEPG2-01": "train"})
    assert len(globs) == 18
    assert _excluded("rxrx1/images/HUVEC-17/", globs) and _excluded("rxrx1/images/HUVEC-17/Plate4/P23_s2_w6.png", globs)
    assert not _excluded("rxrx1/images/HUVEC-01/Plate1/B02_s1_w1.png", globs)
    assert not _excluded("rxrx1/images/HEPG2-01/", globs) and not _excluded("rxrx1/metadata.csv", globs)
    assert not _excluded("rxrx1/images/HEPG2-080/Plate1/B02_s1_w1.png", globs)     # prefix match is per folder


# ---- synthetic end-to-end ------------------------------------------------------------------------------------------
TRAIN = ["HEPG2-01", "HEPG2-02", "HUVEC-01", "HUVEC-02", "HUVEC-03", "RPE-01", "RPE-02", "U2OS-01", "U2OS-02"]
TEST = ["HEPG2-08", "U2OS-04"]
WELLS = ("B02", "C03")


BRIGHT = {"HEPG2-01": 2.0}                     # a toy bright batch (staining/exposure factor)


def _channel(exp: str, well: str, site: int, c: int) -> np.ndarray:
    seed = int(hashlib.sha1(f"{exp}{well}{site}".encode()).hexdigest()[:8], 16)
    return _field(seed, BRIGHT.get(exp, 1.0))[..., c - 1]


def _plate_map(exp: str, plate: int = 1) -> dict:
    """The expected v2 map of a toy plate, from its channels (independent of the adapter's plate_stats file)."""
    hists = [sum(np.bincount(_channel(exp, w, s, c).ravel(), minlength=256) for w in WELLS for s in (1, 2))
             for c in m.CHANNELS]
    return m.plate_rgb_map(hists)[0]


def make_tree(raw: Path) -> list[dict]:
    rows = []
    for exp in TRAIN + TEST:
        for well in WELLS:
            for site in (1, 2):
                rows.append(_row(exp, 1, well, site, "test" if exp in TEST else "train"))
                if exp in TEST:
                    continue                           # test images are never on disk (excluded at extraction)
                d = raw / "rxrx1" / "images" / exp / "Plate1"
                d.mkdir(parents=True, exist_ok=True)
                for c in m.CHANNELS:
                    Image.fromarray(_channel(exp, well, site, c)).save(d / f"{well}_s{site}_w{c}.png")
    _write_meta(raw / "rxrx1" / "metadata.csv", rows)
    return rows


def _entry(natives=("HEPG2", "HUVEC", "RPE", "U2OS"), **args):
    return {"id": "toy_rxrx1_cell_type", "source": {"download_group": "toy_rxrx1"}, "adapter": "custom",
            "labels": [{"native": n, "target": n, "provenance": "x"} for n in natives],
            "split": {"use": ["train"], "group_key": "case_id"},
            "adapter_args": {"module": "data_engine.adapters.custom.rxrx1", "images_root": "rxrx1/images",
                             "workers": 1, **args}}


def run(raw: Path, entry: dict) -> tuple[list[dict], Counter]:
    st = Counter()
    return list(iter_dataset(entry, raw, stats=st, source="raw")), st


@pytest.fixture
def tree(tmp_path):
    raw = tmp_path / "rxrx1"
    make_tree(raw)
    return raw


def test_end_to_end_records_labels_groups_and_composites(tree, monkeypatch):
    recs, st = run(tree, _entry())
    assert len(recs) == len(TRAIN) * 4 and st["invalid_records"] == 0
    assert st["skipped_split:test"] == len(TEST) * 4 and st["metadata_rows"] == (len(TRAIN) + len(TEST)) * 4
    assert st["experiments:train"] == len(TRAIN) and st["experiments:test"] == len(TEST)
    assert st["unreferenced_file"] == 0 and not any(k.startswith(("skip:", "unknown_label")) for k in st)
    assert [r["site_id"] for r in recs] == sorted(r["site_id"] for r in recs)            # experiment/plate/well/site
    for r in recs:
        exp = r["experiment"]
        assert r["labels"] == [exp.split("-")[0]] and r["group"] == exp and r["official_split"] == "train"
        assert r["relpath"] == f"rxrx1/images/{exp}/Plate1/{r['well']}_s{r['site']}#composite_w1-w6"
        assert Path(r["image"]) == tree / "_derived" / f"composite_v{m.RENDER_VERSION}" / exp / "Plate1" / \
            f"{r['well']}_s{r['site']}.png"
        assert r["size"] == [512, 512] and st[f"records:{exp}"] == 4
    # label-stratified holdout of whole experiments: one per cell type (max(1, round(0.08 x n)))
    held = {r["group"] for r in recs if r["split"] == "holdout"}
    assert Counter(e.split("-")[0] for e in held) == {"HEPG2": 1, "HUVEC": 1, "RPE": 1, "U2OS": 1}
    assert all(st[f"holdout_experiment:{e}"] == 1 for e in held)
    for exp in TRAIN:
        assert len({r["split"] for r in recs if r["group"] == exp}) == 1
    assert sum(v for k, v in st.items() if k.startswith("class_split:")) == len(recs)
    assert st["class_split:HUVEC:train"] == 8 and st["class_split:HUVEC:holdout"] == 4
    # the stored composite is the rxrx1-utils rendering of the six channel PNGs with its plate's ranges, as an 8-bit
    # RGB PNG; the plate statistics file holds the pooled histograms of the plate's sites
    derived = tree / "_derived" / f"composite_v{m.RENDER_VERSION}"
    assert st["plate_stats_computed"] == len(TRAIN) and not any(k.startswith("range_clamped") for k in st)
    for r in (recs[0], recs[5], recs[-1]):                   # HEPG2-01 (bright), HEPG2-02, U2OS-02
        with Image.open(r["image"]) as im:
            assert im.format == "PNG" and im.mode == "RGB" and im.size == (512, 512)
            got = np.asarray(im)
        t = np.stack([_channel(r["experiment"], r["well"], r["site"], c) for c in m.CHANNELS], axis=-1)
        pmap = _plate_map(r["experiment"])
        assert np.array_equal(got, convert_tensor_to_rgb(t, rgb_map=_official_map_with(
            {c: rr for c, (_, rr) in pmap.items()})))
        stats = json.loads((derived / "plate_stats" / f"{r['experiment']}_Plate1.json").read_text())
        assert stats["sites"] == 4 and stats["params"] == m.render_params() and stats["sites_unreadable"] == 0
        assert m.plate_rgb_map(stats["hist"])[0] == pmap
        assert stats["range_top"] == [pmap[c][1][1] for c in m.CHANNELS] and len(stats["gain"]) == 6
    # the bright toy batch gets proportionally larger range tops (about x2), not a blown-out rendering
    tops = {e: np.array([hi for _, (_, (_, hi)) in _plate_map(e).items()]) for e in ("HEPG2-01", "HEPG2-02")}
    assert np.allclose(tops["HEPG2-01"] / tops["HEPG2-02"], 2.0, rtol=0.05)
    # a second run reuses every composite and plate file (written once, by rename) and yields the same records
    stamps = {p: p.stat().st_mtime_ns for p in derived.rglob("*") if p.is_file()}
    again, st2 = run(tree, _entry())
    assert again == recs and {p: p.stat().st_mtime_ns for p in derived.rglob("*") if p.is_file()} == stamps
    assert "plate_stats_computed" not in st2 and not list(tree.rglob("*.tmp"))
    # a plate file computed from other sites is refused, not silently mixed with composites of another rendering
    f = derived / "plate_stats" / "RPE-01_Plate1.json"
    good = f.read_text()
    f.write_text(json.dumps({**json.loads(good), "sites_sha1": "0" * 40}))
    with pytest.raises(AdapterError, match="other sites"):
        run(tree, _entry())
    f.write_text(good)
    # ... and so is every plate file once a render parameter changed without a RENDER_VERSION bump
    monkeypatch.setitem(m.NORM_REF, 5, m.NORM_REF[5] + 1.0)
    with pytest.raises(AdapterError, match="other render parameters"):
        run(tree, _entry())
    monkeypatch.undo()
    assert run(tree, _entry())[0] == recs


def test_process_pool_gives_the_same_records(tree, tmp_path):
    serial, _ = run(tree, _entry())
    other = tmp_path / "copy"
    make_tree(other)
    pooled, st = run(other, _entry(workers=2))
    assert st["invalid_records"] == 0
    norm = lambda rs, root: [{**r, "image": str(Path(r["image"]).relative_to(root))} for r in rs]   # noqa: E731
    assert norm(pooled, other) == norm(serial, tree)
    for a, b in zip(serial, pooled):
        assert Path(a["image"]).read_bytes() == Path(b["image"]).read_bytes()


def test_test_rows_never_touch_the_filesystem(tree, monkeypatch):
    touched = []
    is_file, img_open = Path.is_file, m.Image.open

    def spy_is_file(self):
        touched.append(str(self))
        return is_file(self)

    def spy_open(p, *a, **k):
        touched.append(str(p))
        return img_open(p, *a, **k)
    monkeypatch.setattr(Path, "is_file", spy_is_file)
    monkeypatch.setattr(m.Image, "open", spy_open)
    recs, st = run(tree, _entry())
    assert len(recs) == len(TRAIN) * 4 and st["skipped_split:test"] == len(TEST) * 4
    assert touched and not [p for p in touched if any(e in p for e in TEST)]


def test_test_or_unknown_experiment_folder_on_disk_raises(tree):
    (tree / "rxrx1" / "images" / "U2OS-04" / "Plate1").mkdir(parents=True)
    with pytest.raises(AdapterError, match="official test experiment folders"):
        run(tree, _entry())
    assert not (tree / "_derived").exists()                    # raised before any site was rendered
    (tree / "rxrx1" / "images" / "U2OS-04" / "Plate1").rmdir()
    (tree / "rxrx1" / "images" / "U2OS-04").rmdir()
    (tree / "rxrx1" / "images" / "HUVEC-99").mkdir()
    with pytest.raises(AdapterError, match="does not list"):
        run(tree, _entry())


def test_metadata_pin(tree):
    sha = hashlib.sha256((tree / "rxrx1" / "metadata.csv").read_bytes()).hexdigest()
    recs, _ = run(tree, _entry(metadata_sha256=sha))
    assert len(recs) == len(TRAIN) * 4
    with pytest.raises(AdapterError, match="metadata_sha256"):
        run(tree, _entry(metadata_sha256="0" * 64))


def test_missing_bad_and_extra_files_are_counted(tree):
    plate = tree / "rxrx1" / "images" / "HUVEC-02" / "Plate1"
    (plate / "B02_s1_w4.png").unlink()                                       # incomplete site
    Image.new("RGB", (512, 512)).save(plate / "C03_s2_w6.png")               # not an 8-bit grey channel
    Image.new("L", (256, 256)).save(plate / "C03_s1_w1.png")                 # wrong size
    (plate / "notes.txt").write_text("x")
    recs, st = run(tree, _entry())
    assert st["skip:missing_channel"] == 1 and st["skip:render_error:AdapterError"] == 2
    assert st["unreferenced_file"] == 1 and len(recs) == len(TRAIN) * 4 - 3 and st["records:HUVEC-02"] == 1


def test_label_outside_the_natives_is_counted_not_emitted(tree):
    recs, st = run(tree, _entry(natives=("HEPG2", "HUVEC", "RPE")))
    assert st["unknown_label:U2OS"] == 8 and not any(r["labels"] == ["U2OS"] for r in recs)
    assert st["unreferenced_file"] == 2 * 4 * 6                               # the U2OS files are then unreferenced


# ---- the committed registry entry and fetch scope (repository files only) ------------------------------------------
def test_registry_entry_and_fetch_config():
    from data_engine.fetchers import load_config
    from data_engine.registry.ledger import load_entries
    e = load_entries()["rxrx1_cell_type"]
    a = e["adapter_args"]
    assert (e["adapter"], e["source"]["download_group"]) == ("custom", "rxrx1")
    assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "case_id"
    assert {lab["native"] for lab in e["labels"]} == {"HEPG2", "HUVEC", "RPE", "U2OS"}
    assert [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    assert a["images_root"] == "rxrx1/images" and a["metadata_csv"] == "rxrx1/metadata.csv"
    assert len(a["metadata_sha256"]) == 64 and int(a["metadata_sha256"], 16) >= 0
    for key in ("split_from", "split_map", "split_default", "group_from", "label_values", "holdout_namespace", "parts",
                "module"):
        assert key not in a, key                     # split, group and label rules live in the adapter
    assert int(a.get("workers", m.MAX_WORKERS)) <= m.MAX_WORKERS
    for exp in m.holdout_experiments(_real_train_experiments(), "rxrx1", 0.08):       # the documented holdout
        assert exp in a["holdout_note"] and exp in e["split"]["notes"], exp
    for key in ("status", "record_counts", "render", "quirks", "holdout_note"):        # measured, not left as stubs
        assert isinstance(a.get(key), str) and len(a[key]) > 80 and "PLACEHOLDER" not in a[key], key
    assert "PLACEHOLDER" not in str(e)
    assert f"composite_v{m.RENDER_VERSION}" in a["render"]
    excl = load_config()["rxrx1"]["extract"]["exclude"]
    assert excl == s.exclude_globs({x: "test" for x in TEST_EXPERIMENTS}) == \
        [f"rxrx1/images/{x}/" for x in sorted(TEST_EXPERIMENTS)]
