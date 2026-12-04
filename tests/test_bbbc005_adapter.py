"""BBBC005 adapter (bbbc005_stain, bbbc005_focus, bbbc005_cells): file-name fields -> stain / focus labels, masks and
counts, the simulated-field group shared by the three entries, the layout checks (full name grid, ground-truth names,
unexpected folders, split-folder guard, sizes) and the members digest that pins the release (checked against a real zip's
central directory), the registry entries, the ledger rows and the fetch_config rules, on a synthetic release; a real-data
check when the extracted release is on disk."""
import copy
import csv
import hashlib
import io
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset, raw_available
from data_engine.adapters.custom import bbbc005 as m
from data_engine.download import _excluded, _extract_cfg, extract, raw_dir
from data_engine.registry.ledger import DATASETS, LEDGER, terms_hash

E = {k: yaml.safe_load((DATASETS / f"bbbc005_{k}.yaml").read_text()) for k in ("stain", "focus", "cells")}
ROWS, COLS, SAMPLES = {"A": 1, "B": 4}, {"1": 1, "2": 5}, 2
W, H = 12, 10
IMG, GT = "BBBC005_v1_images", "BBBC005_v1_ground_truth"


def names(rows=ROWS, cols=COLS, samples=SAMPLES) -> list[str]:
    return sorted(f"SIMCEPImages_{r}{int(c):02d}_C{n}_F{f}_s{s:02d}_w{w}.TIF"
                  for r, f in rows.items() for c, n in cols.items() for s in range(1, samples + 1) for w in (1, 2))


def tif(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="TIFF")
    return buf.getvalue()


def members() -> dict[str, bytes]:
    """{zip member name: bytes} of a synthetic release: every grid image, and a mask (cells in the top rows) per F1 image."""
    out = {}
    for i, n in enumerate(names()):
        out[f"{IMG}/{n}"] = tif(np.full((H, W), 10 + i, np.uint8))
        if "_F1_" in n:
            mask = np.zeros((H, W), np.uint8)
            mask[: 1 + i % 3] = 255
            out[f"{GT}/{n}"] = tif(mask)
    return out


def digest_of(lines_from: dict[str, bytes], prefix: str, only_f1=False) -> str:
    """The registration's definition, computed independently: sha256 of sorted '<name>\\t<size>\\t<crc32>' lines."""
    lines = sorted(f"{k}\t{len(v)}\t{zlib.crc32(v) & 0xFFFFFFFF:08x}" for k, v in lines_from.items()
                   if k.startswith(prefix + "/") and (not only_f1 or "_F1_" in k))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def make_raw(tmp: Path) -> tuple[Path, dict]:
    raw = tmp / "raw"
    mem = members()
    for k, v in mem.items():
        (raw / k).parent.mkdir(parents=True, exist_ok=True)
        (raw / k).write_bytes(v)
    (raw / IMG / ".htaccess").write_text("deny\n")
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    digests = {"images_all": digest_of(mem, IMG), "images_f1": digest_of(mem, IMG, only_f1=True),
               "ground_truth": digest_of(mem, GT)}
    return raw, digests


def entry(space: str, digests: dict, **over) -> dict:
    e = copy.deepcopy(E[space])
    e["adapter_args"].update({"rows_to_blur": ROWS, "cols_to_count": COLS, "samples": SAMPLES, "expected_size": [W, H],
                              "members_digest": digests, **over})
    return e


def run(space: str, raw: Path, digests: dict, **over):
    """space: which registry entry (stain / focus / cells); over may set adapter_args.mode to another value."""
    stats = Counter()
    return list(iter_dataset(entry(space, digests, **over), raw, raw.parent / "work", stats, source="raw")), stats


def test_stain_focus_and_cells_records(tmp_path):
    raw, dg = make_raw(tmp_path)
    stain, st1 = run("stain", raw, dg)
    focus, st2 = run("focus", raw, dg)
    cells, st3 = run("cells", raw, dg)
    assert len(stain) == 8 and Counter(r["labels"][0] for r in stain) == {"cell body stain": 4, "nuclei stain": 4}
    assert all("_F1_" in r["relpath"] for r in stain)
    assert len(focus) == 16 and Counter(r["labels"][0] for r in focus) == {"in focus": 8, "out of focus": 8}
    assert st1["verified:images_f1"] == 8 and st2["verified:images_all"] == 16 and st3["verified:ground_truth"] == 8
    assert len(cells) == 8 and Counter(r["labels"][0] for r in cells) == {"cells": 4, "nucleus": 4}
    for r in cells:
        n = Path(r["relpath"]).name
        assert r["count"] == int(n.split("_C")[1].split("_")[0]) and r["mask_labels"] == r["labels"]
        assert r["mask_values"] == {"1": r["labels"][0]} and r["labels"][0] == ("cells" if n.endswith("_w1.TIF") else "nucleus")
        mask = np.asarray(Image.open(r["mask"]))
        want = np.asarray(Image.open(raw / GT / n)) >= 128
        assert set(np.unique(mask)) <= {0, 1} and np.array_equal(mask.astype(bool), want)
    # one group per simulated field (count, sample): both stains and every blur level, identical in all entries
    for r in stain + focus + cells:
        n = Path(r["relpath"]).name
        assert r["group"] == f"C{int(n.split('_C')[1].split('_')[0])}_s{n.split('_s')[1][:2]}"
        assert r["official_split"] == "train" and r["size"] == [W, H]
    assert len({r["group"] for r in focus}) == 4
    split = {r["group"]: r["split"] for r in focus}
    assert all(split[r["group"]] == r["split"] for r in stain + cells)


def test_members_digest_equals_the_central_directory_definition(tmp_path):
    """The adapter's digest of extracted files equals the digest of the zip's own central directory (name, size, CRC-32),
    the way the registration computed adapter_args.members_digest; extraction uses the downloader's own rules."""
    mem = members()
    zpath = tmp_path / "BBBC005_v1_images.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{IMG}/", b"")
        z.writestr(f"{IMG}/.htaccess", b"deny\n")
        for k, v in mem.items():
            if k.startswith(IMG + "/"):
                z.writestr(k, v)
    with zipfile.ZipFile(zpath) as z:
        cd = sorted(f"{i.filename}\t{i.file_size}\t{i.CRC:08x}" for i in z.infolist() if i.filename.endswith(".TIF"))
    want = hashlib.sha256("\n".join(cd).encode()).hexdigest()
    dest = tmp_path / "raw"
    assert extract(zpath, dest, _extract_cfg("bbbc005")["exclude"])
    assert not (dest / IMG / ".htaccess").exists()
    rels = [f"{IMG}/{n}" for n in names()]
    assert m.members_digest(dest, rels) == want


@pytest.mark.parametrize("problem", ["digest", "extra_image", "missing_image", "gt_missing", "duplicate_folder", "testdir",
                                     "size", "mode", "natives", "grid_args"])
def test_layout_drift_raises(tmp_path, problem):
    raw, dg = make_raw(tmp_path)
    mode, over = "stain", {}
    if problem == "digest":
        p = raw / IMG / names()[0]
        p.write_bytes(p.read_bytes()[:-1] + b"\x01")              # same name and size, other content
    elif problem == "extra_image":
        (raw / IMG / "SIMCEPImages_A01_C1_F1_s03_w1.TIF").write_bytes(b"x")
    elif problem == "missing_image":
        (raw / IMG / names()[-1]).unlink()
    elif problem == "gt_missing":
        (raw / GT / names()[-1].replace("_F4_", "_F1_").replace("B0", "A0")).unlink()
        mode = "cells"
    elif problem == "duplicate_folder":
        (raw / "synthetic_2_ground_truth").mkdir()
    elif problem == "testdir":
        (raw / IMG / "test").mkdir()
    elif problem == "size":
        Image.fromarray(np.zeros((H, W + 1), np.uint8)).save(raw / IMG / names()[0], format="TIFF")
        mem = {f"{IMG}/{n}": (raw / IMG / n).read_bytes() for n in names()}
        dg = {**dg, "images_f1": digest_of(mem, IMG, only_f1=True)}
    elif problem == "mode":
        over = {"mode": "blur"}
    elif problem == "natives":
        mode = "focus"
        over = {"mode": "stain"}
    else:
        over = {"samples": 0}
    with pytest.raises(AdapterError):
        run(mode, raw, dg, **over)


def test_hidden_files_are_ignored(tmp_path):
    raw, dg = make_raw(tmp_path)
    for p in (raw / ".DS_Store", raw / IMG / ".DS_Store", raw / GT / ".htaccess", raw / GT / "._x.TIF"):
        p.write_text("x")
    recs, _ = run("cells", raw, dg)
    assert len(recs) == 8


def test_empty_masks_are_skipped(tmp_path):
    raw, dg = make_raw(tmp_path)
    n = next(x for x in names() if "_F1_" in x)
    (raw / GT / n).write_bytes(tif(np.zeros((H, W), np.uint8)))
    mem = {f"{GT}/{x}": (raw / GT / x).read_bytes() for x in names() if "_F1_" in x}
    recs, st = run("cells", raw, {**dg, "ground_truth": digest_of(mem, GT)})
    assert len(recs) == 7 and st["skip:empty_mask"] == 1


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw, dg = make_raw(tmp_path)
    e = entry("focus", dg)
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "members_digest", lambda *a: pytest.fail("a file was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


# Recorded at registration (central directories of 2026-12-03)
DIGESTS = {"images_all": "2c17fdf376ccc38c5ccc657f7fef0720c68e23d459f711fa3cce65717534c78f",
           "images_f1": "45e0ab8b82f63fafdc5429ffc4520997cfaa6e85c3fb52b506e06338cfa51184",
           "ground_truth": "4200b15cb3292f9eaa3a8135ae1077bbc0fc27683763e6f19572e5aac8961f8a"}


@pytest.mark.parametrize("mode", ["stain", "focus", "cells"])
def test_registry_entries(mode):
    e = E[mode]
    a = e["adapter_args"]
    assert a["mode"] == mode and e["adapter"] == "custom" and e["source"]["download_group"] == "bbbc005"
    assert a["members_digest"] == DIGESTS and a["expected_size"] == [696, 520] and a["samples"] == 25
    assert list(a["rows_to_blur"].values()) == [1, 4, 7, 10, 14, 17, 20, 23, 26, 29, 32, 35, 39, 42, 45, 48]
    assert list(a["cols_to_count"].values()) == [1, 5, 10, 14, 18, 23, 27, 31, 35, 40, 44, 48, 53, 57, 61, 66, 70, 74,
                                                  78, 83, 87, 91, 96, 100]
    grid = m.grid_names(a)
    assert len(grid) == 19200 and sum(m.NAME.match(n)["f"] == "1" for n in grid) == 1200
    refs = e["source"]["download"]
    assert [(r["ref"], r["bytes"]) for r in refs] == [
        ("https://data.broadinstitute.org/bbbc/BBBC005/BBBC005_v1_images.zip", 1882973059),
        ("https://data.broadinstitute.org/bbbc/BBBC005/BBBC005_v1_ground_truth.zip", 12158428)]
    lic = e["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC0 1.0") and e["mmbu_source_risk"] == "possible_source"
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING") and "R6 applied at its DEFAULT" in lic["needs_human"]
    assert "holdout_frac" not in a and e["split"]["group_key"] == "simulated field" and e["split"]["use"] == ["train"]
    assert e["metadata"]["submodality"] == "synthetic fluorescent" and e["metadata"]["specimen"] == "none"
    want = {"stain": {"cell body stain", "nuclei stain"}, "focus": {"in focus", "out of focus"},
            "cells": {"cells", "nucleus"}}[mode]
    assert {lab["native"] for lab in e["labels"]} == want
    assert [t["type"] for t in e["tasks"]] == (["grounded_mask", "counting"] if mode == "cells"
                                               else ["ungrounded_classification"])


def test_ledger_rows_stamped_with_the_registry_terms():
    with open(LEDGER, newline="") as f:
        rows = {r["dataset_id"]: r for r in csv.DictReader(f)}
    for e in E.values():
        row = rows[e["id"]]
        assert row["status"] == "approved" and row["approved_by"] and row["approved_date"] == "2026-12-03"   # user stamp, batches 2026-12-03i/j/k
        assert row["terms_hash"] == terms_hash(e) and row["tier"] == "A"
        assert row["host"] == "bbbc.broadinstitute.org data.broadinstitute.org"


def test_fetch_config_keeps_every_real_member():
    ex = _extract_cfg("bbbc005")["exclude"]
    for name in ("BBBC005_v1_images/", "BBBC005_v1_images/SIMCEPImages_A14_C57_F1_s21_w1.TIF",
                 "BBBC005_v1_images/SIMCEPImages_P24_C100_F48_s25_w2.TIF", "BBBC005_v1_ground_truth/",
                 "BBBC005_v1_ground_truth/SIMCEPImages_A04_C14_F1_s15_w2.TIF"):
        assert not _excluded(name, ex), name
    for name in ("synthetic_2_ground_truth/", "synthetic_2_ground_truth/SIMCEPImages_A14_C57_F1_s21_w1.TIF",
                 "synthetic_2_ground_truth/.htaccess", "BBBC005_v1_ground_truth/.htaccess", "BBBC005_v1_images/.htaccess",
                 "__MACOSX/._x"):
        assert _excluded(name, ex), name


RAW = raw_dir(E["stain"])


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / IMG).is_dir(), reason="BBBC005 raw not on disk")
def test_real_layout():
    e = E["cells"]
    ctx = Context(e, RAW, RAW.parent / f"{RAW.name}__work", e["adapter_args"])
    imgs, gt = m.scan(ctx)
    assert len(imgs) == 19200 and len(gt) == 1200
