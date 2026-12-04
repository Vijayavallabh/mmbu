"""PCST (pcst_eccentricity, pcst_contour_randomness, pcst_texture_scale, pcst_cell_nucleus): the four registry entries, their
ledger rows and fetch_config rules, and the adapter on a synthetic release of torch.save files written without torch (the
pickle index is assembled opcode by opcode in the layout the registration read from the first real file): the restricted
index reader (no other global runs), the DATA_LICENSE gate, the layout guards, cell selection shared by all conditions and
entries, labels from the condition names, the nested-mask check and the cytoplasm / nucleus label maps, the release's soft
masks (bilinear levels) and its identical mask tensors (build of 2026-12-03/04: pcst_cell_nucleus is held). On the build
host, the layout of the extracted release and the three parameter caches against adapter_args.verified_counts."""
import copy
import hashlib
import json
import pickle
import struct
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, compact_config_hash, compact_root, iter_dataset, raw_available
from data_engine.adapters.custom import pcst as m
from data_engine.download import _excluded, _extract_cfg, download_dataset, raw_dir
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.validate import validate_entry
from package.model_card import licence_family

IDS = ["pcst_eccentricity", "pcst_contour_randomness", "pcst_texture_scale", "pcst_cell_nucleus"]
E = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
LEVELS = {"eccentricity": [0.05, 0.6, 0.8], "randomness": [0.1, 0.2, 0.4], "perlin": [2, 4, 6]}
TOKENS = {0.05: "0-05", 0.6: "0-60", 0.8: "0-80", 0.1: "0-10", 0.2: "0-20", 0.4: "0-40"}


def condition_names() -> list[str]:
    out, k = [], 1
    for e in LEVELS["eccentricity"]:
        for r in LEVELS["randomness"]:
            for p in LEVELS["perlin"]:
                out.append(f"{k:03d}_ecc-{TOKENS[e]}_rand-{TOKENS[r]}_perlin-{p}")
                k += 1
    return out


# ---- a torch.save file written without torch --------------------------------------------------------------------------
def _u(s: str) -> bytes:                       # BINUNICODE
    b = s.encode("utf-8")
    return b"X" + struct.pack("<I", len(b)) + b


def _int(v: int) -> bytes:
    return b"K" + bytes([v]) if 0 <= v < 256 else (b"M" + struct.pack("<H", v) if v < 65536 else b"J" + struct.pack("<i", v))


def _g(module: str, name: str) -> bytes:       # GLOBAL
    return b"c" + module.encode() + b"\n" + name.encode() + b"\n"


def _tensor(key: str, shape: tuple) -> bytes:
    numel = int(np.prod(shape))
    stride = tuple(int(np.prod(shape[i + 1:])) for i in range(len(shape)))
    return (_g("torch._utils", "_rebuild_tensor_v2") + b"((" + _u("storage") + _g("torch", "ByteStorage") + _u(key)
            + _u("cpu") + _int(numel) + b"tQ" + _int(0) + b"(" + b"".join(_int(s) for s in shape) + b"t"
            + b"(" + b"".join(_int(s) for s in stride) + b"t" + b"\x89" + _g("collections", "OrderedDict") + b")R" + b"tR")


def _text_array(idents: list[str]) -> bytes:
    width = max(len(s) for s in idents)
    raw = np.array(idents, dtype=f"<U{width}").tobytes().decode("latin-1")
    enc = _g("_codecs", "encode")
    return (_g("numpy.core.multiarray", "_reconstruct") + _g("numpy", "ndarray") + _int(0) + b"\x85"
            + enc + _u("b") + _u("latin1") + b"\x86R" + b"\x87R"
            + b"(" + _int(1) + _int(len(idents)) + b"\x85"
            + _g("numpy", "dtype") + _u(f"U{width}") + b"\x89\x88" + b"\x87R"
            + b"(" + _int(3) + _u("<") + b"NNN" + _int(4 * width) + _int(4) + _int(8) + b"tb"
            + b"\x89" + enc + _u(raw) + _u("latin1") + b"\x86R" + b"tb")


def index_pickle(n: int, size: int, idents: list[str], extra: bytes = b"") -> bytes:
    return (b"\x80\x02]q\x00(" + _tensor("0", (n, 3, size, size)) + _tensor("1", (n, 1, size, size))
            + _tensor("2", (n, 1, size, size)) + _text_array(idents) + extra + b"e.")


def write_sav(path: Path, cond: str, images: np.ndarray, cell: np.ndarray, nuc: np.ndarray, idents: list[str],
              pkl: bytes | None = None) -> None:
    n, size = images.shape[0], images.shape[-1]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr(f"{cond}/data.pkl", pkl if pkl is not None else index_pickle(n, size, idents))
        z.writestr(f"{cond}/byteorder", "little")
        z.writestr(f"{cond}/data/0", images.tobytes())
        z.writestr(f"{cond}/data/1", cell.tobytes())
        z.writestr(f"{cond}/data/2", nuc.tobytes())
        z.writestr(f"{cond}/version", "3\n")


N, S = 6, 12                                     # cells per condition, image side


def _cell_masks(n: int, cond_idx: int, fg: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Disc-like cell masks with a nucleus inside, one size per cell number (identical across conditions)."""
    cell = np.zeros((n, 1, S, S), np.uint8)
    nuc = np.zeros((n, 1, S, S), np.uint8)
    for i in range(n):
        r = 3 + (i % 3)
        cell[i, 0, 6 - r:6 + r, 6 - r:6 + r] = fg
        nuc[i, 0, 5:7, 5:7] = fg
    return cell, nuc


def make_raw(tmp: Path, *, conds=None, numbers=None, fg: int = 1, swap_masks=False) -> Path:
    raw = tmp / "raw"
    base = raw / "pcst_subsets_processed"
    base.mkdir(parents=True)
    for k, cond in enumerate(conds or condition_names()):
        nums = numbers or list(range(1, N + 1))
        order = list(reversed(nums)) if k % 2 else nums      # rows in another order per file, as in the release
        rng = np.random.default_rng(k)
        images = rng.integers(0, 255, (len(order), 3, S, S), dtype=np.uint8)
        cell, nuc = _cell_masks(len(order), k, fg)
        if swap_masks:
            cell, nuc = nuc, cell
        write_sav(base / f"{cond}.sav", cond, images, cell, nuc, [f"{cond}_{n:05d}" for n in order])
    (raw / "_downloads").mkdir()
    (raw / "download_log.jsonl").write_text("{}\n")
    return raw


READ = {"status": "read", "file": "DATA_LICENSE", "result": "synthetic: CC BY-SA 4.0 text", "user_decision": None}


def entry(eid: str, **args) -> dict:
    e = copy.deepcopy(E[eid])
    e["adapter_args"].update({"expected_cells": N, "image_size": S, "cells_per_condition": 3, "data_license": dict(READ),
                              **args})
    return e


def run(eid: str, raw: Path, **args):
    stats = Counter()
    recs = list(iter_dataset(entry(eid, **args), raw, raw.parent / "work", stats, source="raw"))
    return recs, stats


# ---- registry, ledger, fetch_config ------------------------------------------------------------------------------------------
def test_registry_entries():
    shared = None
    for eid, e in E.items():
        assert validate_entry(e, eid) == []
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "pcst" and e["mmbu_source_risk"] == "possible_source"
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "cell_seed"
        assert e["split"]["official"]["train"].startswith("none:")
        lic = e["license"]
        assert lic["tier"] == "A" and lic["terms"].startswith("CC BY-SA 4.0") and lic["permission"] is None
        assert lic["url"] == "https://creativecommons.org/licenses/by-sa/4.0/"
        assert licence_family(lic["url"], lic["terms"]) == "CC BY-SA 4.0"      # named by the card's ShareAlike line
        flat = " ".join(lic["needs_human"].split())
        assert lic["needs_human"].startswith("(0) STAMPED by the user on 2026-12-03") and f"'{eid} - PCST" in flat
        assert "docs/ledger_decisions/2026-12-03k.json" in flat
        assert "confirmed by the user's 'defaults' answer" in flat          # ruling R5 at its default, confirmed at the stamp
        refs = e["source"]["download"]
        assert [(r["method"], r["filename"], r["bytes"], r["md5"], r["sha256"]) for r in refs] == [
            ("manual", "PCST_subsets_processed.tar.gz", 2469499015, "15ad15bb49c81dcfd25392bcd35376d8",
             "c93bb4982aaaabc645e58ec5e71b6a079236d469789db2201ae74b2376c329b4"),
            ("manual", "README_PCST.md", 5463, "8d7dd9fc71c55023bbd325be88cac179",
             "6d6bafccdd9f728d93ab3274bcc1b75770e93ddf1359791276449680211af615")]
        assert not any("PCST.tar.gz" == r["filename"] for r in refs)
        a = e["adapter_args"]
        assert a["levels"] == LEVELS and a["expected_cells"] == 15000 and a["image_size"] == 128
        assert a["mask_order"] == ["cell", "nucleus"] and a["cells_per_condition"] == 100 and a["holdout_frac"] == 0.08
        assert a["data_license"]["status"] == "absent"                      # intake 2026-12-03: the subset holds no licence file
        assert "no DATA_LICENSE" in " ".join(a["data_license"]["result"].split())
        common = {k: v for k, v in e.items() if k in ("version", "source", "license", "split", "metadata", "size_gb", "notes")}
        common["license"] = {k: v for k, v in lic.items() if k != "needs_human"}
        common["split"] = {k: v for k, v in e["split"].items() if k != "notes"}
        shared = shared or common
        assert common == shared                                             # one release, one licence, one split
    natives = {eid: [lab["native"] for lab in e["labels"]] for eid, e in E.items()}
    assert natives["pcst_eccentricity"] == ["eccentricity 0.05", "eccentricity 0.6", "eccentricity 0.8"]
    assert natives["pcst_contour_randomness"] == ["cell randomness 0.1", "cell randomness 0.2", "cell randomness 0.4"]
    assert natives["pcst_texture_scale"] == ["Perlin length scale 2", "Perlin length scale 4", "Perlin length scale 6"]
    assert natives["pcst_cell_nucleus"] == ["cytoplasm", "nucleus"]
    for eid in IDS[:3]:
        a = E[eid]["adapter_args"]
        assert a["mode"] == "parameter" and set(a["label_values"].values()) == set(natives[eid])
    assert E["pcst_cell_nucleus"]["adapter_args"]["mode"] == "masks"
    assert E["pcst_cell_nucleus"]["adapter_args"]["mask_values"] == {1: "cytoplasm", 2: "nucleus"}
    for eid in IDS[:3]:                                                     # built 2026-12-04 (worktree r5b-mirror3)
        a = E[eid]["adapter_args"]
        assert "training_hold" not in E[eid] and a["status"].startswith("BUILT 2026-12-04")
        assert a["cross_entry_check"].startswith("done 2026-12-04")
        assert a["verified_counts"]["records"] == {"train": 2619, "holdout": 81}
        assert a["verified_counts"]["groups"] == {"train": 97, "holdout": 3}
    held = E["pcst_cell_nucleus"]                                           # no nucleus mask in the release: held
    assert held["training_hold"]["since"] == "2026-12-04" and "byte-identical" in held["training_hold"]["reason"]
    assert held["adapter_args"]["status"].startswith("HELD 2026-12-04") and "verified_counts" not in held["adapter_args"]
    assert "(6) BUILD FINDING" in held["license"]["needs_human"]


def test_ledger_rows_pending_or_human_stamped():
    led = load_ledger()
    for eid, e in E.items():
        row = led[eid]
        assert row["terms_hash"] == terms_hash(e) and row["tier"] == "A" and row["status"] in ("pending", "approved")
        assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")


def test_server_never_fetches_it(tmp_path):
    for eid in IDS:
        log = download_dataset(eid, raw_root=tmp_path, dry_run=True)
        assert not log.get("files") and log["human_actions"]
    assert not any(tmp_path.rglob("*.tar.gz"))


def test_fetch_config_member_review_and_the_full_set_stays_out():
    cfg = _extract_cfg("pcst")
    assert cfg.get("manual_reviewed") is True             # set after --local's own member list was reviewed (2026-12-03)
    text = (Path(m.__file__).resolve().parents[2] / "fetch_config.yaml").read_text()
    block = text[text.index("\npcst:\n"):text.index("\nbass_2p_boutons:\n")]
    assert "MEMBER REVIEW 2026-12-03" in block and "27 keep / 0 skip" in block
    for name in ["pcst_subsets_processed/", "pcst_subsets_processed/DATA_LICENSE", "README_PCST.md",
                 "PCST_subsets_processed.tar.gz"] + [f"pcst_subsets_processed/{c}.sav" for c in condition_names()]:
        assert not _excluded(name, cfg["exclude"]), name
    for name in ("PCST.tar.gz", "forced_cell_shape/001_ecc-0-05_rand-0-10_perlin-2/x.mat", "mefs.tar.gz", "README_mefs.md",
                 "mefs/x.png", "pcst_subsets_processed/test/x.sav", "__MACOSX/._x", "pcst_subsets_processed/.DS_Store"):
        assert _excluded(name, cfg["exclude"]), name


# ---- the index reader -----------------------------------------------------------------------------------------------------
def test_index_reader_reads_the_real_layout_without_torch():
    idents = [f"001_ecc-0-05_rand-0-10_perlin-2_{n:05d}" for n in (9118, 1506, 4250)]
    obj = m.read_index(index_pickle(3, 128, idents))
    images, m1, m2, names = obj
    assert images.shape == (3, 3, 128, 128) and images.stride == (49152, 16384, 128, 1)
    assert (images.storage.key, images.storage.dtype, images.storage.numel) == ("0", "uint8", 3 * 49152)
    assert m1.shape == m2.shape == (3, 1, 128, 128) and (m1.storage.key, m2.storage.key) == ("1", "2")
    assert names.dtype == np.dtype("<U37") and names.tolist() == idents


@pytest.mark.parametrize("module,name", [("os", "system"), ("builtins", "eval"), ("torch", "load"), ("numpy", "load")])
def test_index_reader_refuses_any_other_global(module, name):
    bad = b"\x80\x02" + _g(module, name) + _u("echo hi") + b"\x85R."
    with pytest.raises(AdapterError, match="does not resolve"):
        m.read_index(bad)


def test_index_reader_refuses_object_arrays():
    pkl = index_pickle(2, 4, ["a", "b"]).replace(_u("U1"), _u("O8"))
    with pytest.raises(AdapterError):
        m.read_index(pkl)


# ---- the adapter on a synthetic release --------------------------------------------------------------------------------------
def test_parameter_entries_label_every_condition_and_share_cells_and_sides(tmp_path):
    raw = make_raw(tmp_path)
    per = {}
    for eid in IDS[:3]:
        recs, st = run(eid, raw)
        assert len(recs) == 27 * 3 and st["conditions"] == 27 and st["cells_selected"] == 3
        per[eid] = recs
        groups = Counter(r["group"] for r in recs)
        assert set(groups.values()) == {27} and all(g.startswith("cell") for g in groups)
        assert all(len({r["split"] for r in recs if r["group"] == g}) == 1 for g in groups)
        assert all(r["official_split"] == "train" and Path(r["image"]).is_file() for r in recs)
        assert all(r["size"] == [S, S] for r in recs)
    ecc = Counter(r["labels"][0] for r in per["pcst_eccentricity"])
    assert ecc == {"eccentricity 0.05": 27, "eccentricity 0.6": 27, "eccentricity 0.8": 27}
    rnd = {r["condition"]: r["labels"][0] for r in per["pcst_contour_randomness"]}
    assert rnd["027_ecc-0-80_rand-0-40_perlin-6"] == "cell randomness 0.4"
    assert {r["condition"]: r["labels"][0] for r in per["pcst_texture_scale"]}["002_ecc-0-05_rand-0-10_perlin-4"] == \
        "Perlin length scale 4"
    sides = [{r["group"]: r["split"] for r in recs} for recs in per.values()]
    assert sides[0] == sides[1] == sides[2]                                 # one side per cell in every entry
    img = np.asarray(Image.open(per["pcst_eccentricity"][0]["image"]))
    assert img.shape == (S, S, 3) and img.dtype == np.uint8


def test_selected_cells_follow_the_identifiers_not_the_row_order(tmp_path):
    raw = make_raw(tmp_path)
    recs, _ = run("pcst_eccentricity", raw)
    chosen = sorted({r["cell_number"] for r in recs})
    assert chosen == m.select_numbers(set(range(1, N + 1)), 3)
    a = next(r for r in recs if r["condition"] == "001_ecc-0-05_rand-0-10_perlin-2" and r["cell_number"] == chosen[0])
    b = next(r for r in recs if r["condition"] == "002_ecc-0-05_rand-0-10_perlin-4" and r["cell_number"] == chosen[0])
    assert a["relpath"].endswith(f"#001_ecc-0-05_rand-0-10_perlin-2_{chosen[0]:05d}")
    assert a["group"] == b["group"] == f"cell{chosen[0]:05d}"


@pytest.mark.parametrize("fg", [1, 255])
def test_masks_entry_writes_cytoplasm_and_nucleus_maps(tmp_path, fg):
    raw = make_raw(tmp_path, fg=fg)
    recs, st = run("pcst_cell_nucleus", raw)
    assert len(recs) == 27 * 3 and st["cell_mask_covers_nucleus"] == 27 * 3
    r = recs[0]
    lm = np.asarray(Image.open(r["mask"]))
    assert set(np.unique(lm).tolist()) == {0, 1, 2} and r["mask_values"] == {"1": "cytoplasm", "2": "nucleus"}
    assert r["mask_labels"] == ["cytoplasm", "nucleus"] and sorted(r["box_labels"]) == ["cytoplasm", "nucleus"]
    assert r["detection_ok"] and (lm == 2).sum() == 4
    nb = r["boxes"][r["box_labels"].index("nucleus")]
    assert nb == [5.0, 5.0, 2.0, 2.0]


def test_a_cytoplasm_only_cell_mask_gives_the_same_map(tmp_path):
    raw = make_raw(tmp_path)
    base = raw / "pcst_subsets_processed"
    for p in base.glob("*.sav"):                                          # cell mask without the nucleus pixels
        cond = p.stem
        with zipfile.ZipFile(p) as z:
            pkl, imgs = z.read(f"{cond}/data.pkl"), np.frombuffer(z.read(f"{cond}/data/0"), np.uint8)
            cell = np.frombuffer(z.read(f"{cond}/data/1"), np.uint8).copy()
            nuc = np.frombuffer(z.read(f"{cond}/data/2"), np.uint8)
        cell[nuc > 0] = 0
        p.unlink()
        write_sav(p, cond, imgs.reshape(N, 3, S, S), cell.reshape(N, 1, S, S), nuc.reshape(N, 1, S, S), [], pkl=pkl)
    recs, st = run("pcst_cell_nucleus", raw)
    assert st["cell_mask_excludes_nucleus"] == 27 * 3
    lm = np.asarray(Image.open(recs[0]["mask"]))
    assert set(np.unique(lm).tolist()) == {0, 1, 2} and (lm == 2).sum() == 4


def test_reversed_mask_order_stops_the_run(tmp_path):
    raw = make_raw(tmp_path, swap_masks=True)
    with pytest.raises(AdapterError, match="reversed"):
        run("pcst_cell_nucleus", raw)
    recs, _ = run("pcst_cell_nucleus", raw, mask_order=["nucleus", "cell"])
    assert len(recs) == 27 * 3


def rewrite_masks(raw: Path, fn) -> None:
    """Replace the two mask tensors of every condition file: (cell, nuc) -> fn(cell, nuc), arrays (N, 1, S, S) uint8."""
    for p in (raw / "pcst_subsets_processed").glob("*.sav"):
        cond = p.stem
        with zipfile.ZipFile(p) as z:
            pkl, imgs = z.read(f"{cond}/data.pkl"), np.frombuffer(z.read(f"{cond}/data/0"), np.uint8)
            cell = np.frombuffer(z.read(f"{cond}/data/1"), np.uint8).reshape(N, 1, S, S).copy()
            nuc = np.frombuffer(z.read(f"{cond}/data/2"), np.uint8).reshape(N, 1, S, S).copy()
        cell, nuc = fn(cell, nuc)
        p.unlink()
        write_sav(p, cond, imgs.reshape(N, 3, S, S), cell, nuc, [], pkl=pkl)


def soften(mask: np.ndarray) -> np.ndarray:
    """A 0/255 mask with the levels a 4x bilinear resize leaves at its edge (the release's encoding): its own border pixels
    191, the ring outside it 64, and one ring pixel 128 (half coverage, so inside after thresholding)."""
    from scipy import ndimage
    out = mask.copy()
    for i in range(mask.shape[0]):
        fg = mask[i, 0] > 0
        border = fg & ~ndimage.binary_erosion(fg)
        ring = ndimage.binary_dilation(fg) & ~fg
        out[i, 0][border] = 191
        out[i, 0][ring] = 64
        ys, xs = np.nonzero(ring & ndimage.binary_dilation(fg, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])))
        out[i, 0][ys[0], xs[0]] = 128
    return out


def test_soft_masks_are_read_at_half_coverage(tmp_path):
    raw = make_raw(tmp_path, fg=255)
    hard = [np.asarray(Image.open(r["mask"])) for r in run("pcst_cell_nucleus", raw)[0]]   # read now: the paths are reused
    rewrite_masks(raw, lambda c, n: (soften(c), soften(n)))
    recs, st = run("pcst_cell_nucleus", raw)
    assert st["masks_soft"] == 27 * 3 and st["masks_identical"] == 0 and len(recs) == len(hard)
    for la, b in zip(hard, recs):
        lb = np.asarray(Image.open(b["mask"]))
        assert (lb == 2).sum() == (la == 2).sum() + 1                       # the nucleus gains its one 128 pixel
        assert (lb > 0).sum() == (la > 0).sum() + 1                         # the cell too; 64 (below half) stays out
    for eid in IDS[:3]:                                                     # parameter entries only check the masks
        assert run(eid, raw)[1]["masks_soft"] == 27 * 3


def test_identical_mask_tensors_stop_the_masks_entry_only(tmp_path):
    """The release holds the cell mask in both tensors (all 27 files, 2026-12-03/04): no nucleus mask, so
    pcst_cell_nucleus cannot be built, while the parameter entries, which use no mask, are unaffected."""
    raw = make_raw(tmp_path, fg=255)
    rewrite_masks(raw, lambda c, n: (soften(c), soften(c)))
    with pytest.raises(AdapterError, match="identical"):
        run("pcst_cell_nucleus", raw)
    for eid in IDS[:3]:
        recs, st = run(eid, raw)
        assert len(recs) == 27 * 3 and st["masks_identical"] == 27 * 3 and all(r.get("mask") is None for r in recs)


@pytest.mark.parametrize("problem", ["levels", "empty"])
def test_other_mask_values_or_an_empty_mask_stop_every_entry(tmp_path, problem):
    raw = make_raw(tmp_path, fg=255)
    if problem == "levels":                                                 # 100 is no bilinear level of a 0 / 255 mask
        rewrite_masks(raw, lambda c, n: (np.where(c > 0, 100, 0).astype(np.uint8), n))
    else:
        rewrite_masks(raw, lambda c, n: (c, np.zeros_like(n)))
    for eid in IDS:
        with pytest.raises(AdapterError, match="expected a binary mask" if problem == "levels" else "empty mask"):
            run(eid, raw)


@pytest.mark.parametrize("status,ok", [("pending", False), ("read", True), ("absent", True), ("differs", False)])
def test_data_license_gate(tmp_path, status, ok):
    raw = make_raw(tmp_path)
    gate = {"status": status, "file": "DATA_LICENSE", "result": None if status == "pending" else "x", "user_decision": None}
    if ok:
        assert len(run("pcst_eccentricity", raw, data_license=gate)[0]) == 81
    else:
        with pytest.raises(AdapterError, match="DATA_LICENSE"):
            run("pcst_eccentricity", raw, data_license=gate)
    if status == "differs":
        gate["user_decision"] = "synthetic: the user accepts the stated terms"
        assert len(run("pcst_eccentricity", raw, data_license=gate)[0]) == 81


def test_nothing_is_read_while_the_gate_is_pending(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    monkeypatch.setattr(m, "open_sav", lambda *a, **k: pytest.fail("a condition file was opened"))
    with pytest.raises(AdapterError, match="pending"):
        run("pcst_eccentricity", raw, data_license={"status": "pending", "result": None})


@pytest.mark.parametrize("problem", ["missing", "extra_file", "bad_name", "bad_level", "repeat", "rootfile", "identifiers",
                                     "values", "count", "shape"])
def test_layout_drift_raises(tmp_path, problem):
    conds = condition_names()
    over = {}
    if problem == "missing":
        raw = make_raw(tmp_path, conds=conds[:-1])
    elif problem == "bad_level":
        raw = make_raw(tmp_path, conds=conds[:-1] + ["027_ecc-0-80_rand-0-30_perlin-6"])
    elif problem == "repeat":
        raw = make_raw(tmp_path, conds=conds[:-1] + ["027_ecc-0-05_rand-0-10_perlin-2"])
    elif problem == "identifiers":
        raw = make_raw(tmp_path, numbers=[1, 1, 2, 3, 4, 5])
    else:
        raw = make_raw(tmp_path)
    base = raw / "pcst_subsets_processed"
    if problem == "extra_file":
        (base / "notes.txt").write_text("x")
    elif problem == "bad_name":
        (base / f"{conds[0]}.sav").rename(base / "001_ecc-0-05_rand-0-10.sav")
    elif problem == "rootfile":
        (raw / "README.md").write_text("x")
    elif problem == "values":
        with zipfile.ZipFile(base / f"{conds[0]}.sav") as z:
            pkl, imgs = z.read(f"{conds[0]}/data.pkl"), z.read(f"{conds[0]}/data/0")
            cell = np.frombuffer(z.read(f"{conds[0]}/data/1"), np.uint8).copy()
            nuc = z.read(f"{conds[0]}/data/2")
        cell[cell > 0] = 7
        (base / f"{conds[0]}.sav").unlink()
        write_sav(base / f"{conds[0]}.sav", conds[0], np.frombuffer(imgs, np.uint8).reshape(N, 3, S, S),
                  cell.reshape(N, 1, S, S), np.frombuffer(nuc, np.uint8).reshape(N, 1, S, S), [], pkl=pkl)
    elif problem == "count":
        over = {"expected_cells": N + 1}
    elif problem == "shape":
        over = {"image_size": S * 2}
    with pytest.raises(AdapterError):
        run("pcst_eccentricity" if problem != "values" else "pcst_cell_nucleus", raw, **over)


def test_the_data_licence_file_may_sit_beside_the_condition_files(tmp_path):
    raw = make_raw(tmp_path)
    (raw / "pcst_subsets_processed" / "DATA_LICENSE").write_text("Attribution-ShareAlike 4.0 International\n")
    assert len(run("pcst_eccentricity", raw)[0]) == 81


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    e = entry("pcst_eccentricity")
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "check_layout", lambda *a, **k: pytest.fail("the layout was read"))
    assert list(iter_dataset(e, raw, tmp_path / "work", Counter(), source="raw")) == []


RAW = raw_dir(E["pcst_eccentricity"])


@pytest.mark.skipif(not raw_available(RAW) or not (RAW / "pcst_subsets_processed").is_dir(), reason="PCST raw not on disk")
def test_real_layout_and_first_index():
    conds = m.check_layout(RAW, "pcst_subsets_processed", LEVELS)
    first = sorted(conds)[0]
    sav = m.open_sav(conds[first][0], first, 15000, 128)
    assert len(sav.names) == 15000 and all(str(n).startswith(first) for n in sav.names[:10])


# ---- the compact caches of the build (numbers only; no image is shown) ------------------------------------------------
CACHES = {eid: compact_root() / eid for eid in IDS[:3]}


@pytest.mark.skipif(not all((c / "records.jsonl").is_file() for c in CACHES.values()), reason="PCST caches not built")
def test_real_caches_match_verified_counts():
    sides, images = [], []
    for eid, cache in CACHES.items():
        vc = E[eid]["adapter_args"]["verified_counts"]
        recs = [json.loads(x) for x in (cache / "records.jsonl").read_text().splitlines()]
        man = json.loads((cache / "manifest.json").read_text())
        assert man["config_hash"] == compact_config_hash(E[eid]) and man["n_errors"] == 0
        assert man["verified"]["ok"] is True
        assert dict(Counter(r["split"] for r in recs)) == vc["records"]
        groups = {s: {r["group"] for r in recs if r["split"] == s} for s in vc["records"]}
        assert {s: len(g) for s, g in groups.items()} == vc["groups"] and not groups["train"] & groups["holdout"]
        for lab in E[eid]["labels"]:
            assert dict(Counter(r["split"] for r in recs if r["labels"] == [lab["native"]])) == vc[lab["native"]]
        assert len({r["condition"] for r in recs}) == 27 and {r["official_split"] for r in recs} == {"train"}
        assert Counter(Counter(r["group"] for r in recs).values()) == {27: 100}   # each selected cell in all 27 conditions
        sides.append({r["group"]: r["split"] for r in recs})
        images.append(sorted(hashlib.sha256((cache / r["image"]).read_bytes()).hexdigest() for r in recs))
    assert sides[0] == sides[1] == sides[2]                                 # the same cells held out in every entry
    assert images[0] == images[1] == images[2] and len(set(images[0])) == 2700      # the same 2,700 distinct images
