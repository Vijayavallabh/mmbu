"""KPIs 2024 (kpis2024_glomeruli, kpis2024_mouse_model): the member-review rules on the archive's real member names (all
10,662 training members pass, no held-out case or WSI-level member), the cell helpers (held-out-case pattern, mouse ids,
cell versions of overlapping patches, mask components, tissue), the adapter on a synthetic release (shared overlap cells,
specks, border glomeruli, black padding, a three-frame case, a conflicting-label cluster, the mouse-model cap, the layout
guards), the registry entries and ledger approvals, and skipif-guarded checks on the real extracted archive (per-class
counts, holdout mouse, nothing from the validation or testing release on disk)."""
import copy
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import kpis2024 as k
from data_engine.download import _excluded, _extract_cfg
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger

GLOM = yaml.safe_load((DATASETS / "kpis2024_glomeruli.yaml").read_text())
MOUSE = yaml.safe_load((DATASETS / "kpis2024_mouse_model.yaml").read_text())
REAL_RAW = Path("/home/prachh/work/mmbu/raw/kpis2024")
MEMBERS = REAL_RAW / "_downloads" / "Training_Data_Task1_patch_level.zip.members.txt"
HELD_OUT = GLOM["adapter_args"]["held_out_cases"]


# ---- member review (fetch_config kpis2024.extract) ---------------------------------------------------------------------
FORMERLY_SKIPPED = [   # training patches the first, unanchored '*12_174*' glob skipped (coordinates '_13312_17408_')
    "train/56Nx/12_117/img/56Nx_12_117_421_13312_17408_img.jpg", "train/56Nx/12_117/mask/56Nx_12_117_421_13312_17408_mask.jpg",
    "train/DN/11_358/img/11-358_387_13312_17408_img.jpg", "train/DN/11_356/mask/11-356_353_13312_17408_mask.jpg",
    "train/DN/11_370/img/DN_11_370_353_13312_17408_img.jpg", "train/normal/normal_F2/img/normal_F2_387_13312_17408_img.jpg",
    "train/normal/normal_F4/mask/normal_F4_353_13312_17408_mask.jpg", "train/NEP25/08_471_02/img/08_471_02_370_13312_17408_img.jpg",
    "train/NEP25/08_474_02/mask/08_474_02_438_13312_17408_mask.jpg", "train/NEP25/08_368_03/img/08_368_03_370_13312_17408_img.jpg",
]


def test_member_rules_keep_training_members_and_skip_held_out_cases():
    cfg = _extract_cfg("kpis2024")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    assert not [n for n in FORMERLY_SKIPPED if _excluded(n, excl)]
    assert not _excluded("Training_Data_Task1_patch_level.zip", excl)
    for case in HELD_OUT:
        for c in {case, case.replace("-", "_")}:
            grp = "normal" if c.startswith("normal") else "NEP25"
            for name in (f"train/{grp}/{c}/img/{c}_5_1024_2048_img.jpg", f"train/56Nx/{c}/mask/56Nx_{c}_5_1024_2048_mask.jpg",
                         f"train/DN/x/img/DN_{c}_5_1024_2048_img.jpg", f"{c}_patch_0001.jpg", f"val/{c}/img/a.jpg"):
                assert _excluded(name, excl), name
    for name in ("Task2_WSI_level/56Nx/12-116_wsi.tiff", "Validation_Data_Task1_patch_level.zip",
                 "Test_Data_Task1_patch_level.zip", "KPIs24 Testing Data/x.jpg", "__MACOSX/x"):
        assert _excluded(name, excl), name


@pytest.mark.skipif(not MEMBERS.exists(), reason="KPIs member list not on disk")
def test_real_member_list_all_training_members_pass():
    excl = _extract_cfg("kpis2024")["exclude"]
    rows = [line.rstrip("\n").split("\t") for line in MEMBERS.read_text().splitlines() if not line.startswith("#")]
    names = [r[2] for r in rows]
    assert len(names) == 10662 and not [n for n in names if _excluded(n, excl)]
    assert all(n.startswith("train/") for n in names)
    assert Counter(n.split("/")[3] for n in names) == {"img": 5331, "mask": 5331}
    cases = {tuple(n.split("/")[1:3]) for n in names}
    assert cases == {(g, c) for g, cs in GLOM["adapter_args"]["train_cases"].items() for c in cs}
    held = k.held_out_pattern(HELD_OUT)
    assert not [n for n in names if any(held.search(part) for part in n.split("/"))]


# ---- helpers -------------------------------------------------------------------------------------------------------------
def test_held_out_pattern_is_digit_anchored():
    pat = k.held_out_pattern(HELD_OUT)
    for s in ("12_174", "12-174", "x/12_173/y", "DN_11_359_3_1024_0_img.jpg", "18-580_wsi.tiff", "normal_M1",
              "normal_M1_3_0_0_img.jpg", "normal_M1574"):
        assert pat.search(s), s
    for s in ("56Nx_12_117_421_13312_17408_img.jpg", "112_1740", "normal_F1576", "normal_F1", "08_368_01", "12_116"):
        assert not pat.search(s), s


def test_mouse_of():
    assert k.mouse_of("08_368_02") == "08-368" and k.mouse_of("12_116") == "12-116" and k.mouse_of("11-358") == "11-358"
    assert k.mouse_of("normal_F1576") == "normal_F1576"
    with pytest.raises(AdapterError):
        k.mouse_of("normal_M1")


def test_cell_versions_merge_identical_overlaps_and_split_conflicts():
    rng = np.random.default_rng(0)
    canvas = rng.integers(0, 255, (256, 384), dtype=np.int16)          # a 3072 x 2048 slide at 1/8 scale
    other = rng.integers(0, 255, (256, 256), dtype=np.int16)
    smalls = {"a": canvas[:, 0:256], "b": canvas[:, 128:384], "c": other}
    cells = k.cell_versions([("a", 0, 0), ("b", 1024, 0)], smalls, 1024, 1.0)
    assert len(cells) == 6 and not any(c["conflict"] for c in cells)
    shared = [c for c in cells if c["cx"] == 1024]
    assert len(shared) == 2 and all(c["n_views"] == 2 and c["src"] == "a" and c["ox"] == 1024 for c in shared)
    cells = k.cell_versions([("a", 0, 0), ("b", 1024, 0), ("c", 0, 0)], smalls, 1024, 1.0)
    by = Counter((c["cx"], c["cy"]) for c in cells)
    assert by == {(0, 0): 2, (1024, 0): 2, (0, 1024): 2, (1024, 1024): 2, (2048, 0): 1, (2048, 1024): 1}
    assert {c["src"] for c in cells if c["v"] == 1} == {"c"}


def test_mask_fields_specks_border_and_count():
    m = np.zeros((1024, 1024), bool)
    yy, xx = np.mgrid[0:1024, 0:1024]
    m |= (yy - 300) ** 2 + (xx - 300) ** 2 < 120 ** 2               # whole glomerulus
    m |= (yy - 900) ** 2 + (xx - 900) ** 2 < 6 ** 2                 # speck (< min_area at the record scale)
    clean, boxes, n, touching, specks = k.mask_fields(m, 2, 400)
    assert clean.shape == (512, 512) and n == 1 and not touching and specks == 1 and clean.max() == 1
    x, y, w, h = boxes[0]
    assert abs(x - 90) <= 1 and abs(y - 90) <= 1 and abs(w - 120) <= 2 and abs(h - 120) <= 2
    m |= (yy - 500) ** 2 + (xx - 1023) ** 2 < 100 ** 2              # cut by the right border
    _, boxes, n, touching, _ = k.mask_fields(m, 2, 400)
    assert n == 2 and touching


def test_tissue_fractions():
    a = np.zeros((10, 10, 3), np.uint8)
    a[:5] = (200, 120, 190)                                          # PAS pink: saturated
    a[5:8] = (212, 208, 214)                                         # glass
    tissue, black = k.tissue_fractions(a)
    assert tissue == 0.5 and black == pytest.approx(0.2)


# ---- adapter on a synthetic release --------------------------------------------------------------------------------------
CASES = {"56Nx": "12_116", "DN": "11_356", "NEP25": "08_368_01", "normal": "normal_F1"}
PREFIX = {"56Nx": "56Nx_12_116", "DN": "11-356", "NEP25": "08_368_01", "normal": "normal_F1"}


def _canvas(seed: int, w: int = 3072, h: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """A pink 'tissue' slide with a distinct smooth texture per seed, three glomeruli (one cut by the cell border at
    x = 2048) and a mask speck; returns (RGB, mask)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (h // 128, w // 128, 3)).astype(np.uint8)
    tex = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)).astype(np.int32)
    rgb = np.clip(np.stack([150 + tex[..., 0] // 3, 70 + tex[..., 1] // 3, 150 + tex[..., 2] // 3], -1), 0, 255).astype(np.uint8)
    img, mask = Image.fromarray(rgb), Image.new("L", (w, h), 0)
    di, dm = ImageDraw.Draw(img), ImageDraw.Draw(mask)
    for cx, cy, r in ((512, 512, 150), (2048, 600, 150), (1536, 1536, 150), (300, 1800, 6)):
        di.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(110, 40, 120))
        dm.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return np.asarray(img), np.asarray(mask)


def _write_case(raw: Path, group: str, case: str, prefix: str, rgb: np.ndarray, mask: np.ndarray, coords, start: int = 1):
    for i, (x, y) in enumerate(coords, start):
        for kind, arr in (("img", rgb), ("mask", mask)):
            d = raw / "train" / group / case / kind
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr[y:y + 2048, x:x + 2048]).save(d / f"{prefix}_{i}_{x}_{y}_{kind}.jpg", quality=95)


def make_raw(tmp: Path) -> Path:
    raw = tmp / "kpis2024"
    for seed, (grp, case) in enumerate(CASES.items(), 1):
        rgb, mask = _canvas(seed)
        _write_case(raw, grp, case, PREFIX[grp], rgb, mask, [(0, 0), (1024, 0)])
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "Training_Data_Task1_patch_level.zip").write_bytes(b"x")
    return raw


def _entry(base: dict, **args) -> dict:
    e = copy.deepcopy(base)
    e["adapter_args"].update({"train_cases": {g: [c] for g, c in CASES.items()}, "expected_patches": 8, "workers": 1,
                              **args})
    return e


def _run(raw: Path, entry: dict):
    st = Counter()
    recs = list(iter_dataset(entry, raw, raw.parent / "work", st, source="raw"))
    return recs, st


def test_glomeruli_records_on_shared_cells(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, _entry(GLOM))
    assert st["cell_positions"] == 4 * 6 and st["cell_versions"] == 24 and st["mask_specks_removed"] == 4
    assert not st.get("invalid_records") and st["conflicting_label_clusters"] == 0 and st["groups"] == 4
    assert len(recs) == 4 * 4                                        # per case: (0,0), (1024,0), (2048,0), (1024,1024)
    by = {(r["case"], tuple(r["cell_xy"])): r for r in recs}
    a = by[("12_116", (0, 0))]
    assert a["count"] == 1 and a["boxes"] and a["box_labels"] == ["glomerulus"] and a["mask_labels"] == ["glomerulus"]
    assert a["mask_values"] == {"1": "glomerulus"} and a["size"] == [512, 512] and a["detection_ok"] is True
    assert a["group"] == "12-116" and a["official_split"] == "train" and a["relpath"].endswith("_1_0_0_img.jpg#x0_y0")
    assert by[("12_116", (1024, 0))]["count"] is None and by[("12_116", (2048, 0))]["count"] is None
    assert by[("12_116", (1024, 0))]["source_patch"] == "56Nx_12_116_1_0_0_img.jpg"      # the shared cell, cut once
    assert by[("08_368_01", (1024, 1024))]["group"] == "08-368" and by[("11_356", (0, 0))]["group"] == "11-356"
    with Image.open(a["image"]) as im:
        assert im.size == (512, 512) and im.mode == "RGB"
    assert np.asarray(Image.open(a["mask"])).max() == 1
    assert {r["split"] for r in recs} <= {"train", "holdout"}
    # cache reuse: a second run reads the per-case JSONs
    _, st2 = _run(raw, _entry(GLOM))
    assert st2["case_cache_hits"] == 4


def test_mouse_model_records_cap_and_labels(tmp_path):
    raw = make_raw(tmp_path)
    recs, st = _run(raw, _entry(MOUSE, max_per_mouse=3))
    assert len(recs) == 4 * 3 and st["mouse_model_cells_capped"] == 4 * 3
    assert Counter(r["labels"][0] for r in recs) == {"56Nx": 3, "DN": 3, "NEP25": 3, "normal": 3}
    for case in CASES.values():                                     # whole-glomerulus cells come first
        cells = {tuple(r["cell_xy"]) for r in recs if r["case"] == case}
        assert {(0, 0), (1024, 1024)} <= cells
    assert all(not r.get("boxes") and r["mask"] is None for r in recs)
    glom, _ = _run(raw, _entry(GLOM))
    side = {r["group"]: r["split"] for r in glom}
    assert all(side[r["group"]] == r["split"] for r in recs)        # same mice held out in both entries


def test_black_padding_cells_are_dropped(tmp_path):
    raw = make_raw(tmp_path)
    rgb, mask = _canvas(1)
    rgb = rgb.copy()
    rgb[0:300, 0:300] = 0                                           # unscanned corner in cell (0, 0)
    for p in (raw / "train" / "56Nx" / "12_116").rglob("*.jpg"):
        p.unlink()
    _write_case(raw, "56Nx", "12_116", PREFIX["56Nx"], rgb, mask, [(0, 0), (1024, 0)])
    recs, st = _run(raw, _entry(GLOM))
    assert st["skip:cell_black_padding"] == 1
    assert ("12_116", (0, 0)) not in {(r["case"], tuple(r["cell_xy"])) for r in recs}


def test_three_frames_in_one_case_give_cell_versions(tmp_path):
    raw = make_raw(tmp_path)
    rgb, mask = _canvas(9)                                          # another frame of 08_368_01 at the same coordinates
    _write_case(raw, "NEP25", "08_368_01", PREFIX["NEP25"], rgb, mask, [(0, 0)], start=7)
    recs, st = _run(raw, _entry(GLOM, expected_patches=9))
    assert st["cell_positions_with_conflicting_views"] == 4 and st["cell_versions"] == 24 + 4
    conflict = [r for r in recs if r["frame_conflict"]]
    assert {r["source_patch"] for r in conflict} >= {"08_368_01_7_0_0_img.jpg", "08_368_01_1_0_0_img.jpg"}
    assert len({r["relpath"] for r in recs}) == len(recs)


def test_conflicting_label_cluster_is_dropped_and_counted(tmp_path):
    raw = make_raw(tmp_path)
    rgb, mask = _canvas(1)                                          # the 56Nx slide filed again as DN case 11_356
    for p in (raw / "train" / "DN" / "11_356").rglob("*.jpg"):
        p.unlink()
    _write_case(raw, "DN", "11_356", PREFIX["DN"], rgb, mask, [(0, 0), (1024, 0)])
    for base in (GLOM, MOUSE):
        recs, st = _run(raw, _entry(base))
        assert st["conflicting_label_clusters"] == 6 and st["skip:conflicting_label_cluster"] == 12
        assert not {r["case"] for r in recs} & {"12_116", "11_356"}
        assert st["groups"] == 3                                    # the two mice joined into one group


@pytest.mark.parametrize("damage", ["held_out_folder", "never_open_file", "unknown_case", "no_mask", "count", "bad_name",
                                    "stray_top"])
def test_layout_drift_raises(tmp_path, damage):
    raw = make_raw(tmp_path)
    case = raw / "train" / "DN" / "11_356"
    if damage == "held_out_folder":
        (raw / "train" / "DN" / "11_359").mkdir()
    elif damage == "never_open_file":
        (raw / "_downloads" / "Validation_Data_Task1_patch_level.zip").write_bytes(b"x")
    elif damage == "unknown_case":
        (raw / "train" / "DN" / "11_999").mkdir()
    elif damage == "no_mask":
        next((case / "mask").iterdir()).unlink()
    elif damage == "count":
        next((case / "img").iterdir()).unlink()
        next((case / "mask").iterdir()).unlink()
    elif damage == "bad_name":
        p = next((case / "img").iterdir())
        p.rename(case / "img" / "patch.jpg")
    else:
        (raw / "Task2_extra").mkdir()
    with pytest.raises(AdapterError):
        _run(raw, _entry(GLOM))


def test_no_usable_split_reads_nothing(tmp_path):
    e = _entry(GLOM)
    e["split"]["use"] = ["val"]
    recs, st = _run(tmp_path / "missing_raw", e)
    assert not recs and st["skipped_split:train"] == 1


# ---- registry entries and ledger ---------------------------------------------------------------------------------------
def test_registry_entries():
    g, m = GLOM["adapter_args"], MOUSE["adapter_args"]
    for e in (GLOM, MOUSE):
        assert e["adapter"] == "custom" and e["source"]["download_group"] == "kpis2024" and e["split"]["use"] == ["train"]
        assert e["adapter_args"]["status"].startswith("VERIFIED") and "training_hold" not in e
        assert e["mmbu_source_risk"] == "nc_hidden_only" and e["license"]["tier"] == "B"
        assert e["source"]["download"][0]["md5"] == "d194c63d546c4537373d9f9d90b69a3c"
    assert g["mode"] == "glomeruli" and m["mode"] == "mouse_model"
    for key in ("tiling", "near_dup", "train_cases", "held_out_cases", "never_open", "expected_patches"):
        assert g[key] == m[key], key                                # one shared cell cache, the same guards
    assert g["expected_patches"] == 5331 and sum(len(v) for v in g["train_cases"].values()) == 30
    assert {kk: len(v) for kk, v in g["train_cases"].items()} == {"56Nx": 5, "DN": 5, "NEP25": 15, "normal": 5}
    assert "target_mpp" not in g and "target_mpp" not in m           # no per-group resampling
    assert {lab["native"] for lab in GLOM["labels"]} == {"glomerulus"}
    assert {lab["native"] for lab in MOUSE["labels"]} == set(m["label_values"].values()) == {"normal", "56Nx", "DN", "NEP25"}
    assert not set(g["held_out_cases"]) & {c.replace("_", "-") for cs in g["train_cases"].values() for c in cs}
    gv, mv = g["verified_counts"], m["verified_counts"]
    assert sum(gv["records"].values()) == sum(gv["records_per_group_folder"].values()) == 3876
    assert gv["cells"]["versions"] - gv["cells"]["positions"] == gv["cells"]["conflicting_positions"] == 44
    assert sum(sum(v.values()) for v in mv["records"].values()) == 1200 and gv["groups"] == mv["groups"] == 20


def test_ledger_rows_are_approved():
    rows = load_ledger()
    for eid in ("kpis2024_glomeruli", "kpis2024_mouse_model"):
        assert rows[eid]["status"] == "approved"
        assert_dataset_approved(eid)


# ---- real extracted archive --------------------------------------------------------------------------------------------
def _no_held_out_or_never_open_on_disk(raw: Path) -> None:
    held = k.held_out_pattern(HELD_OUT)
    never = GLOM["adapter_args"]["never_open"]
    for dirpath, dirnames, filenames in os.walk(raw):
        if "_derived" in Path(dirpath).relative_to(raw).parts[:1]:
            continue
        for name in dirnames + filenames:
            rel = (Path(dirpath) / name).relative_to(raw).as_posix()
            assert not held.search(name), rel
            assert not any(s in rel for s in never), rel
            assert not re.search(r"(?i)valid|testing|(^|/)test", rel), rel


@pytest.mark.skipif(not (REAL_RAW / "train").is_dir(), reason="KPIs training archive not extracted")
def test_real_archive_records():
    _no_held_out_or_never_open_on_disk(REAL_RAW)
    st = Counter()
    glom = list(iter_dataset(GLOM, REAL_RAW, None, st, source="raw"))
    assert not st.get("invalid_records") and st["patches"] == 5331 and st["cases"] == 30
    assert (st["cell_positions"], st["cell_versions"], st["cell_positions_with_conflicting_views"]) == (7594, 7638, 44)
    assert st["conflicting_label_clusters"] == 0 and st["near_dup_cross_mouse_links"] == 0 and st["groups"] == 20
    assert len(glom) == 3876 and Counter(r["split"] for r in glom) == {"train": 3605, "holdout": 271}
    assert Counter(r["group_folder"] for r in glom) == {"56Nx": 417, "DN": 560, "NEP25": 1524, "normal": 1375}
    assert Counter(r["group_folder"] for r in glom for _ in r["boxes"]) == {"56Nx": 532, "DN": 833, "NEP25": 2671,
                                                                           "normal": 2506}
    assert Counter(r["count"] for r in glom if r["count"]) == {1: 746, 2: 146, 3: 20, 4: 1}
    assert {r["group"] for r in glom if r["split"] == "holdout"} == {"normal_F3"}
    assert {r["official_split"] for r in glom} == {"train"} and all(r["relpath"].startswith("train/") for r in glom)
    st = Counter()
    mouse = list(iter_dataset(MOUSE, REAL_RAW, None, st, source="raw"))
    assert not st.get("invalid_records") and len(mouse) == 1200
    assert Counter((r["labels"][0], r["split"]) for r in mouse) == {("56Nx", "train"): 300, ("DN", "train"): 300,
                                                                     ("NEP25", "train"): 300, ("normal", "train"): 240,
                                                                     ("normal", "holdout"): 60}
    assert set(Counter(r["mouse"] for r in mouse).values()) == {60}
    side = {r["group"]: r["split"] for r in glom}
    assert all(side[r["group"]] == r["split"] for r in mouse)
