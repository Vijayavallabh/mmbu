"""FOCUS (focus_fetal_heart) on a synthetic training folder and synthetic FETAL_PLANES_DB compact caches: masks vs
ellipses, the label map (heart painted over the thorax), boxes from each structure's own mask, the FETAL_PLANES_DB
training match (group and side of the source patient, patients filed twice joined), unmatched images (own group, train),
the folders that are never read, the guards, and the registry entry, fetch_config block and ledger row."""
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import focus_fetal_heart as m
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash
from tests.source_pool_helpers import first_group, texture, write_cache

E = yaml.safe_load((DATASETS / "focus_fetal_heart.yaml").read_text())
NS = "fetal_planes_db"
THORAX, HEART = (48.0, 36.0, 30.0, 22.0, 20.0), (52.0, 34.0, 12.0, 8.0, 60.0)     # cx cy a b angle


@pytest.fixture()
def pool(tmp_path, monkeypatch):
    """FETAL_PLANES_DB training caches: a held-out patient, a patient filed twice (7 and 19, one identical image) and
    filler patients."""
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    held = first_group(NS, "holdout")
    seven, nineteen = "7", "19"
    sides = {seven: "train", nineteen: "train"}
    dup = texture(700)
    plane = [(f"Images/Patient{int(held):05d}_Plane6_1_of_1.png", held, texture(100), ["Fetal thorax"]),
             ("Images/Patient00007_Plane6_1_of_2.png", seven, dup, ["Fetal thorax"]),
             ("Images/Patient00019_Plane6_2_of_2.png", nineteen, dup, ["Fetal thorax"])]
    plane += [(f"Images/Patient{900 + i:05d}_Plane6_1_of_1.png", str(900 + i), texture(900 + i), ["Fetal thorax"])
              for i in range(4)]
    for g in {g for _, g, _, _ in plane}:
        sides.setdefault(g, None)
    imgs = write_cache(tmp_path / "compact", "fetal_planes_db_plane", plane, NS,
                       sides={k: v for k, v in sides.items() if v})
    write_cache(tmp_path / "compact", "fetal_planes_db_brain_plane", [], NS)
    return {"held": held, "imgs": imgs}


def write_case(root: Path, stem: str, img: Image.Image, thorax=THORAX, heart=HEART, labels=("cardiac", "thorax"),
               shift_mask: int = 0):
    for sub in ("images", "annfiles_ellipse", "annfiles_mask", "annfiles_rectangle"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    img.save(root / "images" / f"{stem}.png")
    w, h = img.size
    lines = []
    for lab, e in zip(labels, (heart, thorax)):
        lines.append(" ".join(f"{v:.1f}" for v in e) + f" {lab}")
        mk = m.ellipse_mask(w, h, *e)
        if shift_mask:
            mk = np.roll(mk, shift_mask, axis=1)
        Image.fromarray(np.repeat((mk * 255).astype(np.uint8)[..., None], 3, axis=2)).save(
            root / "annfiles_mask" / f"{stem}-{lab}.png")
    (root / "annfiles_ellipse" / f"{stem}.txt").write_text("\n".join(lines))
    (root / "annfiles_rectangle" / f"{stem}.txt").write_text("0 0 1 0 1 1 0 1 cardiac 0\n")


def make_raw(tmp: Path, pool: dict, **case_kw) -> Path:
    raw = tmp / "raw"
    imgs = pool["imgs"]
    held = pool["held"]
    write_case(raw / "training", "001", Image.open(imgs[f"Images/Patient{int(held):05d}_Plane6_1_of_1.png"]))
    write_case(raw / "training", "002", Image.open(imgs["Images/Patient00019_Plane6_2_of_2.png"]))
    write_case(raw / "training", "003", texture(5), **case_kw)
    (raw / "validation" / "images").mkdir(parents=True)
    (raw / "validation" / "images" / "201.png").mkdir()          # never opened (a directory would raise if it were)
    return raw


def entry(**args) -> dict:
    e = copy.deepcopy(E)
    e["adapter_args"].update({"expected_counts": {"images": 3, "matched": 2}, "workers": 1}, **args)
    return e


def test_records_masks_boxes_and_sides(tmp_path, pool):
    raw = make_raw(tmp_path, pool)
    st = Counter()
    recs = {r["relpath"]: r for r in iter_dataset(entry(), raw, tmp_path / "work", st, source="raw")}
    assert sorted(recs) == [f"training/images/00{i}.png" for i in (1, 2, 3)] and st["never_read_folder:validation"] == 1
    r1, r2, r3 = (recs[f"training/images/00{i}.png"] for i in (1, 2, 3))
    assert (r1["group"], r1["split"]) == (f"{NS}:{pool['held']}", "holdout") and r1["source_distance"] == 0.0
    assert (r2["group"], r2["split"]) == (f"{NS}:7", "train")        # filed under 7 and 19: the smaller id
    assert (r3["group"], r3["split"]) == ("focus_fetal_heart:003", "train") and "source_distance" not in r3
    assert st["fpdb_training_match"] == 2 and st["skip:no_training_match"] == 1 and st["unmatched_own_group"] == 1
    assert st[f"pool:{NS}:cross_group_links"] == 1 and st[f"pool:{NS}:straddling_components"] == 0
    lm = np.asarray(Image.open(r1["mask"]))
    w, h = r1["size"]
    heart, thorax = m.ellipse_mask(w, h, *HEART), m.ellipse_mask(w, h, *THORAX)
    assert (lm == 2).sum() == heart.sum() and ((lm == 1) | (lm == 2)).sum() == thorax.sum()
    assert r1["mask_values"] == {"1": "thorax", "2": "cardiac"} and r1["mask_labels"] == ["cardiac", "thorax"]
    assert r1["box_labels"] == ["cardiac", "thorax"] and r1["boxes"][1] == m.extent(thorax) and r1["labels"] == []


def test_namespace_or_fraction_mismatch_raises(tmp_path, pool):
    raw = make_raw(tmp_path, pool)
    with pytest.raises(AdapterError, match="holdout_namespace"):
        list(iter_dataset(entry(source_holdout_frac=1.0), raw, tmp_path / "work", Counter(), source="raw"))


@pytest.mark.parametrize("breakage", ["mask_shift", "label", "outside", "missing_mask", "counts", "no_pool"])
def test_guards(tmp_path, pool, breakage, monkeypatch):
    kw, args = {}, {}
    if breakage == "mask_shift":
        kw["shift_mask"] = 6
    elif breakage == "label":
        kw["labels"] = ("cardiac", "thoracic")
    elif breakage == "outside":
        kw["heart"] = (80.0, 10.0, 12.0, 8.0, 0.0)
    elif breakage == "counts":
        args["expected_counts"] = {"images": 3, "matched": 3}
    raw = make_raw(tmp_path, pool, **kw)
    if breakage == "missing_mask":
        (raw / "training" / "annfiles_mask" / "003-cardiac.png").unlink()
    if breakage == "no_pool":
        monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "nowhere"))
    with pytest.raises(AdapterError):
        list(iter_dataset(entry(**args), raw, tmp_path / "work", Counter(), source="raw"))


def test_registry_entry_config_and_ledger():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "focus_fetal_heart" == m.__name__.rsplit(".", 1)[1]
    assert {lab["native"] for lab in E["labels"]} == {"cardiac", "thorax"} == set(a["paint_order"])
    assert a["paint_order"] == ["thorax", "cardiac"] and a["root"] == "training" and a["holdout_frac"] == 0
    assert a["source_entries"] == ["fetal_planes_db_plane", "fetal_planes_db_brain_plane"]
    assert a["holdout_namespace"] == load_entries()["fetal_planes_db_plane"]["source"]["download_group"] == NS
    assert a["source_holdout_frac"] == 0.08 and a["max_match_dist"] == 0.10
    assert E["split"]["use"] == ["train"] and {t["type"] for t in E["tasks"]} == {"grounded_mask", "grounded_box", "detection"}
    x = load_config()["focus_fetal_heart"]["extract"]
    assert x["manual_reviewed"] is True and "val*" in x["exclude"] and "*test*" in x["exclude"]
    row = load_ledger()["focus_fetal_heart"]
    assert row["status"] == "approved" and row["terms_hash"] == terms_hash(load_entries()["focus_fetal_heart"])
    assert_dataset_approved("focus_fetal_heart")
