"""Fetal head biometry (fetal_head_biometry) on a synthetic release and synthetic FETAL_PLANES_DB / HC18 compact caches:
only images matched to a source TRAINING image are kept (stretched copies match; an unrelated image, a test image under a
training name and a name absent from the training pool are dropped), kept images take the source's group and side, the
CVAT shapes become a label map with CSP / LV over the brain and boxes from each shape's own region (rotation clockwise on
screen), the member-list builder (the diverse group's 'Test-Dataset' CVAT zip only when its XML names exactly the
group's images), the guards, and the registry entry, fetch_config block and ledger row."""
import copy
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import fetal_head_biometry as m
from data_engine.fetch_lists import fetal_head_biometry_members as B
from data_engine.fetchers import load_config
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_entries, load_ledger, terms_hash
from tests.source_pool_helpers import first_group, texture, write_cache

E = yaml.safe_load((DATASETS / "fetal_head_biometry.yaml").read_text())
SIZE = (192, 132)                                            # the release's stretch (959 x 661 in the real set)
SHAPES = [("ellipse", "Brain", {"cx": 96, "cy": 66, "rx": 60, "ry": 40, "rotation": 30}),
          ("box", "CSP", {"xtl": 80, "ytl": 50, "xbr": 110, "ybr": 60, "rotation": 90}),
          ("box", "LV", {"xtl": 120, "ytl": 70, "xbr": 140, "ybr": 76, "rotation": 0})]


def cvat_xml(images: dict[str, list]) -> bytes:
    parts = ['<?xml version="1.0" encoding="utf-8"?>\n<annotations><version>1.1</version>']
    for i, (name, shapes) in enumerate(images.items()):
        parts.append(f'<image id="{i}" name="{name}" width="{SIZE[0]}" height="{SIZE[1]}">')
        for tag, lab, attrs in shapes:
            a = " ".join(f'{k}="{v}"' for k, v in attrs.items())
            parts.append(f'<{tag} label="{lab}" source="manual" occluded="0" {a} z_order="0"></{tag}>')
        parts.append("</image>")
    parts.append("</annotations>")
    return "\n".join(parts).encode()


@pytest.fixture()
def pools(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_COMPACT_ROOT", str(tmp_path / "compact"))
    held = first_group("fetal_planes_db", "holdout")
    fp = [("Images/Patient00001_Plane3_1_of_1.png", "1", texture(1, (128, 96)), ["Fetal brain"]),
          ("Images/Patient00002_Plane3_1_of_1.png", "2", texture(2, (128, 96)), ["Fetal brain"]),
          (f"Images/Patient{int(held):05d}_Plane3_1_of_1.png", held, texture(3, (128, 96)), ["Fetal brain"])]
    fp += [(f"Images/Patient{800 + i:05d}_Plane3_1_of_1.png", str(800 + i), texture(800 + i, (128, 96)), ["Fetal brain"])
           for i in range(3)]
    fimgs = write_cache(tmp_path / "compact", "fetal_planes_db_plane", fp, "fetal_planes_db")
    write_cache(tmp_path / "compact", "fetal_planes_db_brain_plane",
                [(r, g, Image.open(fimgs[r]), ["Trans-thalamic"]) for r, g, _, _ in fp[:3]], "fetal_planes_db")
    hc = [("training_set/000_HC.png", "000", texture(50, (120, 81)), ["HC"]),
          ("training_set/001_HC.png", "001", texture(51, (120, 81)), ["HC"]),
          ("training_set/002_HC.png", "002", texture(52, (120, 81)), ["HC"])]
    himgs = write_cache(tmp_path / "compact", "hc18_fetal_head", hc, "hc18")
    return {"held": held, "fpdb": fimgs, "hc18": himgs}


def stretch(path: Path) -> Image.Image:
    return Image.open(path).convert("L").resize(SIZE, Image.BICUBIC)


def make_raw(tmp: Path, pools: dict, extra_shapes=None) -> Path:
    raw = tmp / "raw"
    held = pools["held"]
    plane = {"Patient00001_Plane3_1_of_1.png": stretch(pools["fpdb"]["Images/Patient00001_Plane3_1_of_1.png"]),
             f"Patient{int(held):05d}_Plane3_1_of_1.png":
                 stretch(pools["fpdb"][f"Images/Patient{int(held):05d}_Plane3_1_of_1.png"]),
             "Patient00002_Plane3_1_of_1.png": texture(99, SIZE),           # training name, other content: dropped
             "Patient01500_Plane3_1_of_1.png": texture(98, SIZE),           # not a training image: dropped
             "Patient01501_Plane3_1_of_1_2.png": stretch(pools["fpdb"]["Images/Patient00800_Plane3_1_of_1.png"])}
    diverse = {"000_HC.png": stretch(pools["hc18"]["training_set/000_HC.png"]),
               "001_HC.png": texture(97, SIZE)}                               # an HC18 test image under a training name
    for folder, cvat, imgs in (("Trans-thalamic/Trans-thalamic", "Trans-thalamic/Trans-thalamic-CVAT.zip", plane),
                               ("Diverse Fetal Head Images/Orginal_train_images_to_959_661",
                                "Diverse Fetal Head Images/Test-Dataset-CVAT.zip", diverse)):
        (raw / folder).mkdir(parents=True)
        for name, im in imgs.items():
            im.save(raw / folder / name)
        shapes = {n: list(SHAPES) + list(extra_shapes or []) for n in imgs}
        with zipfile.ZipFile(raw / cvat, "w") as z:
            z.writestr("annotations.xml", cvat_xml(shapes))
    return raw


def entry(**args) -> dict:
    e = copy.deepcopy(E)
    a = e["adapter_args"]
    a["groups"] = [g for g in a["groups"] if g["name"] in ("Trans-thalamic", "diverse")]
    a.update({"workers": 1, "expected_counts": {"images": {"Trans-thalamic": 5, "diverse": 2}}}, **args)
    return e


def test_only_training_matches_are_kept_with_source_group_and_side(tmp_path, pools):
    raw = make_raw(tmp_path, pools)
    st = Counter()
    recs = {r["relpath"].rsplit("/", 1)[1]: r for r in iter_dataset(entry(), raw, tmp_path / "work", st, source="raw")}
    held = pools["held"]
    assert sorted(recs) == sorted(["000_HC.png", "Patient00001_Plane3_1_of_1.png", f"Patient{int(held):05d}_Plane3_1_of_1.png",
                                   "Patient01501_Plane3_1_of_1_2.png"])
    assert (recs["Patient00001_Plane3_1_of_1.png"]["group"], recs["Patient00001_Plane3_1_of_1.png"]["split"]) == \
        ("fetal_planes_db:1", "train")
    assert recs[f"Patient{int(held):05d}_Plane3_1_of_1.png"]["split"] == "holdout"
    assert (recs["000_HC.png"]["group"], recs["000_HC.png"]["split"]) == ("hc18:000", "train")
    assert recs["Patient01501_Plane3_1_of_1_2.png"]["group"] == "fetal_planes_db:800"       # content match, odd name
    assert st["skip:name_content_disagree:Trans-thalamic"] == 1 and st["skip:no_training_match:Trans-thalamic"] == 1
    assert st["skip:name_content_disagree:diverse"] == 1 and st["kept:diverse"] == 1 and st["kept:Trans-thalamic"] == 3
    assert st["content_match_only"] == 1 and st["plane_agrees"] == 2 and st["plane_differs"] == 1
    assert all(0 <= r["source_distance"] <= 0.10 for r in recs.values())


def test_label_map_and_boxes(tmp_path, pools):
    raw = make_raw(tmp_path, pools)
    r = next(r for r in iter_dataset(entry(), raw, tmp_path / "work", Counter(), source="raw")
             if r["relpath"].endswith("000_HC.png"))
    lm = np.asarray(Image.open(r["mask"]))
    w, h = SIZE
    brain = m.fill(m.ellipse_polygon(96, 66, 60, 40, 30), w, h)
    csp = m.fill(m.box_polygon(80, 50, 110, 60, 90), w, h)
    lv = m.fill(m.box_polygon(120, 70, 140, 76, 0), w, h)
    assert (lm == 2).sum() == csp.sum() and (lm == 3).sum() == lv.sum() and ((lm > 0) == (brain | csp | lv)).all()
    assert r["mask_values"] == {"1": "Brain", "2": "CSP", "3": "LV"} and r["mask_labels"] == ["Brain", "CSP", "LV"]
    assert r["box_labels"] == ["Brain", "CSP", "LV"]
    x, y, bw, bh = r["boxes"][1]                              # a 30 x 10 box turned by 90 degrees stands 10 wide, 30 high
    assert abs(bw - 11) <= 1 and abs(bh - 31) <= 1 and abs(x + bw / 2 - 95.5) <= 1
    ex, ey, ew, eh = r["boxes"][0]                            # the ellipse leans clockwise: wider than tall
    assert ew > eh and r["labels"] == [] and r["count"] is None


def test_rotation_turns_clockwise_on_screen():
    w, h = 100, 100
    p = m.fill(m.box_polygon(30, 45, 70, 55, 45), w, h)    # a horizontal bar turned 45 degrees clockwise on screen
    assert p[62, 62] and p[38, 38] and not p[38, 62] and not p[62, 38]   # [y, x]: upper left to lower right


@pytest.mark.parametrize("breakage", ["unknown_label", "wrong_kind", "image_without_annotation", "counts"])
def test_guards(tmp_path, pools, breakage):
    extra, args = None, {}
    if breakage == "unknown_label":
        extra = [("box", "Skull", {"xtl": 1, "ytl": 1, "xbr": 9, "ybr": 9, "rotation": 0})]
    elif breakage == "wrong_kind":
        extra = [("ellipse", "CSP", {"cx": 20, "cy": 20, "rx": 5, "ry": 3, "rotation": 0})]
    elif breakage == "counts":
        args["expected_counts"] = {"images": {"Trans-thalamic": 6}}
    raw = make_raw(tmp_path, pools, extra)
    if breakage == "image_without_annotation":
        texture(5, SIZE).save(raw / "Trans-thalamic/Trans-thalamic/Patient00009_Plane3_1_of_1.png")
    with pytest.raises(AdapterError):
        list(iter_dataset(entry(**args), raw, tmp_path / "work", Counter(), source="raw"))


# ---- member list -------------------------------------------------------------------------------------------------------
def listing(n_diverse=2, xml_names=None):
    listings, cvat = {}, {}
    for k, (archive, (folder, image_dir, sub, _)) in enumerate(B.GROUPS.items()):
        names = [folder + "/", image_dir + "/"]
        if folder == B.DIVERSE:
            imgs = [f"{i:03d}_HC.png" for i in range(n_diverse)]
            names += [f"{folder}/Test-Dataset-{fmt}.zip" for fmt in ("COCO", "YOLO")]
        else:
            imgs = [f"Patient{10 * k + i:05d}_Plane3_1_of_1.png" for i in range(1, 3)]
            names += [f"{folder}/{folder}-COCO.zip", f"{folder}/{folder}-Pixel-Size.csv"]
        names += [f"{image_dir}/{n}" for n in imgs] + [sub]
        listings[archive] = names
        cvat[archive] = list(imgs)
    if xml_names is not None:
        cvat["Diverse Fetal Head Images.zip"] = xml_names
    return listings, cvat


def test_member_list_selects_images_and_cvat_only(monkeypatch):
    monkeypatch.setattr(B, "GROUPS", {k: (*v[:3], 2) for k, v in B.GROUPS.items()})
    keep, counts = B.select(*listing())
    assert "Diverse Fetal Head Images/Test-Dataset-CVAT.zip" in keep and len(keep) == 4 * 3
    assert not any(k.endswith(("COCO.zip", "YOLO.zip", ".csv")) for k in keep)
    assert counts["Diverse Fetal Head Images:other_format"] == 2


@pytest.mark.parametrize("breakage", ["xml_names", "count", "odd_member", "odd_name"])
def test_member_list_guards(monkeypatch, breakage):
    monkeypatch.setattr(B, "GROUPS", {k: (*v[:3], 2) for k, v in B.GROUPS.items()})
    listings, cvat = listing(xml_names=["000_HC.png", "005_HC.png"] if breakage == "xml_names" else None)
    if breakage == "count":
        listings, cvat = listing(n_diverse=3)
    elif breakage == "odd_member":
        listings["Trans-thalamic.zip"].append("Trans-thalamic/test/readme.txt")
    elif breakage == "odd_name":
        listings["Trans-thalamic.zip"].append("Trans-thalamic/Trans-thalamic/image_7.png")
    with pytest.raises(ValueError):
        B.select(listings, cvat)


# ---- registry, config, ledger ------------------------------------------------------------------------------------------
def test_registry_entry_config_and_ledger():
    a = E["adapter_args"]
    assert E["adapter"] == "custom" and E["source"]["download_group"] == "fetal_head_biometry" == m.__name__.rsplit(".", 1)[1]
    assert {lab["native"] for lab in E["labels"]} == {"Brain", "CSP", "LV"} == set(a["paint_order"])
    assert a["holdout_frac"] == 0 and a["max_match_dist"] == 0.10 and E["split"]["use"] == ["train"]
    assert {g["source"] for g in a["groups"]} == set(a["sources"]) == {"fpdb", "hc18"}
    ents = load_entries()
    assert a["sources"]["fpdb"]["holdout_namespace"] == ents["fetal_planes_db_plane"]["source"]["download_group"]
    assert a["sources"]["hc18"]["holdout_namespace"] == ents["hc18_fetal_head"]["source"]["download_group"]
    assert a["sources"]["hc18"]["holdout_frac"] == ents["hc18_fetal_head"]["adapter_args"]["holdout_frac"]
    assert [g["cvat"] for g in a["groups"]] == [B.GROUPS[k][2] for k in ("Trans-thalamic.zip", "Trans-cerebellum.zip",
                                                                          "Trans-ventricular.zip", "Diverse Fetal Head Images.zip")]
    x = load_config()["fetal_head_biometry"]["extract"]
    assert x["manual_reviewed"] is True and x["include_from"] == "fetch_lists/fetal_head_biometry_members.json"
    assert "*Test*" not in x["exclude"] and "*test*" in x["exclude"] and "*TEST*" in x["exclude"]
    data = json.loads(Path(B.__file__).with_name("fetal_head_biometry_members.json").read_text())
    assert data["n_members"] == 3832 + 4 and sum(n.endswith("CVAT.zip") for n in data["members"]) == 4
    assert not any(n.endswith(".csv") or ("Test-Dataset" in n and not n.endswith("Test-Dataset-CVAT.zip"))
                   for n in data["members"])
    row = load_ledger()["fetal_head_biometry"]
    assert row["status"] == "approved" and row["terms_hash"] == terms_hash(ents["fetal_head_biometry"])
    assert_dataset_approved("fetal_head_biometry")
