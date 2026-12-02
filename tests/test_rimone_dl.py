"""RIM-ONE DL (registry rimone_dl): the member selection of fetch_lists/rimone_dl_members (images in the TRAINING sets of
BOTH official partitions only, on a synthetic central directory with the paper's counts), its guards, the builder's
refusal before the ledger row is approved (no request is made), and the adapter on a synthetic fetched release."""
import copy
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import rimone_dl as A
from data_engine.fetch_lists import rimone_dl_members as fl
from data_engine.guard import ComplianceError

REG = Path(__file__).resolve().parents[1] / "data_engine" / "registry" / "datasets" / "rimone_dl.yaml"
ENTRY = yaml.safe_load(REG.read_text())
TOP = "RIM-ONE_DL_images"
RAND, HOSP = "partitioned_randomly", "partitioned_by_hospital"


def _paper_listing(seed: int = 0) -> tuple[list[tuple[str, int, int]], dict[str, tuple[str, str]]]:
    """A central directory with the paper's partition counts: by hospital, training (HUC) = 195 normal + 116 glaucoma
    (r2/r3 names), test (HUMS + HCSC) = 118 normal + 56 glaucoma (r1/r2 names); random: 339 training images drawn at
    random. Returns (members, {file: (class, hospital split)})."""
    rng = random.Random(seed)
    files = {}
    for split, cls, n, versions in (("train", "normal", 195, ("r2", "r3")), ("train", "glaucoma", 116, ("r2", "r3")),
                                    ("test", "normal", 118, ("r1", "r2")), ("test", "glaucoma", 56, ("r1", "r2"))):
        for k in range(n):
            files[f"{versions[k % 2]}_{split}{cls}{k:03d}.png"] = (cls, split)
    names = sorted(files)
    rand_train = set(rng.sample(names, 339))
    members = [(f"{TOP}/", 0, 0), (f"{TOP}/{RAND}/", 0, 0), ("__MACOSX/._x", 1, 1), (f"{TOP}/.DS_Store", 3, 3)]
    for k, f in enumerate(names):
        cls, hsplit = files[f]
        size, crc = 1000 + k, 0x1000 + k
        members.append((f"{TOP}/{HOSP}/{'training_set' if hsplit == 'train' else 'test_set'}/{cls}/{f}", size, crc))
        members.append((f"{TOP}/{RAND}/{'training_set' if f in rand_train else 'test_set'}/{cls}/{f}", size, crc))
    return members, {f: (files[f][0], "train" if (files[f][1] == "train" and f in rand_train) else "other")
                     for f in names}


def test_selection_keeps_one_copy_of_images_in_both_training_sets():
    members, truth = _paper_listing()
    keep, images, counts = fl.select(members)
    both = sorted(f for f, (_, s) in truth.items() if s == "train")
    assert sorted(images) == both and len(keep) == len(both) == counts["both_training_sets_total"]
    assert all(m.startswith(f"{TOP}/{HOSP}/training_set/") for m in keep)                # the by-hospital copy
    assert all(images[f]["random_member"].startswith(f"{TOP}/{RAND}/training_set/") for f in images)
    assert not any("test_set" in m for m in keep)
    assert all(images[f]["label"] == truth[f][0] for f in images)
    assert counts["hospital"] == {"train:glaucoma": 116, "train:normal": 195, "test:glaucoma": 56, "test:normal": 118}
    assert sum(counts["random"][f"train:{c}"] for c in fl.CLASSES) == 339 and counts["images_total"] == 485
    assert counts["junk_members"] == 2 and counts["hospital_version_prefixes"].get("train:r1", 0) == 0
    assert sum(counts["both_training_sets"].values()) == len(both) and 150 < len(both) < 290   # about 0.7 x 311


def _broken(kind: str) -> list[tuple[str, int, int]]:
    members, _ = _paper_listing()
    out = list(members)
    hosp_train = next(m for m in out if f"{HOSP}/training_set/" in m[0])
    fname = hosp_train[0].rsplit("/", 1)[1]
    k = out.index(hosp_train)
    if kind == "crc_differs":                       # the two training copies of an image differ
        rand = next(i for i, m in enumerate(out) if m[0].endswith(f"/{fname}") and RAND in m[0])
        out[rand] = (out[rand][0], out[rand][1], out[rand][2] + 1)
    elif kind == "class_differs":
        rand = next(i for i, m in enumerate(out) if m[0].endswith(f"/{fname}") and RAND in m[0])
        other = "glaucoma" if "/normal/" in out[rand][0] else "normal"
        out[rand] = (out[rand][0].replace("/normal/", f"/{other}/").replace("/glaucoma/", f"/{other}/"),) + out[rand][1:]
    elif kind == "train_and_test":                  # one image in both sets of one partition
        out.append((hosp_train[0].replace("training_set", "test_set"), hosp_train[1], hosp_train[2]))
    elif kind == "unknown_member":
        out.append((f"{TOP}/readme.txt", 5, 5))
    elif kind == "third_partition":
        out.append((f"{TOP}/partitioned_by_camera/training_set/normal/r2_x.png", 5, 5))
    elif kind == "missing_image":                   # an image only in one partition
        del out[k]
    elif kind == "paper_counts":                    # a by-hospital test image moved to training
        t = next(i for i, m in enumerate(out) if f"{HOSP}/test_set/" in m[0] and "/r2_" in m[0])
        out[t] = (out[t][0].replace("test_set", "training_set"),) + out[t][1:]
    elif kind == "version_prefix":                  # an r1 (HCSC/HUMS) image in the HUC training set
        out.append((f"{TOP}/{HOSP}/training_set/normal/r1_extra.png", 9, 9))
        out.append((f"{TOP}/{RAND}/test_set/normal/r1_extra.png", 9, 9))
    elif kind == "two_roots":
        out[k] = ("other_root/" + hosp_train[0].split("/", 1)[1],) + hosp_train[1:]
    return out


@pytest.mark.parametrize("kind", ["crc_differs", "class_differs", "train_and_test", "unknown_member", "third_partition",
                                  "missing_image", "paper_counts", "version_prefix", "two_roots"])
def test_selection_guards(kind):
    with pytest.raises(ValueError):
        fl.select(_broken(kind))


def test_builder_refuses_before_any_request_while_the_row_is_not_approved():
    entries = {"rimone_dl": copy.deepcopy(ENTRY)}
    from data_engine.registry.ledger import row_for
    calls = []

    def source(ref):
        calls.append(ref)
        raise AssertionError("no request may be made")
    pending = {"rimone_dl": {**row_for(ENTRY), "status": "pending", "approved_by": "", "approved_date": ""}}
    with pytest.raises(ComplianceError):
        fl.build(pending, entries, source=source)
    stale = {"rimone_dl": {**row_for(ENTRY), "status": "approved", "approved_by": "x", "approved_date": "2026-12-01",
                           "terms_hash": "000000000000"}}
    with pytest.raises(ComplianceError):                # an approval of other terms does not count
        fl.build(stale, entries, source=source)
    assert calls == []


def test_builder_reads_only_the_central_directory_when_approved():
    members, truth = _paper_listing()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:                # a real zip with the synthetic layout; both copies equal
        for name, _, _ in members:
            if not name.endswith("/"):
                z.writestr(name, name.rsplit("/", 1)[1].encode())
    data = buf.getvalue()
    start_dir = zipfile.ZipFile(io.BytesIO(data)).start_dir
    reads = []

    def source(ref):
        assert fl.DRIVE_FILE_ID in ref

        def fetch(start, end):
            reads.append((start, end))
            return data[start:end + 1]
        return fetch, len(data)
    entries = {"rimone_dl": copy.deepcopy(ENTRY)}
    from data_engine.registry.ledger import row_for
    approved = {"rimone_dl": {**row_for(ENTRY), "status": "approved", "approved_by": "x", "approved_date": "2026-12-01"}}
    doc = fl.build(approved, entries, source=source)
    assert reads and all(s >= start_dir for s, _ in reads)            # end records and central directory only
    both = sorted(f for f, (_, s) in truth.items() if s == "train")
    assert sorted(doc["images"]) == both and doc["n_members"] == len(both) == len(doc["members"])
    assert doc["archive_bytes"] == len(data) and doc["counts"]["images_total"] == 485


def _fundus(seed: int) -> bytes:
    img = Image.new("RGB", (64 + seed, 48), (seed * 10 % 255, 80, 40))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _release(tmp_path: Path, n_extra: dict | None = None) -> tuple[Path, Path]:
    members, _ = _paper_listing()
    doc = fl.document(members, {"source": "synthetic", "archive_bytes": 0, "archive_members": len(members)})
    raw = tmp_path / "rimone_dl"
    root = raw / ENTRY["adapter_args"]["root"]
    for k, f in enumerate(sorted(doc["images"])[:6]):           # a release of six images keeps the test fast
        data = _fundus(k)
        p = root / doc["images"][f]["member"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        doc["images"][f]["bytes"] = len(data)
    keep = {f: doc["images"][f] for f in sorted(doc["images"])[:6]}
    doc["images"], doc["members"] = keep, sorted(v["member"] for v in keep.values())
    (root / "_members.json").write_text("{}")
    for rel, data in (n_extra or {}).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    lst = tmp_path / "members.json"
    lst.write_text(json.dumps(doc))
    return raw, lst


def _entry(lst: Path) -> dict:
    e = copy.deepcopy(ENTRY)
    e["adapter_args"] = {**e["adapter_args"], "members_list": str(lst)}
    return e


def _run(e, raw, stats=None):
    return list(iter_dataset(e, raw, raw.parent / "work", stats=stats if stats is not None else Counter(), source="raw"))


def test_adapter_records_all_train_with_class_labels(tmp_path):
    raw, lst = _release(tmp_path)
    st = Counter()
    recs = _run(_entry(lst), raw, st)
    doc = json.loads(lst.read_text())
    assert len(recs) == 6 and {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    by = {Path(r["relpath"]).name: r for r in recs}
    for f, v in doc["images"].items():
        assert by[f]["labels"] == [{"glaucoma": "Glaucoma", "normal": "Normal"}[v["label"]]]
        assert by[f]["group"] == by[f]["relpath"] and by[f]["relpath"] == f"_fetch/gdrive/{v['member']}"
        assert by[f]["size"][1] == 48
    assert sum(v for k, v in st.items() if k.startswith("label:")) == 6


@pytest.mark.parametrize("extra", [{f"{TOP}/{HOSP}/test_set/normal/r1_test000.png": b"x"},
                                   {f"{TOP}/{RAND}/training_set/normal/r2_x.png": b"x"},
                                   {f"{TOP}/{HOSP}/training_set/normal/r2_a.png.part": b"x"}])
def test_adapter_refuses_unlisted_files(tmp_path, extra):
    raw, lst = _release(tmp_path, extra)
    with pytest.raises(AdapterError, match="not on the member list"):
        _run(_entry(lst), raw)


def test_adapter_refuses_missing_member_and_unbuilt_list(tmp_path):
    raw, lst = _release(tmp_path)
    doc = json.loads(lst.read_text())
    (raw / "_fetch" / "gdrive" / doc["members"][0]).unlink()
    with pytest.raises(AdapterError, match="missing"):
        _run(_entry(lst), raw)
    with pytest.raises(AdapterError, match="member list not built"):
        _run(_entry(tmp_path / "nope.json"), raw)


def test_registry_and_fetch_config_wiring():
    a = ENTRY["adapter_args"]
    assert ENTRY["adapter"] == "custom" and ENTRY["source"]["download_group"] == "rimone_dl"
    assert a["root"] == "_fetch/gdrive" and a["members_list"] == "fetch_lists/rimone_dl_members.json"
    assert a["holdout_frac"] == 0 and a["label_values"] == {"glaucoma": "Glaucoma", "normal": "Normal"}
    import inspect

    from data_engine.fetchers import gdrive_zip_members                 # the fetcher's state file is the one allowed extra
    assert f'dest / "{A.STATE_FILE}"' in inspect.getsource(gdrive_zip_members)
    assert {lab["native"] for lab in ENTRY["labels"]} == set(a["label_values"].values())
    assert ENTRY["split"]["use"] == ["train"] and ENTRY["license"]["redistribution_ok"] is False
    refs = ENTRY["source"]["download"]
    assert len(refs) == 1 and refs[0]["method"] == "gdrive" and fl.DRIVE_FILE_ID in refs[0]["ref"]
    from data_engine.fetchers import load_config
    g = load_config()["rimone_dl"]["gdrive"]
    assert g["range_members"] is True and g["include_from"] == a["members_list"]
    assert "Data and software included in this database can only be used for research and educational purposes" in \
        ENTRY["license"]["terms"]
