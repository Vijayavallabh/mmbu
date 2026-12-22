"""Kromp human blastocyst (kromp_blastocyst_expansion, _icm, _te): registry entries and ledger rows, the member-list
builder (fetch_lists/kromp_blastocyst_members.py: ledger gate first, central directories and the two training CSVs only,
the NA-10 earlier-version comparison) on synthetic archives, and the adapter on a synthetic release (Table 1 decoding,
the member-review and on-disk guards, one holdout for the three entries). No real data is read; the real-data checks run
only once the member list exists (after the stamp)."""
import copy
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import kromp_blastocyst as m
from data_engine.download import _skip_reason
from data_engine.fetch_lists import kromp_blastocyst_members as km
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import DATASETS, load_ledger, terms_hash
from data_engine.registry.qa import check_entry
from data_engine.registry.validate import validate_entry
from package.model_card import split_phrase

IDS = ("kromp_blastocyst_expansion", "kromp_blastocyst_icm", "kromp_blastocyst_te")
CRIT = dict(zip(IDS, ("expansion", "icm", "te")))
ENTRIES = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
V3, V1 = km.CURRENT_URL, km.EARLIER_URL


# ---- registry and ledger --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eid", IDS)
def test_registry_entry(eid):
    e = ENTRIES[eid]
    assert validate_entry(e, eid) == [] and check_entry(e, eid) == []
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "kromp_blastocyst" == km.GROUP
    assert e.get("role", "train") == "train" and e["mmbu_source_risk"] == "possible_source"
    assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "near_duplicate_cluster"
    assert split_phrase(e) == ("official training split; holdout by near-duplicate image cluster; evaluation-overlap "
                               "exclusion list applied")
    lic = e["license"]
    assert lic["tier"] == "A" and lic["terms"].startswith("CC BY 4.0") and lic["permission"] is None
    assert lic["redistribution_ok"] is lic["derivatives_ok"] is lic["commercial_ok"] is True
    assert lic["needs_human"].startswith("(0) LEDGER STAMP PENDING")
    assert "kromp_blastocyst_expansion + kromp_blastocyst_icm + kromp_blastocyst_te" in lic["needs_human"]
    v3, v1 = e["source"]["download"]
    assert (v3["ref"], v3["bytes"], v3["md5"], v3.get("optional")) == (
        V3, 624187378, "d19532b4b6bc4792b44738b8930d9ad2", None)
    assert (v1["ref"], v1["bytes"], v1["md5"], v1["optional"]) == (V1, 624341289, "badc7abfb74289072e204a0798f967c3", True)
    assert _skip_reason(v1) and not _skip_reason(v3)            # data_engine.download never fetches the earlier archive
    assert {r["ref"]: r["bytes"] for r in e["source"]["download"]} == km.REGISTERED_BYTES
    assert not [r for r in e["source"]["download"] if "test" in (r["filename"] + r["ref"]).lower()]   # no test file is a ref
    m_ = e["metadata"]
    assert m_["modality"] == "light microscopy" and m_["submodality"] is None and m_["submodality_note"]
    assert m_["specimen"] == "homo sapiens" and m_["body_part"] == "blastocyst"
    a = e["adapter_args"]
    assert a["criterion"] == CRIT[eid] and a["member_list"] == km.OUT.name and a["holdout_frac"] == 0.08
    assert {str(k): v for k, v in a["label_values"].items()} == m.TABLE1[CRIT[eid]]
    assert {lab["native"] for lab in e["labels"]} == {v for v in m.TABLE1[CRIT[eid]].values() if v}
    assert "training_hold" not in e and a["member_review"].startswith("2026-12-22")        # lifted after the build
    assert a["grade_column"] == {"expansion": "EXP_silver", "icm": "ICM_silver", "te": "TE_silver"}[CRIT[eid]]
    assert a["group_from"] == GROUP_FROM and a["near_dup_max_dist"] == 0.28
    te = e["training_exclude"]
    assert te["ids_file"] == km.EXCLUDE_OUT.name and te["pattern"] == km.EXCLUDE_PATTERN
    ids = json.loads(km.EXCLUDE_OUT.read_text())["ids"]
    assert len(ids) == 5 and f"({len(ids)} ids)" in te["reason"]
    assert "3,000 rows" in e["notes"] and "TOGETHER" in e["notes"]                          # the combined cap (audit SF3)


def test_the_three_entries_share_terms_and_source():
    """One stamp line covers the three rows: the licence and source blocks (terms_hash input) are equal."""
    lic = [ENTRIES[i]["license"] for i in IDS]
    src = [ENTRIES[i]["source"] for i in IDS]
    assert lic[0] == lic[1] == lic[2] and src[0] == src[1] == src[2]
    assert len({terms_hash(ENTRIES[i]) for i in IDS}) == 1


@pytest.mark.parametrize("eid", IDS)
def test_ledger_row_pending_or_human_stamped(eid):
    row = load_ledger()[eid]
    assert row["terms_hash"] == terms_hash(ENTRIES[eid]) and row["tier"] == "A"
    assert row["status"] in ("pending", "approved")
    assert bool(row["approved_by"]) == bool(row["approved_date"]) == (row["status"] == "approved")
    assert row["host"] == "doi.org ndownloader.figshare.com" and row["split_policy"] == "use=train; group=near_duplicate_cluster"


def test_fetch_config_block_once_integrated():
    from data_engine.download import _excluded, _extract_cfg
    cfg = _extract_cfg(km.GROUP)
    if not cfg:
        pytest.skip("fetch_config kromp_blastocyst block not integrated yet (handed to the newdata-v96 close)")
    assert cfg["include_from"] == "fetch_lists/kromp_blastocyst_members.json" and cfg["range_members"] is True
    for name in ("Blastocyst_Dataset/Gardner test gold.xlsx", "Gardner test gold.xlsx", "x/Clinical annotations.csv",
                 "x/evaluate.py", "__MACOSX/x"):
        assert _excluded(name, cfg["exclude"]), name
    for name in ("Blastocyst_Dataset/Gardner train silver.csv", "Blastocyst_Dataset/Images/blast_001.png"):
        assert not _excluded(name, cfg["exclude"]), name


# ---- synthetic archives ---------------------------------------------------------------------------------------------
def _png(i: int) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (4, 4), i % 256).save(buf, "PNG")
    return buf.getvalue()


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in members.items():
            z.writestr(n, b)
    return buf.getvalue()


def _csv(names, sep=",", cols=("Image", "EXP", "ICM", "TE"), values=None) -> bytes:
    lines = [sep.join(cols)]
    for k, n in enumerate(names):
        v = (values or {}).get(n, ("2", "1", "0"))
        lines.append(sep.join([n, *v]))
    return ("\n".join(lines) + "\n").encode()


TOP = "Blastocyst_Dataset/"
GROUP_FROM = r"re:(?P<g>\d+)_\d+\.[Pp][Nn][Gg]$"             # adapter_args.group_from: the number before '_'


def _release(train, test, earlier_train, earlier_test, copy_from_earlier_test=None):
    """(v3 zip bytes, v1 zip bytes). Images are distinct PNGs; copy_from_earlier_test = {current name: earlier test name}
    gives the current training image the bytes of an earlier test image (a byte copy under another name)."""
    pix = {n: _png(k) for k, n in enumerate(sorted(set(train) | set(test) | set(earlier_train) | set(earlier_test)))}
    for cur, old in (copy_from_earlier_test or {}).items():
        pix[cur] = pix[old]
    v3 = {TOP + "Gardner train silver.csv": _csv(train), TOP + "Gardner test gold.xlsx": b"GOLD-NEVER-READ",
          TOP + "Clinical annotations.csv": b"CLINICAL-NEVER-READ", TOP + "prediction_xception.csv": b"PRED-NEVER-READ",
          TOP + "evaluate.py": b"raise SystemExit('never run')\n"}
    v3.update({f"{TOP}Images/{n}": pix[n] for n in train + test})
    v1 = {"Blastocyst_dataset/Gardner train silver.csv": _csv(earlier_train, sep=";"),
          "Blastocyst_dataset/Gardner test gold.csv": b"OLD-GOLD-NEVER-READ"}
    v1.update({f"Blastocyst_dataset/Images/{n}": pix[n] for n in earlier_train + earlier_test})
    return _zip(v3), _zip(v1)


class Source:
    """figshare_file_source stand-in over in-memory archives; records every byte range requested."""

    def __init__(self, blobs: dict[str, bytes]):
        self.blobs, self.ranges = blobs, {u: [] for u in blobs}

    def __call__(self, url):
        data = self.blobs[url]

        def fetch(start, end):
            self.ranges[url].append((start, end))
            return data[start:end + 1]
        return fetch, len(data)


def _spans(data: bytes, keep: set[str]) -> list[tuple[int, int, str]]:
    """[(first byte, last byte, name)] of each member's local header + data, for the members NOT in keep."""
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for i in z.infolist():
            if i.filename in keep:
                continue
            hdr = 30 + len(i.filename.encode()) + len(i.extra)
            out.append((i.header_offset, i.header_offset + hdr + i.compress_size - 1, i.filename))
    return out


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Synthetic v3 / v1 archives behind an approving gate, with the paper's 300-image test count scaled to 2."""
    train = [f"blast_{k:03d}.png" for k in range(1, 9)]                 # current training images 1-8
    test = ["blast_101.png", "blast_102.png"]                            # current test images
    earlier_train = [f"blast_{k:03d}.png" for k in (1, 2, 3, 4, 5, 6, 101)]   # 7, 8 new; 101 was earlier training
    earlier_test = ["blast_007.png", "blast_102.png", "blast_201.png"]  # 7 was an earlier test image
    v3, v1 = _release(train, test, earlier_train, earlier_test, copy_from_earlier_test={"blast_006.png": "blast_201.png"})
    src = Source({V3: v3, V1: v1})
    monkeypatch.setattr(km, "REGISTERED_BYTES", {V3: len(v3), V1: len(v1)})
    monkeypatch.setattr(km, "PAPER_TEST_IMAGES", 2)
    monkeypatch.setattr(km, "saved_dir", lambda: tmp_path / "member_list_read")      # never the real raw folder
    calls = []

    def gate(dataset_id, url, *a, **k):
        calls.append((dataset_id, url))
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", gate)
    entries = copy.deepcopy(ENTRIES)
    for e in entries.values():
        for r in e["source"]["download"]:
            r["bytes"] = len(v3) if r["ref"] == V3 else len(v1)
    return {"src": src, "entries": entries, "calls": calls, "v3": v3, "v1": v1, "train": train}


# ---- member-list builder --------------------------------------------------------------------------------------------
def test_build_keeps_only_training_images_of_both_versions(fake):
    data, excl = km.build(fake["entries"], source=fake["src"], check_exclude=False)
    assert data["train_csv"] == TOP + "Gardner train silver.csv" and data["train_csv_rule"].startswith("exact")
    assert data["image_column"] == "Image" and data["train_images"] == 8 and data["png_members"] == 10
    kept = {f"blast_{k:03d}.png" for k in (1, 2, 3, 4, 5)}
    assert set(data["images"]) == kept
    assert data["members"] == sorted([TOP + "Gardner train silver.csv"] + [f"{TOP}Images/{n}" for n in kept])
    assert excl["ids"] == ["blast_006.png", "blast_007.png", "blast_008.png"] and excl["count"] == 3
    assert excl["reasons"]["blast_006.png"].startswith("byte copy")       # same bytes as the earlier test image 201
    assert excl["reasons"]["blast_007.png"].startswith("not a training")  # an earlier test image
    assert excl["reasons"]["blast_008.png"].startswith("not a training")  # new in version 3
    c = data["counts"]
    assert (c["kept"], c["excluded"], c["excluded_not_on_earlier_list"], c["excluded_byte_copy_of_earlier_eval_image"]) == \
        (5, 3, 2, 1)
    assert c["earlier_training_not_current_training"] == 1                # blast_101: a version-3 test image now
    assert data["earlier_version"]["train_csv"] == "Blastocyst_dataset/Gardner train silver.csv"
    assert data["earlier_version"]["train_images"] == 7
    assert data["sha256_of_names"] == km.names_sha256(data["members"])
    never = set(data["never_read"]) | set(data["earlier_version"]["never_read"])
    assert {TOP + "Gardner test gold.xlsx", TOP + "evaluate.py", "Blastocyst_dataset/Gardner test gold.csv"} <= never
    assert not [n for n in data["members"] if "gold" in n.lower() or "blast_10" in n]
    assert "test" in excl["rule"]                                          # model_card EVAL_OVERLAP needs it in the reason
    block = yaml.safe_load(km.training_exclude_block(excl))["training_exclude"]
    assert block["ids_file"] == km.EXCLUDE_OUT.name and block["pattern"] == km.EXCLUDE_PATTERN
    e = {**copy.deepcopy(ENTRIES["kromp_blastocyst_te"]), "training_exclude": block}
    assert split_phrase(e) == (
        "official training split; holdout by near-duplicate image cluster; evaluation-overlap exclusion list applied")


def test_build_reads_no_byte_of_any_other_member(fake):
    """Only the end records, the central directories and the two training CSVs are requested: no byte of a test file,
    an image, the clinical or prediction CSV or the script, in either archive."""
    km.build(fake["entries"], source=fake["src"], check_exclude=False)
    for url, blob, csv_name in ((V3, fake["v3"], TOP + "Gardner train silver.csv"),
                                (V1, fake["v1"], "Blastocyst_dataset/Gardner train silver.csv")):
        assert fake["src"].ranges[url]
        for start, end in fake["src"].ranges[url]:
            for s, e, name in _spans(blob, {csv_name}):
                assert end < s or start > e, (url, name, start, end)


def test_build_calls_the_ledger_gate_before_any_request(monkeypatch):
    calls = []

    def gate(dataset_id, url, *a, **k):
        calls.append((dataset_id, url))
        raise ComplianceError(f"{dataset_id}: ledger row is pending")
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", gate)
    with pytest.raises(ComplianceError):
        km.build(copy.deepcopy(ENTRIES), source=lambda url: pytest.fail("a request was made before the ledger gate"))
    assert calls == [(i, V3) for i in IDS]
    with pytest.raises(ComplianceError):
        km.listing(copy.deepcopy(ENTRIES), source=lambda url: pytest.fail("a request was made before the ledger gate"))


def test_unstamped_rows_stop_the_build(monkeypatch):
    if any((load_ledger().get(i) or {}).get("status") == "approved" for i in IDS):
        pytest.skip("a Kromp row is stamped: the gate lets the build through")
    monkeypatch.setattr("data_engine.fetchers.figshare_file_source", lambda *a, **k: pytest.fail("request before gate"))
    with pytest.raises(ComplianceError):
        km.build()


def test_one_approved_entry_is_enough(fake, monkeypatch):
    def gate(dataset_id, url, *a, **k):
        if dataset_id != "kromp_blastocyst_icm":
            raise ComplianceError("pending")
    monkeypatch.setattr("data_engine.registry.ledger.assert_download_allowed", gate)
    data, _ = km.build(fake["entries"], source=fake["src"], check_exclude=False)
    assert data["approved_entries"] == {V3: ["kromp_blastocyst_icm"], V1: ["kromp_blastocyst_icm"]}


def test_build_refuses_a_different_file(fake):
    fake["entries"]["kromp_blastocyst_icm"]["source"]["download"][0]["bytes"] += 1
    with pytest.raises(SystemExit, match="differ"):
        km.build(fake["entries"], source=fake["src"], check_exclude=False)


def test_build_refuses_a_training_list_that_holds_test_images(fake, monkeypatch):
    monkeypatch.setattr(km, "PAPER_TEST_IMAGES", 3)                       # 10 PNGs - 3 test < 8 training rows
    with pytest.raises(ValueError, match="test set"):
        km.build(fake["entries"], source=fake["src"], check_exclude=False)


def _swap(fake, v3: bytes, v1: bytes, monkeypatch) -> Source:
    """Put other archives behind the fixture's gate and registered sizes."""
    monkeypatch.setattr(km, "REGISTERED_BYTES", {V3: len(v3), V1: len(v1)})
    for e in fake["entries"].values():
        for r in e["source"]["download"]:
            r["bytes"] = len(v3) if r["ref"] == V3 else len(v1)
    return Source({V3: v3, V1: v1})


def test_byte_copy_of_a_current_test_image_is_excluded(fake, monkeypatch):
    """Audit SF1: blast_301 is a test image new in version 3; blast_004, a training image of both versions, holds its bytes.
    The earlier archive cannot show it, the current central directory does."""
    train = [f"blast_{k:03d}.png" for k in range(1, 6)]
    v3, v1 = _release(train, ["blast_301.png", "blast_302.png"], train, ["blast_102.png"],
                      copy_from_earlier_test={"blast_004.png": "blast_301.png"})
    src = _swap(fake, v3, v1, monkeypatch)
    data, excl = km.build(fake["entries"], source=src, check_exclude=False)
    assert excl["ids"] == ["blast_004.png"]
    assert excl["reasons"]["blast_004.png"] == ("byte copy (CRC-32 and size) of a current-version image outside the current "
                                                "training list")
    c = data["counts"]
    assert (c["excluded_byte_copy_of_current_eval_image"], c["excluded_byte_copy_of_earlier_eval_image"],
            c["excluded_not_on_earlier_list"], c["current_png_outside_training_list"], c["kept"]) == (1, 0, 0, 2, 4)
    assert "blast_004.png" not in data["images"]


def test_rerun_uses_the_saved_read_and_makes_no_request(fake):
    first = km.build(fake["entries"], source=fake["src"], check_exclude=False)
    assert sorted(p.name for p in km.saved_dir().iterdir()) == [
        "36039716.central_directory.json", "36039716.train.csv", "39348899.central_directory.json", "39348899.train.csv"]
    again = km.build(fake["entries"], source=lambda url: pytest.fail("a second read"), check_exclude=False)
    assert again == first


def test_read_is_saved_before_any_check_that_raises(fake, monkeypatch):
    """A layout problem in the CURRENT training CSV raises only after BOTH archives were read and saved, so the fix re-runs
    from the saved copy."""
    monkeypatch.setattr(km, "PAPER_TEST_IMAGES", 3)
    with pytest.raises(ValueError, match="test set"):
        km.build(fake["entries"], source=fake["src"], check_exclude=False)
    monkeypatch.setattr(km, "read_training_ids", lambda data: (_ for _ in ()).throw(ValueError("layout")))
    with pytest.raises(ValueError, match="layout"):
        km.build(fake["entries"], source=lambda url: pytest.fail("a second read"), check_exclude=False)


def test_half_read_archive_is_not_read_again(fake):
    km.build(fake["entries"], source=fake["src"], check_exclude=False)
    (km.saved_dir() / "36039716.train.csv").unlink()                     # as if the one attempt broke off here
    with pytest.raises(SystemExit, match="one attempt"):
        km.build(fake["entries"], source=lambda url: pytest.fail("a second read"), check_exclude=False)


def test_listing_reports_names_that_would_stop_the_build(fake, monkeypatch):
    out = km.listing(fake["entries"], source=fake["src"])
    assert out[V3]["train_csv"][0] == TOP + "Gardner train silver.csv"
    assert out[V3]["png_names_failing_exclude_pattern"] == out[V3]["png_names_with_whitespace"] == 0
    assert not km.saved_dir().exists()                                      # --list is not the one read
    names = ["blast 1.png", "blast_2.png"]
    v3, v1 = _release(names, ["blast_9.png"], names, ["blast_8.png"])
    out = km.listing(fake["entries"], source=_swap(fake, v3, v1, monkeypatch))
    assert out[V3]["png_names_failing_exclude_pattern"] == 1 and out[V3]["failing_examples"] == [TOP + "Images/blast 1.png"]


def test_find_training_csv():
    names = ["a/Gardner train silver.csv", "a/Gardner test gold.xlsx", "a/Clinical annotations.csv"]
    assert km.find_training_csv(names) == ("a/Gardner train silver.csv", "exact: gardnertrainsilver.csv")
    assert km.find_training_csv(["x/Gardner_Train_Silver.csv"])[0] == "x/Gardner_Train_Silver.csv"
    assert km.find_training_csv(["x/train_silver_v1.csv", "x/test_gold.csv"])[1] == "train+silver .csv"
    for bad in (["a/Gardner test gold.xlsx"], ["a/train silver.csv", "b/silver train.csv"],
                ["a/Gardner train silver.csv", "b/Gardner_train_silver.csv"], ["a/train_silver_prediction.csv"]):
        with pytest.raises(ValueError):
            km.find_training_csv(bad)


@pytest.mark.parametrize("sep", [",", ";", "\t"])
def test_read_training_ids(sep):
    header, col, ids, rep = km.read_training_ids(b"\xef\xbb\xbf" + _csv(["b.png", "a.png"], sep=sep, cols=("Image", "EXP")))
    assert (header, col, ids, rep) == (["Image", "EXP"], "Image", ["b.png", "a.png"], [])


def test_repeated_names_are_reported_and_capped():
    assert km.read_training_ids(b"Image,EXP\na.png,1\nb.png,1\na.png,2\n")[2:] == (["a.png", "b.png"], ["a.png"])
    with pytest.raises(ValueError, match="repeated"):
        km.read_training_ids(b"Image,EXP\n" + b"".join(b"%d.png,1\n" % (k // 2) for k in range(8)))


def test_repeated_name_is_excluded_and_kept_copies_are_listed():
    f = [{"name": f"I/{n}.png", "crc": c, "size": 1, "csize": 1} for n, c in (("a", 1), ("b", 2), ("c", 2), ("d", 3))]
    ids = ["a.png", "b.png", "c.png", "d.png"]
    out = km.compare(ids, km.resolve_images(ids, f), ids, f, f, ["d.png"])
    assert out["exclude"] == {"d.png": "listed more than once in the current training CSV (ambiguous grades)"}
    assert out["counts"]["excluded_repeated_in_current_csv"] == 1 and out["byte_copies"] == [["b.png", "c.png"]]


@pytest.mark.parametrize("data", [b"Name;EXP\na.png;1\n", b"Image,Image name\na,b\n", b"Image,EXP\n,1\n", b"Image\na.png\n"])
def test_read_training_ids_refuses(data):
    with pytest.raises(ValueError):
        km.read_training_ids(data)


def test_resolve_images():
    files = [{"name": f"r/Images/{n}", "size": 1, "csize": 1, "crc": k} for k, n in enumerate(["a.png", "B.PNG", "c.png"])]
    got = km.resolve_images(["a.png", "b", "c"], files)
    assert {k: v["name"] for k, v in got.items()} == {"a.png": "r/Images/a.png", "b": "r/Images/B.PNG", "c": "r/Images/c.png"}
    with pytest.raises(ValueError):
        km.resolve_images(["d.png"], files)
    with pytest.raises(ValueError):
        km.resolve_images(["a.png"], files + [{"name": "s/a.png", "size": 1, "csize": 1, "crc": 9}])
    with pytest.raises(ValueError, match="evaluation"):
        km.resolve_images(["e.png"], [{"name": "r/test_images/e.png", "size": 1, "csize": 1, "crc": 1}])


def test_exclude_pattern_finds_each_file_name():
    km.check_pattern(km.EXCLUDE_PATTERN, ["Blastocyst_Dataset/Images/blast_001.png", "x/IMG_7.PNG"])
    with pytest.raises(ValueError):
        km.check_pattern(km.EXCLUDE_PATTERN, ["x/blast 001.png"])


def test_file_members_refuses_encrypted_and_unsafe_members():
    class Info:
        def __init__(self, name, flag=0):
            self.filename, self.flag_bits, self.file_size, self.compress_size, self.CRC = name, flag, 1, 1, 0
    assert km.file_members([Info("a/"), Info("__MACOSX/a/._x.png"), Info("a/x.png")])[0]["name"] == "a/x.png"
    for bad in (Info("../x.png"), Info("/x.png"), Info("a/x.png", flag=1)):
        with pytest.raises(ValueError):
            km.file_members([bad])


# ---- adapter --------------------------------------------------------------------------------------------------------
def _setup(tmp_path, monkeypatch, values=None, extra_files=(), rows=None):
    """A raw folder as data_engine.download leaves it (listed members only) and the member list of the fake build."""
    lists = tmp_path / "fetch_lists"
    lists.mkdir()
    monkeypatch.setattr(m, "FETCH_LISTS", lists)
    raw = tmp_path / "raw" / "kromp_blastocyst"
    names = rows or [f"blast_{k:03d}.png" for k in range(1, 9)]
    kept = names[:-2]                                                   # the last two: NA-10 exclusions
    (raw / TOP / "Images").mkdir(parents=True)
    (raw / TOP / "Gardner train silver.csv").write_bytes(_csv(names, sep=";", values=values))
    for k, n in enumerate(kept):
        (raw / TOP / "Images" / n).write_bytes(_png(k))
    (raw / "_downloads").mkdir()
    (raw / "_downloads" / "Blastocyst_Dataset.zip.members.json").write_text("{}")
    (raw / "download_log.jsonl").write_text("{}\n")
    for f in extra_files:
        (raw / f).parent.mkdir(parents=True, exist_ok=True)
        (raw / f).write_bytes(b"x")
    images = {n: f"{TOP}Images/{n}" for n in kept}
    ml = {"train_csv": TOP + "Gardner train silver.csv", "image_column": "Image", "train_images": len(names),
          "repeated_in_train_csv": [], "byte_copies": [],
          "images": images, "members": sorted([TOP + "Gardner train silver.csv", *images.values()])}
    (lists / "kromp_blastocyst_members.json").write_text(json.dumps(ml))
    return raw


def _entry(eid, **args):
    e = copy.deepcopy(ENTRIES[eid])
    e.pop("training_exclude", None)                     # the real list; the synthetic release has its own
    e["adapter_args"].update({"member_review": "2026-12-22 synthetic", "grade_column": None, "group_from": "image",
                              "near_dup_max_dist": None, **args})
    return e


def _records(e, raw, stats=None):
    return list(iter_dataset(e, raw, raw.parent / "work", stats if stats is not None else Counter(), source="raw"))


VALUES = {"blast_001.png": ("0", "0", "0"), "blast_002.png": ("1", "3", "3"), "blast_003.png": ("2.0", "1", "2"),
          "blast_004.png": ("3", "2", "1"), "blast_005.png": ("4", "1", ""), "blast_006.png": ("2", "NA", "1")}


@pytest.mark.parametrize("eid,expected", [
    ("kromp_blastocyst_expansion", {"blast_001.png": "1", "blast_002.png": "2", "blast_003.png": "3",
                                    "blast_004.png": "4", "blast_005.png": "5", "blast_006.png": "3"}),
    ("kromp_blastocyst_icm", {"blast_001.png": "A", "blast_003.png": "B", "blast_004.png": "C", "blast_005.png": "B"}),
    ("kromp_blastocyst_te", {"blast_001.png": "A", "blast_003.png": "C", "blast_004.png": "B", "blast_006.png": "B"})])
def test_records_decode_table1(tmp_path, monkeypatch, eid, expected):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    st = Counter()
    recs = _records(_entry(eid), raw, st)
    assert {Path(r["relpath"]).name: r["labels"] for r in recs} == {k: [v] for k, v in expected.items()}
    assert all(r["official_split"] == "train" and r["group"] == r["relpath"] for r in recs)
    assert st["skip:not_on_member_list"] == 2                              # blast_007 / 008: excluded by NA-10
    if eid != "kromp_blastocyst_expansion":
        assert st["skip:not_defined"] == 1 and st["skip:missing_grade"] == 1


def test_three_entries_hold_out_the_same_images(tmp_path, monkeypatch):
    names = [f"blast_{k:03d}.png" for k in range(1, 61)]
    raw = _setup(tmp_path, monkeypatch, rows=names, values={n: ("2", "1", "1") for n in names})
    sides = [{r["relpath"]: r["split"] for r in _records(_entry(eid, holdout_frac=0.3), raw)} for eid in IDS]
    assert sides[0] == sides[1] == sides[2] and set(sides[0].values()) == {"train", "holdout"}


def test_near_duplicates_share_one_group_in_all_three_entries(tmp_path, monkeypatch):
    """With near_dup_max_dist the group is the cluster over all kept images, also through an image that has no ICM grade
    (blast_002), so that the three entries hold out the same clusters."""
    import numpy as np
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    rng = np.random.default_rng(0)
    pics = {k: rng.integers(0, 256, (16, 16), dtype=np.uint8) for k in range(1, 7)}
    pics[2] = pics[3] = pics[1]                                            # 1, 2 and 3 are copies; 4, 5, 6 are not
    for k, a in pics.items():
        Image.fromarray(a).resize((128, 128)).save(raw / TOP / "Images" / f"blast_{k:03d}.png")
    first = f"{TOP}Images/blast_001.png"
    for eid in IDS:
        st = Counter()
        got = {Path(r["relpath"]).stem: r["group"] for r in _records(_entry(eid, near_dup_max_dist=0.1), raw, st)}
        assert got["blast_001"] == got["blast_003"] == first and st["near_dup_pairs"] == 3
        assert got["blast_004"] == f"{TOP}Images/blast_004.png"


def test_group_joins_the_file_number_with_the_near_duplicates(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, rows=["1_01.png", "1_02.png", "2_01.png", "3_01.png", "9_01.png", "9_02.png"],
                 values={n: ("2", "1", "1") for n in ("1_01.png", "1_02.png", "2_01.png", "3_01.png")})
    import numpy as np
    rng = np.random.default_rng(1)
    pics = [rng.integers(0, 256, (16, 16), dtype=np.uint8) for _ in range(4)]
    pics[2] = pics[1]                                                       # 1_02 and 2_01 look alike
    for n, a in zip(("1_01", "1_02", "2_01", "3_01"), pics):
        Image.fromarray(a).resize((128, 128)).save(raw / TOP / "Images" / f"{n}.png")
    e = _entry(IDS[0], near_dup_max_dist=0.1, group_from=GROUP_FROM)
    got = {Path(r["relpath"]).stem: Path(r["group"]).stem for r in _records(e, raw)}
    assert got == {"1_01": "1_01", "1_02": "1_01", "2_01": "1_01", "3_01": "3_01"}


def test_byte_copies_and_repeated_names(tmp_path, monkeypatch):
    """1 = 2 (same grades: one is used), 3 = 4 (expansion differs, ICM does not); a repeated excluded name is passed over."""
    raw = _setup(tmp_path, monkeypatch, values={
        "blast_001.png": ("2", "1", "1"), "blast_002.png": ("2", "1", "1"), "blast_003.png": ("2", "0", "1"),
        "blast_004.png": ("3", "0", "1")})
    p = m.FETCH_LISTS / "kromp_blastocyst_members.json"
    ml = json.loads(p.read_text())
    ml.update(byte_copies=[["blast_001.png", "blast_002.png"], ["blast_003.png", "blast_004.png"]],
              repeated_in_train_csv=["blast_008.png"])
    p.write_text(json.dumps(ml))
    csv_path = raw / TOP / "Gardner train silver.csv"
    csv_path.write_bytes(csv_path.read_bytes() + b"blast_008.png;4;1;1\n")
    st = Counter()
    exp = {Path(r["relpath"]).name for r in _records(_entry(IDS[0]), raw, st)}
    assert {"blast_001.png", "blast_005.png", "blast_006.png"} == exp
    assert st["skip:byte_copies_with_different_grades"] == 2 and st["skip:byte_copy"] == 1
    icm = {Path(r["relpath"]).name for r in _records(_entry(IDS[1]), raw)}
    assert "blast_003.png" in icm and not {"blast_002.png", "blast_004.png"} & icm
    p.write_text(json.dumps({**ml, "repeated_in_train_csv": ["blast_001.png"]}))
    with pytest.raises(AdapterError, match="repeated"):
        _records(_entry(IDS[0]), raw)


def test_refuses_until_the_member_review(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    e = _entry("kromp_blastocyst_icm", member_review=None)
    with pytest.raises(AdapterError, match="member review"):
        _records(e, raw)


def test_refuses_without_the_member_list(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    (m.FETCH_LISTS / "kromp_blastocyst_members.json").unlink()
    with pytest.raises(AdapterError, match="not built yet"):
        _records(_entry("kromp_blastocyst_te"), raw)


@pytest.mark.parametrize("extra", [TOP + "Gardner test gold.xlsx", TOP + "Clinical annotations.csv",
                                   TOP + "Images/blast_101.png", TOP + "evaluate.py", "_derived_x/y.png"])
def test_unlisted_file_on_disk_stops_the_adapter(tmp_path, monkeypatch, extra):
    raw = _setup(tmp_path, monkeypatch, values=VALUES, extra_files=[extra])
    monkeypatch.setattr(m, "read_table", lambda *a, **k: pytest.fail("the training CSV was read"))
    with pytest.raises(AdapterError, match="not on the member list"):
        _records(_entry("kromp_blastocyst_expansion"), raw)


def test_unknown_grade_value_raises(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values={**VALUES, "blast_002.png": ("7", "1", "1")})
    with pytest.raises(AdapterError, match="Table 1"):
        _records(_entry("kromp_blastocyst_expansion"), raw)


def test_label_values_must_equal_table1(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    with pytest.raises(AdapterError, match="Table 1"):
        _records(_entry("kromp_blastocyst_icm", label_values={"0": "A", "1": "B", "2": "C", "3": "A"}), raw)


def test_row_count_and_listed_images_must_match(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    ml = json.loads((m.FETCH_LISTS / "kromp_blastocyst_members.json").read_text())
    (m.FETCH_LISTS / "kromp_blastocyst_members.json").write_text(json.dumps({**ml, "train_images": 9}))
    with pytest.raises(AdapterError, match="8 images"):
        _records(_entry("kromp_blastocyst_expansion"), raw)


def test_missing_listed_image_raises(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    (raw / TOP / "Images" / "blast_003.png").unlink()
    with pytest.raises(AdapterError, match="not on disk"):
        _records(_entry("kromp_blastocyst_expansion"), raw)


def test_training_exclude_ids_are_skipped(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    (m.FETCH_LISTS / "x_exclude.json").write_text(json.dumps({"ids": ["blast_004.png"]}))
    e = _entry("kromp_blastocyst_expansion")
    e["training_exclude"] = {"ids_file": "x_exclude.json", "pattern": km.EXCLUDE_PATTERN}
    st = Counter()
    recs = _records(e, raw, st)
    assert "blast_004.png" not in {Path(r["relpath"]).name for r in recs} and st["skip:training_exclude"] == 1


def test_no_usable_split_reads_nothing(tmp_path, monkeypatch):
    raw = _setup(tmp_path, monkeypatch, values=VALUES)
    e = _entry("kromp_blastocyst_expansion")
    e["split"]["use"] = ["val"]
    monkeypatch.setattr(m, "read_table", lambda *a, **k: pytest.fail("the training CSV was read"))
    monkeypatch.setattr(m, "check_disk", lambda *a, **k: pytest.fail("the raw folder was walked"))
    assert _records(e, raw) == []


def test_grade_column_resolution():
    assert m.grade_column(["Image", "EXP silver", "ICM silver", "TE silver"], "icm", None) == "ICM silver"
    assert m.grade_column(["Image", "EXP", "ICM", "TE"], "te", None) == "TE"
    assert m.grade_column(["Image", "Expansion"], "expansion", None) == "Expansion"
    with pytest.raises(AdapterError):
        m.grade_column(["Image", "EXP", "EXP silver"], "expansion", None)
    with pytest.raises(AdapterError):
        m.grade_column(["Image", "ICM"], "te", None)
    assert m.grade_column(["Image", "TE_q"], "te", "TE_q") == "TE_q"


# ---- after the stamp: the committed member list ---------------------------------------------------------------------
@pytest.mark.skipif(not km.OUT.is_file(), reason="member list not built yet (after the stamp)")
def test_committed_member_list():
    data = json.loads(km.OUT.read_text())
    assert data["source"] == V3 and data["archive_bytes"] == 624187378
    assert data["earlier_version"]["source"] == V1 and data["earlier_version"]["archive_bytes"] == 624341289
    assert data["members"] == sorted([data["train_csv"], *data["images"].values()])
    assert data["sha256_of_names"] == km.names_sha256(data["members"]) and data["n_members"] == len(data["members"])
    assert not [n for n in data["members"] if "gold" in n.lower() or n.lower().endswith((".xlsx", ".py"))]
    assert data["train_images"] <= data["png_members"] - km.PAPER_TEST_IMAGES
    excl = json.loads(km.EXCLUDE_OUT.read_text())
    assert excl["count"] == len(excl["ids"]) == data["counts"]["excluded"]
    assert data["counts"]["kept"] + data["counts"]["excluded"] == data["train_images"]
