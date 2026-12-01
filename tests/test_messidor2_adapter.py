"""Messidor-2 adapter on a synthetic release: the image zip cut into byte parts that sit STORED inside Messidor2.zip and are
read in place, the pairing CSV (extracted copy), Google's grade table (joined by name or name stem; gradable-flag
semantics), ungradable rows, pixel copies (collapsed on equal grades, dropped on conflicting grades), examination groups
merged through copies and repeat visits, holdout 0, the guards, the kaggle ref's landing place, and the registry /
fetch_config / ledger entries."""
import csv
import io
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, PngImagePlugin

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import messidor2 as M

REPO = Path(__file__).resolve().parents[1]
YAML = REPO / "data_engine/registry/datasets/messidor2_dr_grading.yaml"
CODES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}
PAIRING = [("20051020_00001_0100_PP.png", "20051020_00002_0100_PP.png"),     # exam A
           ("20051202_00003_0400_PP.png", "20051202_00004_0400_PP.png"),     # exam B
           ("20051202_00005_0400_PP.png", "20051202_00006_0400_PP.png"),     # exam C = pixel copy of exam B
           ("IM000001.JPG", "IM000002.JPG"),                                 # exam D
           ("IM000003.JPG", "IM000004.JPG")]                                 # exam E: repeat visit of exam A
GRADES = {"20051020_00001_0100_PP.png": ("0", "1"), "20051020_00002_0100_PP.png": ("2", "1"),
          "20051202_00003_0400_PP.png": ("1", "1"), "20051202_00005_0400_PP.png": ("1", "1"),   # copies, equal grades
          "20051202_00004_0400_PP.png": ("3", "1"), "20051202_00006_0400_PP.png": ("4", "1"),   # copies, grades differ
          "IM000001.JPG": ("4", "1"), "IM000002.JPG": ("", "0"),                                # IM000002 ungradable
          "IM000003.JPG": ("0", "1"), "IM000004.JPG": ("1", "1")}
COPIES = [["20051202_00003_0400_PP.png", "20051202_00005_0400_PP.png"],
          ["20051202_00004_0400_PP.png", "20051202_00006_0400_PP.png"]]
SAME = [["20051020_00002_0100_PP.png", "IM000004.JPG"]]


def _arr(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (12, 18, 3), dtype=np.uint8)


def _encode(a: np.ndarray, fmt: str, tag: str = "") -> bytes:
    b = io.BytesIO()
    if fmt == "PNG":
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", tag)                  # copies differ in bytes, not in pixels
        Image.fromarray(a).save(b, format="PNG", pnginfo=info)
    else:
        Image.fromarray(a).save(b, format="JPEG", quality=95)
    return b.getvalue()


def images() -> dict[str, bytes]:
    out = {}
    for k, (left, right) in enumerate(PAIRING):
        for j, name in enumerate((left, right)):
            fmt = "PNG" if name.endswith(".png") else "JPEG"
            seed = 10 * k + j
            if k == 2:                                 # exam C: the pixels of exam B
                seed = 10 * 1 + j
            out[name] = _encode(_arr(seed), fmt, tag=name)
    return out


def pairing_csv() -> bytes:
    return ("left;right \r\n" + "".join(f"{a};{b}\r\n" for a, b in PAIRING)).encode()


def make_release(tmp: Path, imgs: dict[str, bytes] | None = None, extra_inner: dict[str, bytes] | None = None,
                 deflate_parts: bool = False, grades: dict | None = None, header=None) -> Path:
    raw = tmp / "raw"
    imgs = images() if imgs is None else imgs
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr(zipfile.ZipInfo("IMAGES/"), b"")
        for name, data in sorted(imgs.items()):
            z.writestr("IMAGES/" + name, data,
                       compress_type=zipfile.ZIP_STORED if name.endswith(".png") else zipfile.ZIP_DEFLATED)
        for name, data in (extra_inner or {}).items():
            z.writestr(name, data)
    blob = inner.getvalue()
    cut = [0, len(blob) // 3, 2 * len(blob) // 3, len(blob)]
    (raw / "_downloads").mkdir(parents=True)
    with zipfile.ZipFile(raw / "_downloads" / "Messidor2.zip", "w") as z:
        for i in range(3):
            z.writestr(f"Messidor2/IMAGES.zip.00{i + 1}", blob[cut[i]:cut[i + 1]],
                       compress_type=zipfile.ZIP_DEFLATED if deflate_parts else zipfile.ZIP_STORED)
        z.writestr("Messidor2/messidor-2.csv", pairing_csv())
    (raw / "Messidor2").mkdir()
    (raw / "Messidor2" / "messidor-2.csv").write_bytes(pairing_csv())
    g = raw / "_fetch" / "kaggle"
    g.mkdir(parents=True)
    with open(g / "messidor_data.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header or ["image_id", "adjudicated_dr_grade", "adjudicated_dme", "adjudicated_gradable"])
        for name, (grade, gradable) in sorted((GRADES if grades is None else grades).items()):
            w.writerow([name, grade, "0" if grade else "", gradable])
    return raw


def entry(raw: Path, **args) -> dict:
    e = yaml.safe_load(YAML.read_text())
    a = dict(e["adapter_args"])
    a.update(archive_bytes=(raw / "_downloads" / "Messidor2.zip").stat().st_size,
             image_parts=[f"Messidor2/IMAGES.zip.00{i}" for i in (1, 2, 3)],
             expected_counts={"images": 10, "exams": 5, "png": 6, "jpg": 4}, pixel_copies=COPIES, same_retina=SAME)
    a.update(args)
    e["adapter_args"] = a
    return e


def run(raw: Path, tmp: Path, **args):
    stats = Counter()
    return list(iter_dataset(entry(raw, **args), raw, tmp / "work", stats, source="raw")), stats


def test_records(tmp_path):
    raw = make_release(tmp_path)
    recs, stats = run(raw, tmp_path)
    by = {Path(r["relpath"]).name: r for r in recs}
    assert sorted(by) == ["20051020_00001_0100_PP.png", "20051020_00002_0100_PP.png", "20051202_00003_0400_PP.png",
                          "IM000001.JPG", "IM000003.JPG", "IM000004.JPG"]
    assert {n: r["labels"] for n, r in by.items()} == {
        "20051020_00001_0100_PP.png": ["No DR"], "20051020_00002_0100_PP.png": ["Moderate"],
        "20051202_00003_0400_PP.png": ["Mild"], "IM000001.JPG": ["Proliferative"], "IM000003.JPG": ["No DR"],
        "IM000004.JPG": ["Mild"]}
    # groups: exam A merged with exam E (repeat visit), exam B with exam C (pixel copy); key = lowest left-image name
    assert {n: r["group"] for n, r in by.items()} == {
        "20051020_00001_0100_PP.png": "20051020_00001_0100_PP.png", "20051020_00002_0100_PP.png": "20051020_00001_0100_PP.png",
        "IM000003.JPG": "20051020_00001_0100_PP.png", "IM000004.JPG": "20051020_00001_0100_PP.png",
        "20051202_00003_0400_PP.png": "20051202_00003_0400_PP.png", "IM000001.JPG": "IM000001.JPG"}
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    assert stats["dup_copies_collapsed"] == 1 and stats["skip:dup_grade_conflict"] == 2 and stats["skip:ungradable"] == 1
    src = images()
    for n, r in by.items():                            # byte-identical copies in the caller's work folder
        assert Path(r["image"]).read_bytes() == src[n]
        assert Path(r["image"]).is_relative_to(tmp_path / "work") and r["relpath"] == "IMAGES/" + n
        assert r["size"] == [18, 12]
    assert not list(raw.rglob("IMAGES.zip*"))          # the parts are never written out


def test_reuses_extracted_images(tmp_path):
    raw = make_release(tmp_path)
    recs, _ = run(raw, tmp_path)
    p = Path(recs[0]["image"])
    t0 = p.stat().st_mtime_ns
    run(raw, tmp_path)
    assert p.stat().st_mtime_ns == t0


def test_grade_names_joined_by_stem(tmp_path):
    """A grade table that spells the JPEG extension in lower case joins by name stem, with the same records."""
    raw = make_release(tmp_path, grades={n.replace(".JPG", ".jpg"): v for n, v in GRADES.items()})
    recs, stats = run(raw, tmp_path)
    exact, exact_stats = run(make_release(tmp_path / "exact"), tmp_path / "exact")

    def key(rs):
        return sorted((r["relpath"], r["labels"], r["group"]) for r in rs)
    assert key(recs) == key(exact) and len(recs) == 6
    assert stats["grade_rows_joined_by_stem"] == 4 and "grade_rows_joined_by_stem" not in exact_stats


def test_gradable_flag_semantics(tmp_path):
    g = dict(GRADES)
    g.update({"IM000001.JPG": ("4", "True"), "20051020_00001_0100_PP.png": ("0", "1.0"),   # accepted spellings of 1
              "IM000003.JPG": ("0", ""),                                                     # no flag: no record
              "IM000004.JPG": ("", "1")})                                                    # gradable, no grade
    recs, stats = run(make_release(tmp_path, grades=g), tmp_path)
    assert {Path(r["relpath"]).name: r["labels"] for r in recs} == {
        "20051020_00001_0100_PP.png": ["No DR"], "20051020_00002_0100_PP.png": ["Moderate"],
        "20051202_00003_0400_PP.png": ["Mild"], "IM000001.JPG": ["Proliferative"]}
    assert stats["skip:ungradable"] == 1 and stats["skip:no_gradable_flag"] == 1
    assert stats["skip:gradable_without_grade"] == 1


def test_kaggle_ref_lands_where_the_adapter_reads(tmp_path, monkeypatch):
    """The entry's kaggle ref, routed by data_engine.download as it will be after the human stamp (the repo's in-memory
    test approval helper, a fake Kaggle response, no network), puts messidor_data.csv where adapter_args.grades points:
    version 1 is pinned, the manual ref stays a human step and the documentation ref is never fetched."""
    import data_engine.download as DL
    import data_engine.fetchers as F
    from tests.test_download import _approved
    raw = make_release(tmp_path)
    grades_csv = (raw / "_fetch" / "kaggle" / "messidor_data.csv").read_bytes()
    shutil.rmtree(raw / "_fetch")
    raw = raw.rename(tmp_path / "messidor2")             # the group folder below a raw root
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:                 # the Kaggle dataset zip: both files at its root
        z.writestr("messidor_data.csv", grades_csv)
        z.writestr("messidor_readme.txt", b"synthetic readme")
    seen, urls = [], []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=0):
        urls.append(req.full_url)
        return Resp(buf.getvalue())

    real_fetch = F.kaggle_fetch

    def fake_run(method, ref, group, dest, size_gb, budget=None):
        seen.append((method, ref, group, dest))
        return {"ref": ref, "files": [str(p) for p in real_fetch(ref, dest, token="KGAT_test", opener=opener)]}
    monkeypatch.setattr(F, "kaggle_token", lambda: "KGAT_test")
    monkeypatch.setattr(F, "run_fetcher", fake_run)
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    e = entry(raw)
    log = DL.download_dataset(e["id"], tmp_path, _approved(e), {e["id"]: e})
    assert seen == [("kaggle", "google-brain/messidor2-dr-grades/1", "messidor2", raw / "_fetch" / "kaggle")]
    assert urls == ["https://www.kaggle.com/api/v1/datasets/download/google-brain/messidor2-dr-grades"
                    "?datasetVersionNumber=1"]
    assert (raw / e["adapter_args"]["grades"]).read_bytes() == grades_csv
    assert (raw / "_fetch" / "kaggle" / "messidor_readme.txt").is_file()
    assert any(a.startswith("manual: ") for a in log["human_actions"])
    assert any("www.kaggle.com/datasets/google-brain" in s for s in log["skipped"])
    recs, _ = run(raw, tmp_path)
    assert len(recs) == 6


@pytest.mark.parametrize("breakage", ["grade_row_missing", "grade_extra", "grade_header", "pairing_missing", "copy_differs",
                                      "deflated_parts", "work_in_raw", "counts", "archive_bytes", "stray_member",
                                      "bad_codes", "bad_pair", "no_pairing_csv", "no_grades", "grade_stem_clash",
                                      "grade_unreadable", "grade_out_of_range", "flag_bad"])
def test_guards(tmp_path, breakage, monkeypatch):
    kw, args = {}, {}
    if breakage == "grade_row_missing":
        kw["grades"] = {k: v for k, v in GRADES.items() if k != "IM000003.JPG"}
    elif breakage == "grade_extra":
        kw["grades"] = {**GRADES, "IM000099.JPG": ("0", "1")}
    elif breakage == "grade_stem_clash":                 # two rows for one image, spelt two ways
        kw["grades"] = {**GRADES, "IM000003.jpg": ("0", "1")}
    elif breakage == "grade_unreadable":
        kw["grades"] = {**GRADES, "IM000003.JPG": ("x", "1")}
    elif breakage == "grade_out_of_range":
        kw["grades"] = {**GRADES, "IM000003.JPG": ("5", "1")}
    elif breakage == "flag_bad":
        kw["grades"] = {**GRADES, "IM000003.JPG": ("0", "2")}
    elif breakage == "grade_header":
        kw["header"] = ["image", "dr_grade", "dme", "gradable"]
    elif breakage == "copy_differs":
        args["pixel_copies"] = [["20051020_00001_0100_PP.png", "20051020_00002_0100_PP.png"]]
    elif breakage == "deflated_parts":
        kw["deflate_parts"] = True
    elif breakage == "counts":
        args["expected_counts"] = {"images": 11}
    elif breakage == "archive_bytes":
        args["archive_bytes"] = 1
    elif breakage == "stray_member":
        kw["extra_inner"] = {"IMAGES/readme.txt": b"x"}
    elif breakage == "bad_codes":
        args["label_codes"] = {0: "No DR", 1: "Mild"}
    elif breakage == "bad_pair":
        args["same_retina"] = [["IM000001.JPG", "IM000099.JPG"]]
    raw = make_release(tmp_path, **kw)
    if breakage == "pairing_missing":
        (raw / "Messidor2" / "messidor-2.csv").write_bytes(pairing_csv().replace(b"IM000004.JPG", b"IM000099.JPG"))
    elif breakage == "work_in_raw":
        import data_engine.download as D
        monkeypatch.setattr(D, "RAW", tmp_path)            # the work folder tmp/work now lies inside the "raw root"
    elif breakage == "no_pairing_csv":
        (raw / "Messidor2" / "messidor-2.csv").unlink()
    elif breakage == "no_grades":
        (raw / "_fetch" / "kaggle" / "messidor_data.csv").unlink()
    with pytest.raises(AdapterError):
        run(raw, tmp_path, **args)


def test_pure_helpers(tmp_path):
    p = tmp_path / "p.csv"
    p.write_bytes(pairing_csv())
    assert M.read_pairing(p) == PAIRING
    p.write_text("a;b\nIM000001.JPG;IM000002.JPG\n")
    with pytest.raises(AdapterError):
        M.read_pairing(p)
    assert [M._int_or_none(x, "g") for x in ("2", "2.0", "", " nan ")] == [2, 2, None, None]
    for bad in ("1.5", "x"):
        with pytest.raises(AdapterError):
            M._int_or_none(bad, "g")
    assert [M._flag(x) for x in ("1", "0", "1.0", "True", "false", "", "nan")] == [1, 0, 1, 1, 0, None, None]
    for bad in ("2", "-1", "yes"):
        with pytest.raises(AdapterError):
            M._flag(bad)
    joined, n = M.join_grades(["20051020_00001_0100_PP.png", "IM000001.JPG"],
                              {"20051020_00001_0100_PP.png": (0, 1), "IM000001.jpg": (2, 1)})
    assert joined == {"20051020_00001_0100_PP.png": (0, 1), "IM000001.JPG": (2, 1)} and n == 1
    assert M.join_grades(["IM000001.JPG"], {"IM000001.JPG": (0, 1)}) == ({"IM000001.JPG": (0, 1)}, 0)
    for rows in ({"IM000001.jpg": (0, 1), "IM000001.png": (0, 1)},      # two rows for one stem
                 {"IM000002.JPG": (0, 1)}):                              # a row without an image
        with pytest.raises(AdapterError):
            M.join_grades(["IM000001.JPG"], rows)
    g = M.exam_groups([("b1", "b2"), ("a1", "a2"), ("c1", "c2")], [["c2", "b1"], ["b2", "a1"]])
    assert set(g.values()) == {"a1"}                   # chained links: one group keyed by the lowest left name
    assert M.exam_groups([("b1", "b2"), ("a1", "a2")], []) == {"b1": "b1", "b2": "b1", "a1": "a1", "a2": "a1"}


def test_registry_fetch_config_and_ledger():
    e = yaml.safe_load(YAML.read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "messidor2"
    assert a["holdout_frac"] == 0 and e["split"]["use"] == ["train"] and e["split"]["group_key"] == "examination"
    assert {int(k): v for k, v in a["label_codes"].items()} == CODES
    assert set(CODES.values()) == {lab["native"] for lab in e["labels"]}
    assert a["image_parts"] == [f"Messidor2/IMAGES.zip.00{i}" for i in (1, 2, 3, 4)] and a["archive_bytes"] == 2455224292
    assert a["expected_counts"] == {"images": 1748, "exams": 874, "png": 1058, "jpg": 690}
    assert len(a["pixel_copies"]) == 4 and len(a["same_retina"]) == 8
    assert all(M.NAME.fullmatch(n) for p in a["pixel_copies"] + a["same_retina"] for n in p)
    lic = e["license"]
    assert lic["tier"] == "B" and lic["redistribution_ok"] is False and lic["commercial_ok"] is False
    manual = [r for r in e["source"]["download"] if r.get("filename") == "Messidor2.zip"]
    assert len(manual) == 1 and manual[0]["bytes"] == 2455224292 and len(manual[0]["sha256"]) == 64
    assert any(r["method"] == "kaggle" and r["ref"] == "google-brain/messidor2-dr-grades/1" for r in e["source"]["download"])
    fc = yaml.safe_load((REPO / "data_engine/fetch_config.yaml").read_text())["messidor2"]["extract"]
    assert fc["manual_reviewed"] is True and fc["include_from"] == "fetch_lists/messidor2_members.json"
    from data_engine.download import include_names
    assert include_names(fc) == frozenset({"Messidor2/messidor-2.csv"})
    from data_engine.registry.ledger import load_ledger, terms_hash
    row = load_ledger()["messidor2_dr_grading"]
    assert row["terms_hash"] == terms_hash(e) and row["status"] in ("pending", "approved") and row["tier"] == "B"
