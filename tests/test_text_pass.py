"""tools/text_pass/correct.py: exact corrections or a refusal, untouched bytes, linked weights, the building commit's own
final validation, and the record. Synthetic packages in a temporary release folder; no real package is read."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess

import pytest

from package import submission as S
from tests.test_submission_final import full  # noqa: F401  (fixture: every input of a final package)
from tools.text_pass import correct as T

HEAD = subprocess.run(["git", "-C", str(T.REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
OUT = "text_pass_20261222"
ARVANITI = ("| Arvaniti et al. 2018 prostate cancer tissue microarrays (`arvaniti_tma_gleason`) | [CC0 1.0]"
            "(https://creativecommons.org/publicdomain/zero/1.0/) | A | official training split; holdout by patient | "
            "https://doi.org/10.7910/DVN/OCYCMP |\n"
            "| Another set (`other_set`) | [CC0 1.0](https://x.org) | A | no official split; holdout by patient | https://x.org |\n")
NA9 = "`arvaniti_tma_gleason` (CC0 1.0; official training split; holdout by patient; 1,035 training examples)"


def _freeze(rel, pkg, run, name="FREEZE_FINAL_20261221.json", at="2026-12-21T10:00:00+01:00", commit=HEAD, key="track3"):
    os.chmod(rel, 0o700)
    for p in pkg.iterdir():
        p.chmod(0o400)
    pkg.chmod(0o500)
    entry = {"run": run, "dir": str(pkg), "files": T.files_of(pkg), "params": 75, "differs_from_previous": ["x"]}
    (rel / name).write_text(json.dumps({"frozen_at": at, "code_commit": commit, "packages": {key: entry}}))


@pytest.fixture
def rel(full, tmp_path):  # noqa: F811
    """A release folder with one frozen, final-valid package of kind t3-dense-v94."""
    exp, _, kw, doc = full
    r = tmp_path / "release"
    r.mkdir()
    assert S.build(exp, r / "pkg", dev_examples=doc, **kw)["ok"]
    _freeze(r, r / "pkg", "soup_t3_08b_f1")
    yield r
    for p in r.rglob("*"):
        if p.is_dir():
            p.chmod(0o700)


@pytest.fixture(autouse=True)
def c1_spec(tmp_path):
    """The machinery is tested with C1 alone: the made-up package does not hold the real packages' other sentences."""
    spec = json.loads(T.SPEC.read_text())
    spec["corrections"] = [c for c in spec["corrections"] if c["id"] == "C1"]
    spec["forbidden"] = [f for f in spec["forbidden"] if f["id"] in ("C1", "C3", "C4")]
    (tmp_path / "c1.json").write_text(json.dumps(spec))
    return tmp_path / "c1.json"


def _state(d):
    return {p.name: (p.stat().st_ino, p.stat().st_mode, p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(d.iterdir())}


def _edit(rel, name, f):
    """Change a file of the frozen package and freeze it again (another package, not a tampered one)."""
    p = rel / "pkg" / name
    (rel / "pkg").chmod(0o700)
    p.chmod(0o600)
    p.write_bytes(f(p.read_bytes()))
    _freeze(rel, rel / "pkg", "soup_t3_08b_f1")


def _refused(rel, match, kind="t3-dense-v94", **kw):
    before = _state(rel / "pkg")
    kw = {"spec_path": rel.parent / "c1.json", **kw}
    with pytest.raises(T.Refused, match=match):
        T.run(rel / "pkg", kind, rel / OUT, **kw)
    assert _state(rel / "pkg") == before and not (rel / OUT).exists()


def _spec(tmp_path, change):
    spec = json.loads((tmp_path / "c1.json").read_text())
    change(spec)
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    return p


# --------------------------------------------------------------------------------------------------- the corrected copy
def test_copy_changes_only_the_listed_text_and_records_everything(rel, c1_spec):
    src, before = rel / "pkg", _state(rel / "pkg")
    listed = sorted(p.name for p in rel.glob("FREEZE_FINAL_*"))
    res = T.run(src, "t3-dense-v94", rel / OUT, c1_spec)
    dst, rec = rel / OUT / "pkg_t1", json.loads((rel / OUT / "TEXT_PASS_pkg_t1.json").read_text())
    after = _state(dst)
    assert _state(src) == before                                     # inode, mode, mtime and bytes of the original
    assert after.keys() == before.keys() and res["corrections"] == ["C1"]
    assert [n for n in after if after[n][3] != before[n][3]] == ["MMBU_EVAL.md"]
    c1 = next(c for c in T.load_spec()["corrections"] if c["id"] == "C1")
    old, new = before["MMBU_EVAL.md"][3].decode(), after["MMBU_EVAL.md"][3].decode()
    assert new == old.replace(c1["old"], c1["new"]) and "never used for model selection" not in new
    assert new[new.index("### Example 1: "):] == old[old.index("### Example 1: "):]
    assert [n for n in after if after[n][0] == before[n][0]] == ["model.safetensors"]      # linked; the rest are new files
    assert all(p.stat().st_mode & 0o777 == 0o400 for p in dst.iterdir()) and dst.stat().st_mode & 0o777 == 0o500
    assert rec["package"]["files"] == {n: {**v, "how": {"model.safetensors": "linked", "MMBU_EVAL.md": "corrected"}.get(n, "copied")}
                                       for n, v in T.files_of(dst).items()}
    assert rec["derives_from"]["dir"] == str(src) and rec["derives_from"]["code_commit"] == HEAD
    assert [c["file"] for c in rec["changed_files"]] == ["MMBU_EVAL.md"] and rec["validation"]["ok"] is True
    assert rec["corrections"][0]["old"] == c1["old"] and "differs_from_previous" not in rec["package"]
    assert sorted(p.name for p in rel.rglob("FREEZE_FINAL_*")) == listed                   # no new file of that name
    assert sorted(p.name for p in (rel / OUT).iterdir()) == ["TEXT_PASS_pkg_t1.json", "pkg_t1"]
    with pytest.raises(T.Refused, match="never replaced"):
        T.run(src, "t3-dense-v94", rel / OUT, c1_spec)
    assert _state(dst) == after
    with pytest.raises(T.Refused, match="--suffix must be"):
        T.run(src, "t3-dense-v94", rel / OUT, c1_spec, "/../x")


def test_check_writes_nothing(rel, c1_spec, capsys):
    names, before = sorted(p.name for p in rel.iterdir()), _state(rel / "pkg")
    assert T.main(["--package", str(rel / "pkg"), "--kind", "t3-dense-v94", "--check", "--corrections", str(c1_spec)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["checked_only"] and out["corrections"] == ["C1"] and out["code_commit"] == HEAD
    assert sorted(p.name for p in rel.iterdir()) == names and _state(rel / "pkg") == before


def test_the_oldest_record_names_the_building_commit(rel):
    e = json.loads((rel / "FREEZE_FINAL_20261221.json").read_text())["packages"]["track3"]
    (rel / "FREEZE_FINAL_20261222_x.json").write_text(json.dumps(
        {"frozen_at": "2026-12-22T14:00:00+0100", "code_commit": "f" * 40, "packages": {"previous_track3": e}}))
    assert T.frozen(rel / "pkg", rel)["code_commit"] == HEAD
    (rel / "FREEZE_FINAL_20261222_x.json").write_text(json.dumps(
        {"frozen_at": "2026-12-22T14:00:00+0100", "code_commit": "f" * 40, "packages": {"previous_track3": {**e, "files": {}}}}))
    _refused(rel, "records disagree")


# ------------------------------------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("change,match", [
    (lambda b: b.replace(b"were never used for model selection", b"were not used"), "found 0 times"),
    (lambda b: b.replace(b"\n## Known issues", b"\nThe examples are a load check only and were never used for model selection."
                                               b"\n## Known issues"), "found 2 times"),
    (lambda b: b + b"\nWe trained with a load-balancing loss.\n", r"C3: MMBU_EVAL.md line \d+ still matches"),
    (lambda b: b + b"\nThe router auxiliary loss was on.\n", "C3"),
    (lambda b: b.replace(b"### Example 1: ", b"### Sample 1: "), "where the protected part starts"),
])
def test_text_that_is_not_as_expected_is_refused(rel, change, match):
    _edit(rel, "MMBU_EVAL.md", change)
    _refused(rel, match)


@pytest.mark.parametrize("kind,match", [("t2-9b-v94", "not of kind"), ("t3-moe-x", "not of kind"), ("t9", "unknown kind")])
def test_another_kind_is_refused(rel, kind, match):
    _refused(rel, match, kind=kind)


def test_another_run_of_the_same_base_is_refused(rel):
    _freeze(rel, rel / "pkg", "soup_t3_08b_v94")
    _refused(rel, "not of kind")


def test_a_package_that_is_not_the_frozen_one_is_refused(rel):
    p = rel / "pkg" / "TRAINING_DATA.md"
    p.chmod(0o600)
    _refused(rel, "is writable")
    p.write_bytes(p.read_bytes() + b"x")
    p.chmod(0o400)
    _refused(rel, r"differs from .*TRAINING_DATA.md")
    (rel / "FREEZE_FINAL_20261221.json").unlink()
    _refused(rel, "no FREEZE_FINAL")


def test_extra_entries_are_refused(rel):
    pkg = rel / "pkg"
    pkg.chmod(0o700)
    (pkg / "link.md").symlink_to(pkg / "README.md")
    pkg.chmod(0o500)
    _refused(rel, "not a regular file")


@pytest.mark.parametrize("name", ["other", "text_pass_x"])
def test_the_output_folder_has_a_fixed_place(rel, name):
    with pytest.raises(T.Refused, match="--out-root must be"):
        T.run(rel / "pkg", "t3-dense-v94", rel / name)
    with pytest.raises(T.Refused, match="--out-root must be"):
        T.run(rel / "pkg", "t3-dense-v94", rel / "pkg" / OUT)
    assert not (rel / name).exists()


def test_a_correction_that_breaks_the_final_validation_leaves_nothing(rel, tmp_path):
    def todo(s):
        s["corrections"][0]["new"] = "TODO: say how the examples were used."
    _refused(rel, "corrected copy fails the final validation", spec_path=_spec(tmp_path, todo))


def test_a_correction_inside_the_examples_is_refused(rel, tmp_path):
    def inside(s):
        s["corrections"][0].update(old="finding 1", new="finding 9", count=1)
        s["forbidden"] = []
    _edit(rel, "MMBU_EVAL.md", lambda b: b)
    _refused(rel, "the protected part would change", spec_path=_spec(tmp_path, inside))


@pytest.mark.parametrize("change,match", [
    (lambda s: s["corrections"][0].update(file="config.json"), "not one of the generated texts"),
    (lambda s: s["corrections"][0].update(count=0), "malformed"),
    (lambda s: s["corrections"][0].update(kinds=["t9"]), "unknown or no package kind"),
    (lambda s: s["corrections"].append(copy.deepcopy(s["corrections"][0])), "repeated correction ids"),
    (lambda s: s["corrections"].append(dict(s["corrections"][0], id="C9", new="y")), "touches the same text"),
])
def test_a_malformed_list_is_refused(rel, tmp_path, change, match):
    _refused(rel, match, spec_path=_spec(tmp_path, change))


def test_the_command_line_refuses_uncommitted_code(rel, monkeypatch, capsys):
    monkeypatch.setattr(T, "tool_state", lambda: {"commit": HEAD, "uncommitted": True})
    assert T.main(["--package", str(rel / "pkg"), "--kind", "t3-dense-v94", "--out-root", str(rel / OUT)]) == 1
    assert "REFUSED: tools/text_pass has uncommitted changes" in capsys.readouterr().err and not (rel / OUT).exists()


# --------------------------------------------------------------------------------------------------- C2 to C4 in the list
def _texts(kind, md="", card="", data=""):
    """The three texts with every old text of the kind's corrections, except those that the given parts already hold."""
    t = {"MMBU_EVAL.md": md, "README.md": card, "TRAINING_DATA.md": data}
    for c in T.load_spec()["corrections"]:
        if kind in c["kinds"] and c["old"] not in t[c["file"]]:
            t[c["file"]] = f"{c['old']} rest\n{t[c['file']]}" if c["old"].startswith("\n") else f"{t[c['file']]}\n{c['old']} rest"
    t["MMBU_EVAL.md"] += "\n### Example 1: x\n"
    return {n: v.encode() for n, v in t.items()}


@pytest.mark.parametrize("kind", sorted(T.load_spec()["kinds"]))
def test_every_correction_of_a_kind_replaces_exactly_its_text(kind):
    spec, t = T.load_spec(), _texts(kind)
    out, made = T.correct(t, spec, kind)
    want = {n: b.decode() for n, b in t.items()}
    for c in made:
        want[c["file"]] = want[c["file"]].replace(c["old"], c["new"])
    assert {n: b.decode() for n, b in {**t, **out}.items()} == want
    assert [c["id"] for c in made] == [c["id"] for c in spec["corrections"] if kind in c["kinds"]]
    for c in made:
        assert want[c["file"]].count(c["new"]) == 1


def test_the_overlap_sentences_of_card_and_data_list_agree():
    new = {c["id"]: c["new"] for c in T.load_spec()["corrections"]}
    assert new["S1-card"] == new["S1-data"]
    assert new["S2-card"].split(").", 1)[1] == new["S2-data"].split(").", 1)[1]
    assert all(w in new["S2-card"] for w in ("ISIC 2016", "ISIC 2017", "ISIC 2018 (Tasks 1 and 2)", "ISIC 2019", "Cholec80"))
    assert ("training sets (we removed most of the ISIC 2016 test images from these two sets, but not all, and some were trained "
            "on), possibly up to three ISIC 2017 validation images in the ISIC 2016 training set, and Cholec80") in new["S2-card"]


def test_x2_is_no_kind_because_its_own_generator_writes_the_corrected_texts():
    with pytest.raises(T.Refused, match="unknown kind"):
        T.check_kind(None, {}, T.load_spec(), "t3-moe-x2")


def test_c2_adds_the_known_issue_to_x_alone():
    gdn = S.GDN_PREFILL_ISSUE.format(ok="")
    md = f"## Known issues\n\n- first\n- {gdn}\n- last"
    out, made = T.correct(_texts("t3-moe-x", md=md), T.load_spec(), "t3-moe-x")
    new = out["MMBU_EVAL.md"].decode()
    assert "C2" in [c["id"] for c in made]
    assert re.search(r"\n- first\n- Token limit: [^\n]*14,204[^\n]*4,096-token limit[^\n]*does not parse[^\n]*\n- With vLLM 0\.19\.1", new)
    assert f"\n- {gdn}\n- last" in new
    for kind in ("t3-dense-v94", "t2-9b-v94", "t2-27b-v94"):
        out, made = T.correct(_texts(kind, md=md), T.load_spec(), kind)
        assert "C2" not in [c["id"] for c in made] and "Token limit" not in out["MMBU_EVAL.md"].decode()


@pytest.mark.parametrize("kind", ["t2-9b-v96a", "t2-27b-v96a"])
def test_c4_corrects_the_three_places_of_arvaniti_and_no_other_dataset(kind):
    t = _texts(kind, card=f"- Added in the last training-data round: 2 dataset entries: {NA9}; `other_set` (CC0 1.0; holdout by patient).\n",
               data=f"## Entries\n\n- {NA9}\n- `other_set` (CC0 1.0; holdout by patient)\n\n{ARVANITI}")
    out, made = T.correct(t, T.load_spec(), kind)
    assert {"C4-table", "C4-list", "C4-card"} <= {c["id"] for c in made}
    card, data = out["README.md"].decode(), out["TRAINING_DATA.md"].decode()
    phrase = "holdout by tissue spot, row pair or grid column, depending on the microarray (the release names no patients)"
    assert card.count(phrase) == 1 and data.count(phrase) == 2
    assert card.count("holdout by patient") == 1 and data.count("holdout by patient") == 2          # other_set's own


def test_the_wrong_data_kind_is_refused_both_ways():
    with pytest.raises(T.Refused, match="C4: TRAINING_DATA.md line 1 still matches"):
        T.correct(_texts("t2-9b-v94", data=ARVANITI), T.load_spec(), "t2-9b-v94")
    with pytest.raises(T.Refused, match="C4-table: old text found 0 times"):
        T.correct(_texts("t2-9b-v94"), T.load_spec(), "t2-9b-v96a")


def test_an_already_corrected_text_is_refused():
    out, _ = T.correct(_texts("t3-dense-v94"), T.load_spec(), "t3-dense-v94")
    with pytest.raises(T.Refused, match="found 0 times"):
        T.correct({**_texts("t3-dense-v94"), **out}, T.load_spec(), "t3-dense-v94")
