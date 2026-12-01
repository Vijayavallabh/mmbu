"""Model card, training-data list and licence files of a submission folder (package/model_card.py and the builder).

Decided licence: CC BY-NC-SA 4.0 for both tracks (MMBU_PLAN.md 12.4b item 8). The card holds only the base model, the
parameter counts, the licence and the data disclosure (docs/compliance.md section 10), with no private links.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from package import model_card as M
from package import submission as S
from package.validate_submission import front_matter, validate
from tests.test_submission import _export

INV_COLS = ["dataset_id", "name", "version", "source_url", "licence", "licence_tier", "split_used_for_training",
            "attribution"]
LED_COLS = ["dataset_id", "name", "license_terms", "license_url", "tier", "status", "attribution_text"]
DATASETS = [  # id, licence text, licence URL, tier
    ("ds_by", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A"),
    ("ds_cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", "A"),
    ("ds_ncsa", "CC BY-NC-SA 4.0 plus terms", "https://creativecommons.org/licenses/by-nc-sa/4.0/", "B"),
    ("ds_sa", "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/", "A"),
    ("ds_custom", "Research use with citation", "https://example.org/terms", "B"),
    ("ds_unused", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A"),
]


def _tables(d: Path, rows=DATASETS, status="approved") -> tuple[Path, Path]:
    d.mkdir(parents=True, exist_ok=True)
    inv, led = d / "inventory.csv", d / "ledger.csv"
    with open(inv, "w", newline="") as f:
        w = csv.DictWriter(f, INV_COLS)
        w.writeheader()
        for i, lic, url, tier in rows:
            w.writerow({"dataset_id": i, "name": f"Dataset {i}", "version": "1", "source_url": f"https://example.org/{i}",
                        "licence": lic, "licence_tier": tier,
                        "split_used_for_training": "official train split(s) only, minus our group-hash holdout" if i
                        != "ds_cc0" else "no official split: released labelled data minus our group-hash holdout",
                        "attribution": f"Authors of {i} | 2024"})
    with open(led, "w", newline="") as f:
        w = csv.DictWriter(f, LED_COLS)
        w.writeheader()
        for i, lic, url, tier in rows:
            w.writerow({"dataset_id": i, "name": f"Dataset {i}", "license_terms": lic, "license_url": url, "tier": tier,
                        "status": status, "attribution_text": f"Authors of {i} | 2024, full citation"})
    return inv, led


def _meta(path: Path, counts: dict) -> Path:
    with open(path, "w") as f:
        for d, n in counts.items():
            for k in range(n):
                f.write(json.dumps({"sample_id": f"{d}{k}", "dataset_id": d, "task": "x"}) + "\n")
    return path


@pytest.fixture
def card_inputs(tmp_path):
    inv, led = _tables(tmp_path / "t")
    meta = _meta(tmp_path / "full.meta.jsonl", {"ds_by": 3, "ds_cc0": 1, "ds_ncsa": 2, "ds_sa": 1, "ds_custom": 1})
    return {"meta": [meta], "inventory": inv, "ledger": led,
            "teacher": "a Qwen3.5-9B fine-tuned on the same data", "generators": ["question paraphrases by model X"]}


def test_legal_code_is_the_pinned_cc_by_nc_sa_text():
    data = M.legal_code()
    assert hashlib.sha256(data).hexdigest() == M.LEGAL_CODE_SHA256
    text = data.decode()
    assert text.startswith("Attribution-NonCommercial-ShareAlike 4.0 International")
    assert "Section 3 -- License Conditions." in text and "NonCommercial" in text


@pytest.mark.parametrize("url,family", [
    ("https://creativecommons.org/licenses/by/4.0/", "CC BY 4.0"),
    ("http://creativecommons.org/licenses/by-nc/3.0/", "CC BY-NC 3.0"),
    ("https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode", "CC BY-NC-SA 4.0"),
    ("https://creativecommons.org/licenses/by-sa/4.0/", "CC BY-SA 4.0"),
    ("https://creativecommons.org/publicdomain/zero/1.0/", "CC0 1.0"),
    ("https://www.apache.org/licenses/LICENSE-2.0", "Apache-2.0"),
    ("https://example.org/terms", "dataset-specific terms"),
])
def test_licence_family(url, family):
    assert M.licence_family(url) == family


def test_disclosure_lists_only_trained_datasets_with_tiers(card_inputs):
    rows = M.dataset_rows(card_inputs["meta"])
    d = M.disclosure(rows, card_inputs["inventory"], card_inputs["ledger"])
    assert [r["dataset_id"] for r in d["datasets"]] == ["ds_by", "ds_cc0", "ds_custom", "ds_ncsa", "ds_sa"]
    assert d["n_datasets"] == 5 and d["n_rows"] == 8 and d["by_tier"] == {"A": 3, "B": 2}
    assert d["by_family"]["CC BY 4.0"] == 1 and d["by_family"]["dataset-specific terms"] == 1
    assert d["sharealike_only"] == ["ds_sa"]
    by_id = {r["dataset_id"]: r for r in d["datasets"]}
    assert by_id["ds_by"]["split"] == "official training split"
    assert by_id["ds_cc0"]["split"].startswith("no official split")


def test_disclosure_refuses_unknown_unapproved_or_private(tmp_path, card_inputs):
    with pytest.raises(SystemExit, match="missing"):
        M.disclosure({"nope": 1}, card_inputs["inventory"], card_inputs["ledger"])
    inv, led = _tables(tmp_path / "pending", status="pending")
    with pytest.raises(SystemExit, match="approved"):
        M.disclosure({"ds_by": 1}, inv, led)
    rows = [("ds_x", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A")]
    inv, led = _tables(tmp_path / "private", rows)
    text = inv.read_text().replace("https://example.org/ds_x", "/home/someone/raw/ds_x")
    inv.write_text(text)
    with pytest.raises(ValueError, match="private"):
        M.disclosure({"ds_x": 1}, inv, led)


def _build(tmp_path, card_inputs, **kw):
    exp = _export(tmp_path / "e")
    (exp / "LICENSE").write_text("Apache License\nVersion 2.0\n\n   Copyright 2026 Alibaba Cloud\n")
    out = tmp_path / "s"
    rep = S.build(exp, out, base="Qwen/Qwen3.5-0.8B", card=card_inputs, **kw)
    return exp, out, rep


def test_build_ships_licence_files_and_the_model_card(tmp_path, card_inputs):
    exp, out, rep = _build(tmp_path, card_inputs)
    assert rep["ok"], rep["errors"]
    assert (out / "LICENSE").read_bytes() == M.legal_code()
    assert (out / "LICENSE.base-model").read_bytes() == (exp / "LICENSE").read_bytes()
    card = (out / "README.md").read_text()
    meta = front_matter(card)
    assert meta["license"] == "cc-by-nc-sa-4.0" and meta["base_model"] == ["Qwen/Qwen3.5-0.8B"]
    assert meta["pipeline_tag"] == "image-text-to-text" and meta["language"] == ["en"]
    total = rep["params"]["total"]
    assert f"{total:,} total, {total:,} active" in card
    assert "**Non-commercial use only.**" in card and "[`LICENSE`](LICENSE)" in card
    assert "Copyright 2026 Alibaba Cloud" in card and "Apache License, Version 2.0" in card
    assert "[`LICENSE.base-model`](LICENSE.base-model)" in card
    assert "team TODO_TEAM_NAME" in card                     # the user fills the team name in
    assert "tier A (" in card and ": 3 datasets" in card and "tier B (" in card and ": 2 datasets" in card
    assert "[`TRAINING_DATA.md`](TRAINING_DATA.md)" in card and "8 examples" in card and "5 public" in card
    assert "Distillation teacher: a Qwen3.5-9B fine-tuned on the same data." in card
    assert "Synthetic text: question paraphrases by model X." in card
    assert "ShareAlike" in card and "`ds_sa`" in card
    for forbidden in ("/home/", "file://", "score", "accuracy"):
        assert forbidden not in card.lower()
    data = (out / "TRAINING_DATA.md").read_text()
    assert ("| Dataset ds_ncsa (`ds_ncsa`) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | B "
            "| official training split | https://example.org/ds_ncsa |") in data
    assert "| [dataset-specific terms](https://example.org/terms) |" in data
    assert "ds_unused" not in data and "- `ds_by`: Authors of ds_by \\| 2024, full citation" in data
    assert any("README.md" in w and w.startswith("PLACEHOLDER") for w in rep["warnings"])
    assert not validate(out, final=True)["ok"]


def test_card_without_training_meta_keeps_a_placeholder_and_no_sharealike(tmp_path):
    exp = _export(tmp_path / "e")
    rep = S.build(exp, tmp_path / "s", base="b", team_name="T042")
    card = (tmp_path / "s" / "README.md").read_text()
    assert "TODO: training data disclosure" in card and "ShareAlike:" not in card and "T042" in card
    assert any("README.md" in w for w in rep["warnings"]) and rep["ok"]


def test_trimmed_and_untied_models_describe_their_changes(tmp_path, card_inputs):
    exp = _export(tmp_path / "e")
    (exp / "trim_report.json").write_text(json.dumps({"source_rows": 248320, "kept": 127961}))
    S.build(exp, tmp_path / "s", base="b", card=card_inputs)
    card = (tmp_path / "s" / "README.md").read_text()
    assert "vocabulary was reduced from 248,320 to 127,961 tokens" in card
    assert "tied embedding counted once" in card


def test_validator_checks_card_licence_and_base_licence(tmp_path, card_inputs):
    _, out, rep = _build(tmp_path, card_inputs)
    assert rep["ok"]
    (out / "LICENSE").write_text("MIT")
    assert any("LICENSE is not the CC BY-NC-SA 4.0 legal code" in e for e in validate(out)["errors"])
    (out / "LICENSE").write_bytes(M.legal_code())
    (out / "LICENSE.base-model").unlink()
    assert any("LICENSE.base-model" in e for e in validate(out)["errors"])
    (out / "LICENSE.base-model").write_text("Apache License")
    card = (out / "README.md").read_text()
    (out / "README.md").write_text(card.replace("license: cc-by-nc-sa-4.0", "license: apache-2.0"))
    r = validate(out)
    assert r["ok"] and any("not the decided cc-by-nc-sa-4.0" in w for w in r["warnings"])
    (out / "README.md").write_text(card + "\nSee /home/someone/notes.\n")
    assert any("private reference" in e for e in validate(out)["errors"])
    (out / "README.md").write_text("# no front matter\n")
    assert any("front matter misses" in e for e in validate(out)["errors"])
    (out / "README.md").unlink()
    assert any("missing README.md" in e for e in validate(out)["errors"])


def test_cli_builds_the_card_from_training_meta(tmp_path, card_inputs):
    exp = _export(tmp_path / "e")
    args = ["--export", str(exp), "--out", str(tmp_path / "s"), "--base", "b", "--team-name", "T042",
            "--training-meta", str(card_inputs["meta"][0]), "--inventory", str(card_inputs["inventory"]),
            "--ledger", str(card_inputs["ledger"]), "--kd-teacher", "teacher T", "--text-generator", "gen G"]
    assert S.main(args) == 0
    card = (tmp_path / "s" / "README.md").read_text()
    assert yaml.safe_load(card.split("---")[1])["license"] == "cc-by-nc-sa-4.0"
    assert "Distillation teacher: teacher T." in card and "Synthetic text: gen G." in card


def test_identity_check_maps_the_base_licence(tmp_path, card_inputs):
    from package import identity_check as I
    exp, out, _ = _build(tmp_path, card_inputs)
    r = I.compare_files(exp, out)
    assert r["ok"], r["files"]
    assert r["files"]["LICENSE"].startswith("byte-identical") and "LICENSE.base-model" in r["files"]["LICENSE"]
    (out / "LICENSE.base-model").write_text("other")
    assert not I.compare_files(exp, out)["files_ok"]


def test_build_needs_the_base_licence_and_prefers_the_base_snapshot(tmp_path):
    exp = _export(tmp_path / "e")
    (exp / "LICENSE").unlink()
    with pytest.raises(SystemExit, match="LICENSE"):
        S.build(exp, tmp_path / "s", base="b")
    base = tmp_path / "base"
    base.mkdir()
    (base / "LICENSE").write_text("Apache License from the base snapshot")
    rep = S.build(exp, tmp_path / "s2", base="b", base_dir=base)
    assert rep["ok"], rep["errors"]
    assert (tmp_path / "s2" / "LICENSE.base-model").read_text() == "Apache License from the base snapshot"
    md = (tmp_path / "s2" / "MMBU_EVAL.md").read_text()
    assert "byte-identical to the base repository's `LICENSE`" in md and "`LICENSE` (this model's licence" in md


def test_card_states_the_non_commercial_reason_only_with_tier_b_data(tmp_path):
    rows = [("ds_by", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/", "A")]
    inv, led = _tables(tmp_path / "t", rows)
    meta = _meta(tmp_path / "m.meta.jsonl", {"ds_by": 2})
    S.build(_export(tmp_path / "e"), tmp_path / "s", base="b", card={"meta": [meta], "inventory": inv, "ledger": led})
    card = (tmp_path / "s" / "README.md").read_text()
    assert "Why non-commercial" not in card and "ShareAlike:" not in card and "tier A (" in card
