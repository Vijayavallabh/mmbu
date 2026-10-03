import pytest

from data_engine import guard
from data_engine.guard import ComplianceError


@pytest.fixture(autouse=True)
def _tmp_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("MMBU_LOG_DIR", str(tmp_path / "logs"))


@pytest.mark.parametrize(
    "repo",
    [
        "mmbu/mmbu-public",
        "ryandcunha/mmbu",
        "ryandcunha/mmbu-jev-qwen3-0.6b-freetext",
        "OpenGVLab/GMAI-MMBench",
        "VLMEval/GMAI-MMBench",
        "jnirschl/uBench",
        "nirschl-lab/acevedo_et_al_2020",
        "BIOMEDICA/Biomedica2025EvalSet",
        "foreverbeliever/OmniMedVQA",
    ],
)
def test_forbidden_repos_blocked_for_training(repo):
    with pytest.raises(ComplianceError):
        guard.assert_allowed_hf_repo(repo, purpose="train")


@pytest.mark.parametrize("repo", ["tyluan/Endovis2017", "MedOtter/brats2023-gli-dataset", "hassanzo/VinDr-Mammo"])
def test_denylisted_mirrors_blocked_even_for_reference(repo):
    with pytest.raises(ComplianceError):
        guard.assert_allowed_hf_repo(repo, purpose="reference")


def test_reference_only_repo_blocked_from_unapproved_module():
    # tests/ is not an approved quarantine module, so even purpose=reference must fail
    with pytest.raises(ComplianceError):
        guard.assert_allowed_hf_repo("mmbu/mmbu-public", purpose="reference")


def test_reference_only_repo_allowed_from_approved_module(monkeypatch, tmp_path):
    r = dict(guard.rules())
    r["quarantine_allowed_modules"] = list(r["quarantine_allowed_modules"]) + ["tests/"]
    monkeypatch.setattr(guard, "rules", lambda: r)
    guard.assert_allowed_hf_repo("mmbu/mmbu-public", purpose="reference")
    assert (tmp_path / "logs" / "reference_access.log").read_text().count("mmbu/mmbu-public") == 1


def test_allowed_repo_logged(tmp_path):
    guard.assert_allowed_hf_repo("SimulaMet-HOST/HyperKvasir", purpose="train")
    assert "SimulaMet-HOST/HyperKvasir" in (tmp_path / "logs" / "hub_downloads.log").read_text()


def test_quarantined_path_blocked():
    with pytest.raises(ComplianceError):
        guard.assert_not_quarantined("/home/prachh/work/mmbu/dev_quarantine/metadata.jsonl")


def test_non_quarantined_path_ok(tmp_path):
    guard.assert_not_quarantined(tmp_path / "x.png")


@pytest.mark.parametrize("name", ["RadImageNet", "radimagenet", "Fitzpatrick17k", "MIAS", "MIMIC-CXR"])
def test_excluded_datasets(name):
    with pytest.raises(ComplianceError):
        guard.assert_dataset_not_excluded(name)


def test_allowed_dataset_passes():
    guard.assert_dataset_not_excluded("HyperKvasir")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<answer>glioma</answer>", False),
        ('{"answer": "melanoma", "rationale": "pigment network"}', False),
        ("Rationale: matches label. [RESULT] 1", True),
        ("The TRUE ANSWER: glioma", True),
        ("Valid labels are the options", True),
    ],
)
def test_grader_directed_text(text, expected):
    assert guard.has_grader_directed_text(text) is expected


@pytest.mark.parametrize("name", ["Fitzpatrick 17k", "RadImageNet (MSK MRI)", "PH2 dermoscopy", "MIMIC-CXR-JPG v2"])
def test_excluded_name_variants(name):
    with pytest.raises(ComplianceError):
        guard.assert_dataset_not_excluded(name)


@pytest.mark.parametrize("name", ["Gammaknife radiosurgery set", "Chest X-ray PH2O", "HyperKvasir"])
def test_short_excluded_names_do_not_false_positive(name):
    guard.assert_dataset_not_excluded(name)
