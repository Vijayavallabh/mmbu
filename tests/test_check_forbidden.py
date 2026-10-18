from tools import check_forbidden as cf


def _write(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_forbidden_string_flagged_in_code(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "REPO", tmp_path)
    f = _write(tmp_path, "data_engine/adapters/bad.py", "SRC = 'mmbu/mmbu-public'\n")
    findings = cf.scan([f], ["mmbu-public"])
    assert len(findings) == 1 and findings[0].startswith("FORBIDDEN")


def test_forbidden_string_allowed_in_docs_and_allowed_modules(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "REPO", tmp_path)
    files = [
        _write(tmp_path, "docs/notes.md", "never use mmbu-public"),
        _write(tmp_path, "eval/harness_replica/sanity/check.py", "DEV = 'mmbu-public'"),
        _write(tmp_path, "data_engine/decontam/build_reference_hashes.py", "REF = 'mmbu-public'"),
    ]
    assert cf.scan(files, ["mmbu-public"]) == []


def test_secret_flagged_everywhere(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "REPO", tmp_path)
    token = "hf_" + "a" * 34
    files = [
        _write(tmp_path, "docs/leak.md", f"token {token}"),
        _write(tmp_path, "train/run.sh", f"export HF_TOKEN={token}"),
    ]
    files.append(_write(tmp_path, "data_engine/x.py", "KAGGLE = 'KGAT_" + "0f" * 16 + "'"))
    findings = cf.scan(files, [])
    assert len(findings) == 3 and all(f.startswith("SECRET") for f in findings)


def test_repo_is_clean():
    # The real repository must pass its own scan (this is also run by init.sh).
    assert cf.main() == 0


def test_registry_yaml_scanned_on_actionable_fields_only(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "REPO", tmp_path)
    note = _write(tmp_path, "data_engine/registry/datasets/a.yaml",
                  "id: a\nnotes: 'listed among mmbu-public sources; decontaminate'\nsource: {url: https://x.org}\n")
    ref = _write(tmp_path, "data_engine/registry/datasets/b.yaml",
                 "id: b\nsource: {url: https://x.org, download: [{method: hf, ref: mmbu/mmbu-public}]}\n")
    assert cf.scan([note], ["mmbu-public"]) == []
    assert len(cf.scan([ref], ["mmbu-public"])) == 1
