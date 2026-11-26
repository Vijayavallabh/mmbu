"""Upload an exported model directory to a PRIVATE Hugging Face repo and print the commit SHA.

Making a repo public is a human decision (docs/compliance.md section 10); this tool refuses to do it.
The token is read from $HF_TOKEN, falling back to ~/.cache/huggingface/token (never printed).

  uv run python -m package.hub_upload --dir <export_dir> --repo <user>/<name>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        p = Path.home() / ".cache" / "huggingface" / "token"
        tok = p.read_text().strip() if p.exists() else None
    if not tok:
        raise SystemExit("no HF token: set HF_TOKEN")
    return tok


def upload(folder: Path, repo: str, message: str) -> str:
    from huggingface_hub import HfApi

    if (folder / "mmbu_eval.yaml").exists():          # a submission folder (package.submission)
        from package.validate_submission import validate
        v = validate(folder)
        if not v["ok"]:
            raise SystemExit(f"{folder} fails package.validate_submission: {v['errors']}")
    else:
        report = folder / "export_report.json"
        if not report.exists() or not json.loads(report.read_text()).get("ok"):
            raise SystemExit(f"{folder} has no passing export_report.json; run package.export first")
    api = HfApi(token=_token())
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(repo)
    if not info.private:
        raise SystemExit(f"refusing to upload: {repo} is PUBLIC (publishing is a human action)")
    commit = api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model", commit_message=message)
    return commit.oid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--message", default="mmbu export")
    a = ap.parse_args()
    sha = upload(a.dir, a.repo, a.message)
    print(json.dumps({"repo": a.repo, "commit": sha, "private": True}))


if __name__ == "__main__":
    main()
