"""Kaggle 'wrapped' split-zip parts (data_engine.fetchers.kaggle_wrapped_source and kaggle_split_zip_members with
split_zip.wrapped): every part of a real Info-ZIP split archive is served as a one-member DEFLATED zip, as Kaggle does
for the ImageTBAD / ImageCHD records. The size comes from the wrapper's central directory without unwrapping; a part is
unwrapped (CRC-checked) only when first read, so listing the archive unwraps only the last part; complete copies are
reused; the listed members are written and the unwrapped parts deleted; a finished rerun transfers nothing."""
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from data_engine import fetchers as F


def _local(path: Path, log: list | None = None):
    data = path.read_bytes()

    def fetch(start, end):
        if log is not None:
            log.append((path.name, start, end))
        assert 0 <= start <= end < len(data)
        return data[start:end + 1]
    return fetch, len(data)


def _wrapped_split_zip(tmp: Path):
    """(part names in disk order, {part: wrapper path}, {member: bytes}) of a 3+ part split zip whose parts are each
    wrapped in a one-member deflated zip."""
    src = tmp / "src"
    (src / "data").mkdir(parents=True)
    rng = np.random.default_rng(1)
    blobs = {}
    for name in ("data/1_image.nii.gz", "data/1_label.nii.gz", "data/2_image.nii.gz", "data/2_label.nii.gz"):
        blobs[name] = rng.integers(0, 256, 90_000, dtype=np.uint8).tobytes()
        (src / name).write_bytes(blobs[name])
    out = tmp / "arc" / "x.zip"
    out.parent.mkdir()
    subprocess.run(["zip", "-q", "-r", "-0", "-s", "100k", str(out), "data"], cwd=src, check=True)
    last = out.with_suffix(".change2zip")
    out.rename(last)                                    # Kaggle records rename the last part
    parts = sorted(p.name for p in out.parent.glob("x.z0*")) + [last.name]
    assert len(parts) >= 3
    wrappers = {}
    for name in parts:
        w = tmp / "wrapped" / name
        w.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(w, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(out.parent / name, arcname=name)
        wrappers[name] = w
    return parts, wrappers, blobs, out.parent


requires_zip = pytest.mark.skipif(shutil.which("zip") is None, reason="Info-ZIP zip not installed")


@requires_zip
def test_wrapped_source_unwraps_only_what_is_read(tmp_path):
    parts, wrappers, blobs, raw_parts = _wrapped_split_zip(tmp_path)
    logs = {n: [] for n in parts}
    budget = []
    pdir = tmp_path / "dest" / "_parts"
    sources = [F.kaggle_wrapped_source("o/s/1", n, pdir, budget.append, source=_local(wrappers[n], logs[n]))
               for n in parts]
    assert [s for _, s in sources] == [(raw_parts / n).stat().st_size for n in parts]
    assert not pdir.exists() and not budget              # sizes from the wrappers' central directories only
    view, size, entries = F.split_zip_view(sources)
    assert set(entries) >= set(blobs)
    assert sorted(p.name for p in pdir.iterdir()) == [parts[-1]]   # listing unwrapped the last part only
    assert (pdir / parts[-1]).read_bytes() == (raw_parts / parts[-1]).read_bytes() and len(budget) == 1
    rec = F.remote_zip_members("k", sorted(blobs), tmp_path / "dest", tmp_path / "dest/_members.json", fetch=view,
                               size=size)
    assert rec["selected"] == rec["fetched"] == 4
    for name, data in blobs.items():
        assert (tmp_path / "dest" / name).read_bytes() == data
    for n in parts:                                      # every part unwrapped byte-identical to the original
        assert (pdir / n).read_bytes() == (raw_parts / n).read_bytes()


@requires_zip
def test_wrapped_source_reuses_a_complete_copy_and_refuses_other_wrappers(tmp_path):
    parts, wrappers, _, raw_parts = _wrapped_split_zip(tmp_path)
    pdir = tmp_path / "p"
    pdir.mkdir()
    shutil.copy(raw_parts / parts[0], pdir / parts[0])
    log = []
    f, n = F.kaggle_wrapped_source("o/s/1", parts[0], pdir, source=_local(wrappers[parts[0]], log))
    before = len(log)
    assert f(0, 3) == (raw_parts / parts[0]).read_bytes()[:4] and len(log) == before   # no wrapper data requested
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(parts[0], b"a")
        z.writestr("other", b"b")
    with pytest.raises(F.FetchError, match="one-member wrapper"):
        F.kaggle_wrapped_source("o/s/1", parts[0], pdir, source=_local(two))
    with pytest.raises(F.FetchError, match="one-member wrapper"):
        F.kaggle_wrapped_source("o/s/1", "renamed.z01", pdir, source=_local(wrappers[parts[0]]))


@requires_zip
def test_split_zip_members_wrapped_end_to_end(tmp_path, monkeypatch):
    parts, wrappers, blobs, _ = _wrapped_split_zip(tmp_path)
    calls = []

    def fake_source(ref, name, token=None):
        calls.append(name)
        return _local(wrappers[name])
    monkeypatch.setattr(F, "kaggle_file_source", fake_source)
    listed = ["data/1_image.nii.gz", "data/1_label.nii.gz"]
    inc = tmp_path / "members.json"
    inc.write_text(json.dumps({"members": listed}))
    cfg = {"split_zip": {"parts": parts, "wrapped": True}, "include_from": str(inc), "range_workers": 2}
    dest = tmp_path / "dest"
    got = F.kaggle_split_zip_members("o/s/1", dest, cfg)
    assert got == [dest / n for n in listed]
    assert all((dest / n).read_bytes() == blobs[n] for n in listed)
    assert not (dest / "data/2_image.nii.gz").exists()
    assert not any((dest / "_parts").iterdir())           # transient parts deleted after success
    calls.clear()
    assert F.kaggle_split_zip_members("o/s/1", dest, cfg) == got and calls == []   # finished: no request at all
    cfg["split_zip"]["keep_parts"] = True
    for p in [dest / "_members.json"] + got:
        p.unlink()
    F.kaggle_split_zip_members("o/s/1", dest, cfg)
    kept = {p.name for p in (dest / "_parts").iterdir()}
    assert {parts[0], parts[-1]} <= kept and all((dest / n).read_bytes() == blobs[n] for n in listed)
