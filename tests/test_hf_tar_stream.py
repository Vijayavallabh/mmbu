"""Split-tar streaming (fetch_config <group>.hf.tar_stream; first user: the SPIDER entries): fetchers.lfs_blob_oid,
tar_locate_member, PartStream and tar_stream_members, and download._hf_tar_stream end to end on a synthetic gated
repository: the ledger gate, the token rule, the size / git blob checks before any byte, the index read by range requests,
the deferral until the keep list exists, the one-pass extraction of listed members only, the per-part checksum (members of
a rejected part deleted), the done marker keyed to the list, and no snapshot ever."""
import copy
import hashlib
import io
import json
import tarfile

import pytest

from data_engine import download as DL
from data_engine import fetchers as F
from data_engine.guard import ComplianceError
from data_engine.registry.ledger import row_for
from tests.test_registry import GOOD

REPO, REV = "Example-Org/example-set", "b" * 40


def make_tar(members: list[tuple[str, bytes]], links=()) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for name, target in links:
            ti = tarfile.TarInfo(name)
            ti.type, ti.linkname = tarfile.SYMTYPE, target
            tf.addfile(ti)
    return buf.getvalue()


def split(blob: bytes, n: int) -> list[bytes]:
    return [blob[i:i + n] for i in range(0, len(blob), n)]


def sources(pieces: list[bytes], requested=None):
    def one(p: bytes, k: int):
        def fetch(start, end):
            if requested is not None:
                requested.append((k, start, end))
            return p[start:end + 1]
        return fetch, len(p)
    return [one(p, k) for k, p in enumerate(pieces)]


META = json.dumps({"samples": [{"image": "images/s1/a.png", "class": "Fat"}]}).encode()
IMGS = [(f"images/s{i % 3}/p{i:02d}.png", bytes([i]) * (700 + 37 * i)) for i in range(12)]


def test_lfs_blob_oid_matches_the_hub_listing():
    # ylecun/mnist, mnist/test-00000-of-00001.parquet: tree API 'oid' and 'lfs.oid' / 'lfs.size' (read 2026-12-04)
    assert F.lfs_blob_oid("d49fcf556ce25b002b302e318ce4a11098bbfe5d4499c3f35d7c72297c52374b", 2595890) == \
        "447ec884dcdd99cfb34e5fc7792062787508bfe5"


def test_locate_member_at_head_tail_or_not_at_all():
    head = make_tar([("metadata.json", META)] + IMGS)
    fetch, total = F.concat_fetch(sources(split(head, 3000)))
    off, size = F.tar_locate_member(fetch, total, "metadata.json")
    assert (off, size) == (512, len(META)) and fetch(off, off + size - 1) == META
    tail = make_tar(IMGS + [("./metadata.json", META)])
    requested = []
    fetch, total = F.concat_fetch(sources(split(tail, 3000), requested))
    off, size = F.tar_locate_member(fetch, total, "metadata.json", chunk=2048)
    assert fetch(off, off + size - 1) == META
    read = sum(e - s + 1 for _, s, e in requested)
    assert read < len(tail) // 2                                          # the archive was not read through
    middle = make_tar(IMGS[:6] + [("metadata.json", META)] + IMGS[6:])
    fetch, total = F.concat_fetch(sources(split(middle, 3000)))
    assert F.tar_locate_member(fetch, total, "metadata.json", tail_bytes=2048, chunk=1024) is None


def make_dot_tar(members: list[tuple[str, bytes | None]]) -> bytes:
    """A tar as 'tar -cf - .' writes it: './' first; a member with data None is a directory entry (size 0)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for name, data in [("./", None)] + members:
            ti = tarfile.TarInfo(name)
            if data is None:
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_locate_member_walks_past_leading_zero_size_headers():
    """The head is the first member with data: the './' entry of 'tar -cf - .', further directories and empty files
    before it are walked past, one 512-byte request each, so the index is found without a tail scan."""
    lead = [("./images/", None), ("./images/s0/", None), ("./.keep", b"")]
    imgs = [("./" + n, d) for n, d in IMGS]
    blob = make_dot_tar(lead + [("./metadata.json", META)] + imgs)
    requested = []
    fetch, total = F.concat_fetch(sources(split(blob, 3000), requested))
    off, size = F.tar_locate_member(fetch, total, "metadata.json", tail_bytes=2048, chunk=1024)
    assert (off, size) == (512 * (len(lead) + 2), len(META))            # './', the three lead headers, then its own
    assert sum(e - s + 1 for _, s, e in requested) == 512 * (len(lead) + 2)       # header blocks only, no tail scan
    assert fetch(off, off + size - 1) == META
    # the walk stops at the first member with data: an index after it is found in the tail, or not at all
    late = make_dot_tar(lead + imgs[:6] + [("./metadata.json", META)] + imgs[6:])
    fetch, total = F.concat_fetch(sources(split(late, 3000)))
    assert F.tar_locate_member(fetch, total, "metadata.json", tail_bytes=2048, chunk=1024) is None
    tail = make_dot_tar(lead + imgs + [("./metadata.json", META)])
    fetch, total = F.concat_fetch(sources(split(tail, 3000)))
    off, size = F.tar_locate_member(fetch, total, "metadata.json", tail_bytes=16384, chunk=1024)   # 10 KB padding
    assert fetch(off, off + size - 1) == META
    # head_bytes bounds the walk; a directory of that name is never the index
    fetch, total = F.concat_fetch(sources(split(blob, 3000)))
    assert F.tar_locate_member(fetch, total, "metadata.json", tail_bytes=2048, chunk=1024, head_bytes=2048) is None
    odd = make_dot_tar([("./metadata.json/", None)] + imgs)
    fetch, total = F.concat_fetch(sources(split(odd, 3000)))
    assert F.tar_locate_member(fetch, total, "metadata.json", tail_bytes=2048, chunk=1024) is None


def test_stream_writes_listed_members_only_and_checks_every_part(tmp_path):
    blob = make_tar([("metadata.json", META)] + IMGS)
    pieces = split(blob, 2500)                                            # members cross part boundaries
    keep = {n for n, _ in IMGS[1::3]}
    seen = {}
    rec = F.tar_stream_members(sources(pieces), keep, tmp_path, block=1024, ahead=3,
                               on_part=lambda i, sha: seen.__setitem__(i, sha))
    assert seen == {i: hashlib.sha256(p).hexdigest() for i, p in enumerate(pieces)}
    assert rec["written"] == len(keep) and rec["missing"] == 0 and rec["members_seen"] == len(IMGS) + 1
    assert rec["bytes_read"] == len(blob) and rec["parts_sha256"] == [seen[i] for i in range(len(pieces))]
    for n, data in IMGS:
        assert (tmp_path / n).exists() == (n in keep)
        if n in keep:
            assert (tmp_path / n).read_bytes() == data
    assert not (tmp_path / "metadata.json").exists() and not list(tmp_path.rglob(".*.part"))
    rec = F.tar_stream_members(sources(pieces), keep | {"images/none.png"}, tmp_path / "again", block=4096)
    assert rec["missing"] == 1 and rec["missing_examples"] == ["images/none.png"]


def test_rejected_part_deletes_the_members_written_from_it(tmp_path):
    blob = make_tar(IMGS)
    pieces = split(blob, 4096)
    keep = {n for n, _ in IMGS}
    bad = 2

    def on_part(i, sha):
        if i == bad:
            raise F.FetchError("checksum")
    with pytest.raises(F.FetchError, match="checksum"):
        F.tar_stream_members(sources(pieces), keep, tmp_path, block=512, on_part=on_part, bufsize=512)
    lo, hi = 4096 * bad, 4096 * (bad + 1) - 1
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        spans = {t.name: (t.offset_data, t.offset_data + t.size - 1) for t in tf}
    for n, (a, b) in spans.items():
        if a <= hi and b >= lo:
            assert not (tmp_path / n).exists(), n                         # touched the rejected part: deleted
        elif b < lo:
            assert (tmp_path / n).exists(), n                             # earlier, verified parts: kept


def test_listed_links_and_duplicates_are_refused(tmp_path):
    blob = make_tar(IMGS[:2], links=[("images/link.png", "../../etc/passwd")])
    with pytest.raises(F.FetchError, match="not a plain relative file"):
        F.tar_stream_members(sources([blob]), {"images/link.png"}, tmp_path)
    blob = make_tar(IMGS[:2] + [IMGS[0]])
    with pytest.raises(F.FetchError, match="occurs twice"):
        F.tar_stream_members(sources([blob]), {IMGS[0][0]}, tmp_path / "dup")
    blob = make_tar(IMGS[:2])                                             # unlisted links are read past, never written
    assert F.tar_stream_members(sources([blob]), {IMGS[1][0]}, tmp_path / "ok")["written"] == 1


# ---- download._hf_tar_stream ------------------------------------------------------------------------------------------
def _entry(pieces: list[bytes], oids=None):
    e = copy.deepcopy(GOOD)
    parts = [{"filename": f"set.tar.{k:02d}", "bytes": len(p),
              "git_oid": (oids or {}).get(k) or F.lfs_blob_oid(hashlib.sha256(p).hexdigest(), len(p))}
             for k, p in enumerate(pieces)]
    e["source"]["download"] = [{"method": "hf", "ref": REPO, "revision": REV, "size_gb": 0.001, "parts": parts}]
    r = row_for(e)
    r.update(status="approved", approved_by="human", approved_date="2026-12-04")
    return e, r


def _patch(monkeypatch, tmp_path, pieces, keep_rel="_fetch/keep.json", sha_override=None, exclude=()):
    scfg = {"index_member": "metadata.json", "keep_from": keep_rel, "block_mb": 0.001, "ahead": 2, "index_tail_mb": 1}
    monkeypatch.setattr(F, "load_config", lambda: {"example_endoscopy": {"hf": {"tar_stream": scfg},
                                                                         "extract": {"exclude": list(exclude)}}})
    monkeypatch.setattr(DL, "check_budget", lambda gb, root: None)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    calls = []

    def source(repo, filename, revision, token=None):
        assert (repo, revision, token) == (REPO, REV, "hf_test_token")
        k = int(filename.rsplit(".", 1)[1])
        calls.append(filename)
        p = pieces[k]
        sha = (sha_override or {}).get(k) or hashlib.sha256(p).hexdigest()
        return (lambda s, e_: p[s:e_ + 1]), len(p), {"url": f"https://huggingface.co/x/{filename}", "sha256": sha,
                                                      "commit": REV}
    monkeypatch.setattr(F, "hf_file_source", source)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("never a snapshot"))
    return calls


def _keep(dest, names):
    names = sorted(names)
    (dest / "_fetch").mkdir(parents=True, exist_ok=True)
    (dest / "_fetch" / "keep.json").write_text(json.dumps({"members": names, "sha256_of_names": DL.names_sha256(names)}))


def test_tar_stream_route_index_then_listed_members(tmp_path, monkeypatch):
    blob = make_tar(IMGS + [("metadata.json", META)])
    pieces = split(blob, 3072)
    e, r = _entry(pieces)
    raw = tmp_path / "raw"
    with pytest.raises(ComplianceError, match="human must approve"):                 # the ledger gate first
        DL.download_dataset(e["id"], raw, {e["id"]: row_for(e)}, {e["id"]: e})
    calls = _patch(monkeypatch, tmp_path, pieces)
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    dest = raw / e["id"]
    assert (dest / "_index" / "metadata.json").read_bytes() == META
    assert log["deferred"] and "not built yet" in log["deferred"][0] and not list(dest.glob("images"))
    keep = [n for n, _ in IMGS[::2]]
    _keep(dest, keep)
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    rec = log["files"][-1]
    assert rec["method"] == "hf_tar_stream" and rec["written"] == len(keep) and not log["flags"]
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*.png")} == set(keep)
    assert json.loads((dest / "_downloads" / "tar_stream.done").read_text())["names_sha256"] == DL.names_sha256(keep)
    calls.clear()
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})             # covered by the marker
    assert not calls and log["files"][-1]["names_sha256"] == DL.names_sha256(keep)


def test_tar_stream_route_refusals(tmp_path, monkeypatch):
    blob = make_tar([("metadata.json", META)] + IMGS)
    pieces = split(blob, 3072)
    raw = tmp_path / "raw"
    e, r = _entry(pieces, oids={1: "0" * 40})                             # a part whose blob id does not match
    _patch(monkeypatch, tmp_path, pieces)
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    assert log["flags"] and "nothing read" in log["flags"][0] and not (raw / e["id"] / "_index").exists()
    e, r = _entry(pieces)
    monkeypatch.delenv("HF_TOKEN")
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    assert log["human_actions"] and "HF_TOKEN" in log["human_actions"][0]
    _patch(monkeypatch, tmp_path, pieces, exclude=["images/s1/*"])
    _keep(raw / e["id"], [n for n, _ in IMGS])
    with pytest.raises(ComplianceError, match="extract.exclude"):
        DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    _patch(monkeypatch, tmp_path, pieces, keep_rel="../outside.json")
    with pytest.raises(ComplianceError, match="below the group dir"):
        DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    monkeypatch.setattr(F, "load_config", lambda: {})                    # parts without the tar_stream route
    with pytest.raises(ComplianceError, match="never as a snapshot"):
        DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})


def test_tar_stream_route_reads_the_config_once_not_per_listed_member(tmp_path, monkeypatch):
    """The keep list's exclude check reads fetch_config once per run, not once per listed member (2026-12-14: the
    SPIDER-thorax list holds 113,386 names and fetch_config.yaml takes 0.18 s to parse, about 5.7 hours before the
    stream); the check itself still refuses an excluded member."""
    blob = make_tar([("metadata.json", META)] + IMGS)
    pieces = split(blob, 3072)
    e, r = _entry(pieces)
    raw = tmp_path / "raw"
    _patch(monkeypatch, tmp_path, pieces, exclude=["images/never/*"])
    cfg, calls = F.load_config(), []
    monkeypatch.setattr(F, "load_config", lambda: calls.append(1) or cfg)
    many = [n for n, _ in IMGS] + [f"images/s9/q{i:04d}.png" for i in range(2000)]
    _keep(raw / e["id"], many)
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e}, dry_run=True)
    assert log["files"][-1]["members_listed"] == len(many) and len(calls) < 10
    _keep(raw / e["id"], many + ["images/never/x.png"])
    with pytest.raises(ComplianceError, match="1 listed members match"):
        DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e}, dry_run=True)


def test_tar_stream_route_flags_an_index_in_the_middle(tmp_path, monkeypatch):
    """An index that is neither the first member with data (the head walk passes zero-size entries only) nor within the
    last index_tail_mb stops the run with a flag that names both places; nothing is written (prestamp fix 2026-12-07:
    the flag said 'first member', which a leading './' entry never is)."""
    big = [(f"images/b{i}.png", bytes([i + 1]) * 600_000) for i in range(4)]      # 2.4 MB; the tail read is 1 MiB
    blob = make_tar([("images/", b"")] + big[:2] + [("metadata.json", META)] + big[2:])
    pieces = split(blob, 1 << 20)
    e, r = _entry(pieces)
    raw = tmp_path / "raw"
    _patch(monkeypatch, tmp_path, pieces)
    log = DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    assert len(log["flags"]) == 1 and "metadata.json is neither the archive's first member with data (past zero-size " \
                                      "entries) nor within its last 1 MB" in log["flags"][0]
    assert "index-only streaming pass" in log["flags"][0]
    assert not (raw / e["id"] / "_index" / "metadata.json").exists() and not list((raw / e["id"]).rglob("*.png"))


def test_tar_stream_route_rejects_a_part_that_streams_wrong(tmp_path, monkeypatch):
    blob = make_tar([("metadata.json", META)] + IMGS)
    pieces = split(blob, 3072)
    e, r = _entry(pieces)
    raw = tmp_path / "raw"
    _patch(monkeypatch, tmp_path, pieces)
    _keep(raw / e["id"], [n for n, _ in IMGS])
    tampered = list(pieces)
    tampered[2] = tampered[2][:-1] + bytes([tampered[2][-1] ^ 0xFF])     # resolve answer fine, bytes differ
    _patch(monkeypatch, tmp_path, tampered, sha_override={2: hashlib.sha256(pieces[2]).hexdigest()})
    with pytest.raises(F.FetchError, match="does not give git blob"):
        DL.download_dataset(e["id"], raw, {e["id"]: r}, {e["id"]: e})
    assert not (raw / e["id"] / "_downloads" / "tar_stream.done").exists()
