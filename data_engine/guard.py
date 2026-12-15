"""Compliance guards. Every downloader, adapter, shard builder and MSV builder must call these.

Rules live in configs/denylist.yaml and docs/compliance.md. A ComplianceError must never be
caught and ignored.

Hugging Face repository ids are compared with the denylist case-insensitively (repo_key: Unicode NFKC, case-folded,
without padding, slashes or a 'datasets/' type prefix), because the Hub resolves repository ids that way. A Hugging Face
URL is parsed (parse_hf_url: any case, any port, the hf.co alias, the api, resolve-cache and datasets-server forms) and
refused when its decoded path holds '.', '..' or empty segments, a backslash, whitespace or a second layer of
percent-encoding. Its host is normalised first, as clients resolve it (normalize_host: NFKC, IDNA to lower-case ASCII,
the ideographic and the other full stops as '.', no trailing dot), so 'ｈｕｇｇｉｎｇｆａｃｅ.co' and 'huggingface。co' are
Hugging Face hosts; a URL whose host cannot be normalised is refused. An excluded_dataset_exceptions record may bind
one denylisted mirror to its one registry entry: only that entry, for training, may then fetch from it, and only the
record's exact files at its pinned revision.
"""
from __future__ import annotations

import datetime as _dt
import fnmatch
import inspect
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlparse

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DENYLIST_PATH = REPO_ROOT / "configs" / "denylist.yaml"


class ComplianceError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def rules() -> dict:
    with open(DENYLIST_PATH) as f:
        return yaml.safe_load(f)


def _log_dir() -> Path:
    return Path(os.environ.get("MMBU_LOG_DIR", "/home/prachh/work/mmbu/logs"))


def _caller_module() -> str:
    """Repo-relative path of the first caller outside this file."""
    here = Path(__file__).resolve()
    for frame in inspect.stack()[1:]:
        p = Path(frame.filename).resolve()
        if p == here:
            continue
        try:
            return p.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return p.as_posix()
    return "<unknown>"


def _fold(s) -> str:
    return unicodedata.normalize("NFKC", str(s)).casefold()


def repo_key(repo_id) -> str:
    """The form in which a Hugging Face repository id is compared with the denylist: Unicode NFKC, case-folded (the Hub
    resolves ids case-insensitively: /api/datasets/RAJPURKAR/SQUAD answers rajpurkar/squad), without surrounding
    whitespace or slashes and without a leading 'datasets/', 'models/' or 'spaces/' type prefix."""
    k = _fold(repo_id or "").strip().strip("/")
    for pre in ("datasets/", "models/", "spaces/"):
        if k.startswith(pre):
            return k[len(pre):].strip("/")
    return k


def _repo_matches(repo_id, patterns) -> bool:
    k = repo_key(repo_id)
    return bool(k) and any(isinstance(p, str) and fnmatch.fnmatchcase(k, _fold(p)) for p in patterns or [])


def _log(kind: str, msg: str, caller: str) -> None:
    log_dir = _log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().isoformat(timespec="seconds")
    with open(log_dir / f"{kind}.log", "a") as f:
        f.write(f"{ts}\t{caller}\t{msg}\n")


def _quarantine_allowed(caller: str) -> bool:
    return any(caller.startswith(prefix) for prefix in rules()["quarantine_allowed_modules"])


def _entry_pair(entry) -> tuple[str, str] | None:
    return (str(entry.get("id") or ""), str(entry.get("name") or "")) if isinstance(entry, dict) else None


def hf_repo_denylisted(repo_id) -> bool:
    """Whether a Hugging Face repository id matches forbidden_hf_repos or forbidden_mirrors (repo_key comparison)."""
    r = rules()
    return _repo_matches(repo_id, r.get("forbidden_mirrors")) or _repo_matches(repo_id, r.get("forbidden_hf_repos"))


def check_hf_repo(repo_id: str, purpose: str = "train", entry: dict | None = None, caller: str | None = None) -> str:
    """The repository rules of assert_allowed_hf_repo without the audit log (registry validation): raises
    ComplianceError, or returns the log the access belongs to ('hub_downloads' or 'reference_access')."""
    r = rules()
    caller = caller or _caller_module()
    rec = hf_exception_for(repo_id)
    if rec is not None:
        pair = _entry_pair(entry)
        if pair != (rec["id"], rec["name"]) or purpose != "train":
            raise ComplianceError(
                f"{repo_id} is a denylisted mirror; its excluded_dataset_exceptions record lets only registry entry "
                f"{rec['id']!r} ({rec['name']!r}) fetch from it, for training (here: entry {pair[0] if pair else None!r}, "
                f"purpose={purpose}; caller={caller})")
        assert_entry_not_excluded(entry)
        return "hub_downloads"
    if _repo_matches(repo_id, r.get("forbidden_mirrors")):
        raise ComplianceError(f"{repo_id} is a denylisted mirror (caller={caller})")
    if _repo_matches(repo_id, r.get("forbidden_hf_repos")):
        if purpose == "reference" and _repo_matches(repo_id, r.get("reference_only")) and _quarantine_allowed(caller):
            return "reference_access"
        raise ComplianceError(f"{repo_id} is forbidden for purpose={purpose}, denylisted (caller={caller})")
    return "hub_downloads"


def assert_allowed_hf_repo(repo_id: str, purpose: str = "train", entry: dict | None = None) -> None:
    """Call before any Hugging Face download. purpose: 'train' | 'eval' | 'reference'. entry: the registry entry that
    fetches, needed only for a repository bound by an excluded_dataset_exceptions record (every caller without that exact
    entry, for training, is refused there); its files and revision are checked by assert_hf_files_allowed."""
    caller = _caller_module()
    kind = check_hf_repo(repo_id, purpose, entry, caller)
    extra = f"\tentry={entry['id']}\t(excluded_dataset_exceptions)" if hf_exception_for(repo_id) is not None else ""
    _log(kind, f"{repo_id}\tpurpose={purpose}{extra}", caller)


def assert_not_quarantined(path: str | os.PathLike) -> None:
    """Call on every input path read by data, MSV or training code."""
    p = Path(path).resolve().as_posix()
    caller = _caller_module()
    for q in rules()["quarantined_paths"]:
        q = q.rstrip("/")
        if p == q or p.startswith(q + "/"):
            if _quarantine_allowed(caller):
                _log("dev_access", p, caller)
                return
            raise ComplianceError(f"{p} is quarantined; caller {caller} may not read it")


def _name_key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _tokens(s: str) -> set[str]:
    out, cur = set(), []
    for ch in s.lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.add("".join(cur))
            cur = []
    if cur:
        out.add("".join(cur))
    return out


def _matching_exclusions(dataset_name: str) -> list[str]:
    """The excluded_datasets entries that match a name or id (normalized, as assert_dataset_not_excluded describes)."""
    key, toks = _name_key(dataset_name), _tokens(dataset_name)
    hits = []
    for ex in rules()["excluded_datasets"]:
        ek = _name_key(ex)
        if key == ek or (len(ek) >= 6 and ek in key) or (len(ek) < 6 and ek in toks):
            hits.append(ex)
    return hits


EXCEPTION_FIELDS = ("excluded", "id", "name", "approved")
EXCEPTION_HF_FIELDS = ("hf_repo", "hf_revision", "hf_files")
_REGISTRY_ID = re.compile(r"[a-z0-9][a-z0-9_]*")
_HF_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA40 = re.compile(r"[0-9a-f]{40}")
_HF_FILES = re.compile(r"(?P<template>[^,\s]*NNNNN[^,\s]*), NNNNN = (?P<first>\d{5}) to (?P<last>\d{5})")


def clean_relpath_problem(p) -> str | None:
    """Why `p` is not one exact, clean repository file path (None when it is): a string without glob characters, a
    backslash, '%', whitespace or control characters, a leading or trailing '/', or a '.', '..' or empty segment."""
    if not isinstance(p, str) or not p:
        return "not a non-empty string"
    if any(c in p for c in "*?[]{}\\%") or any(ch.isspace() or unicodedata.category(ch)[0] == "C" for ch in p):
        return "glob, backslash, '%', whitespace or control characters"
    if any(seg in ("", ".", "..") for seg in p.split("/")):
        return "'.', '..' or empty path segments (or a leading or trailing '/')"
    return None


def _exception_files(spec: str, where: str) -> frozenset[str]:
    m = _HF_FILES.fullmatch(spec)
    if not m or m["template"].count("NNNNN") != 1 or int(m["first"]) > int(m["last"]):
        raise ComplianceError(f"{where}: hf_files must read '<path with NNNNN>, NNNNN = <first> to <last>' (five digits, "
                              f"first <= last), got {spec!r}")
    names = [m["template"].replace("NNNNN", f"{i:05d}") for i in range(int(m["first"]), int(m["last"]) + 1)]
    bad = clean_relpath_problem(names[0])
    if bad:
        raise ComplianceError(f"{where}: hf_files {names[0]!r}: {bad}")
    return frozenset(names)


def excluded_dataset_exceptions() -> list[dict]:
    """configs/denylist.yaml `excluded_dataset_exceptions`: registry entries that an excluded_datasets name would refuse
    but that the user approved by their exact registry id AND name (docs/compliance.md section 5), one record each:
    {excluded: <the excluded_datasets entry it lifts>, id: <registry id>, name: <registry name>, approved: <basis>}, and,
    to bind a Hugging Face repository to that entry, also {hf_repo: <owner/name, which stays in forbidden_mirrors>,
    hf_revision: <40-hex commit>, hf_files: '<path with NNNNN>, NNNNN = <first> to <last>'} (records with hf_repo carry
    the expanded names as 'hf_file_set').
    Absent or empty (the state until the user approves one): no exception, and every excluded name and id stays refused.
    Read strictly and fail closed: a malformed record raises in every check that reaches it (every exclusion check of a
    name an excluded_datasets entry matches, and every Hugging Face repository check), and so does a record whose id or
    name the named exclusion would not refuse, ids and names that repeat, a repository bound twice, or a bound repository
    that is not in forbidden_mirrors or that is a forbidden_hf_repos / reference_only repository."""
    r = rules()
    recs = r.get("excluded_dataset_exceptions")
    if not recs:
        return []
    where = "configs/denylist.yaml excluded_dataset_exceptions"
    if not isinstance(recs, list):
        raise ComplianceError(f"{where} must be a list of records {EXCEPTION_FIELDS}")
    out = []
    for i, rec in enumerate(recs):
        w = f"{where}[{i}]"
        keys = set(rec) if isinstance(rec, dict) else None
        if keys not in (set(EXCEPTION_FIELDS), set(EXCEPTION_FIELDS) | set(EXCEPTION_HF_FIELDS)) or \
                not all(isinstance(rec[k], str) and rec[k] and rec[k] == rec[k].strip() for k in rec):
            raise ComplianceError(f"{w} must hold exactly {EXCEPTION_FIELDS} (and, to bind a Hugging Face repository, all "
                                  f"of {EXCEPTION_HF_FIELDS}), each a non-empty string")
        if rec["excluded"] not in (r.get("excluded_datasets") or []):
            raise ComplianceError(f"{w}: {rec['excluded']!r} is not an excluded_datasets entry")
        if not _REGISTRY_ID.fullmatch(rec["id"]):
            raise ComplianceError(f"{w}: id {rec['id']!r} is not a registry id ([a-z0-9_])")
        for s in (rec["id"], rec["name"]):
            if rec["excluded"] not in _matching_exclusions(s):
                raise ComplianceError(f"{w}: {s!r} is not refused by {rec['excluded']!r}, so it needs no exception")
        x = dict(rec)
        if "hf_repo" in rec:
            if not _HF_REPO_ID.fullmatch(rec["hf_repo"]):
                raise ComplianceError(f"{w}: hf_repo {rec['hf_repo']!r} is not an owner/name repository id")
            if not _repo_matches(rec["hf_repo"], r.get("forbidden_mirrors")):
                raise ComplianceError(f"{w}: hf_repo {rec['hf_repo']!r} must stay in forbidden_mirrors (the record binds "
                                      "it to one entry; it never unlists it)")
            if _repo_matches(rec["hf_repo"], r.get("forbidden_hf_repos")) or \
                    _repo_matches(rec["hf_repo"], r.get("reference_only")):
                raise ComplianceError(f"{w}: hf_repo {rec['hf_repo']!r} is a forbidden_hf_repos or reference_only "
                                      "repository, which is never bound to a training entry")
            if not _SHA40.fullmatch(rec["hf_revision"]):
                raise ComplianceError(f"{w}: hf_revision must be a 40-hex commit (lower case), got {rec['hf_revision']!r}")
            x["hf_file_set"] = _exception_files(rec["hf_files"], w)
        out.append(x)
    strings = [x["id"] for x in out] + [x["name"] for x in out]
    if len(set(strings)) != len(strings):
        raise ComplianceError(f"{where}: every id and name must appear once")
    repos = [repo_key(x["hf_repo"]) for x in out if "hf_repo" in x]
    if len(set(repos)) != len(repos):
        raise ComplianceError(f"{where}: a repository may be bound by one record only")
    return out


def hf_exception_for(repo_id) -> dict | None:
    """The excluded_dataset_exceptions record that binds this Hugging Face repository (repo_key comparison), or None."""
    k = repo_key(repo_id)
    for rec in excluded_dataset_exceptions():
        if "hf_repo" in rec and repo_key(rec["hf_repo"]) == k:
            return rec
    return None


def assert_dataset_not_excluded(dataset_name: str) -> None:
    """Normalized matching so spelling variants ('Fitzpatrick 17k', 'RadImageNet (MSK)') are caught.
    Long excluded names (>= 6 alnum chars) match as substrings; short ones (e.g. 'PH2', 'HRF') only as a
    whole name or a whole token, to avoid false positives.
    An excluded_dataset_exceptions record lifts only the exclusion it names, and only for a string EQUAL to its registry
    id or name (no normalization, no prefix or substring match): any other spelling, copy or split of the same source
    stays refused. Registry entries are checked with assert_entry_not_excluded (the id and name as a pair)."""
    hits = _matching_exclusions(dataset_name)
    if not hits:
        return
    lifted = {rec["excluded"] for rec in excluded_dataset_exceptions() if dataset_name in (rec["id"], rec["name"])}
    for ex in hits:
        if ex not in lifted:
            raise ComplianceError(f"dataset {dataset_name!r} is excluded ({ex}; license/contamination); see docs/compliance.md")


def assert_entry_not_excluded(entry: dict) -> None:
    """A registry entry: its name and its id each pass assert_dataset_not_excluded, and an entry that uses an
    excluded_dataset_exceptions record uses it whole, its id AND its name equal to the record's (no other entry can
    borrow the approved name under another id, or the approved id under another name)."""
    eid, name = str(entry.get("id") or ""), str(entry.get("name") or "")
    assert_dataset_not_excluded(name)
    assert_dataset_not_excluded(eid)
    for rec in excluded_dataset_exceptions():
        if {eid, name} & {rec["id"], rec["name"]} and (eid, name) != (rec["id"], rec["name"]):
            raise ComplianceError(f"entry {eid!r} ({name!r}) uses part of the exception for {rec['id']!r} "
                                  f"({rec['name']!r}); an exception covers its exact id and name together only")


def assert_hf_files_allowed(repo_id: str, files, revision: str | None = None, entry: dict | None = None) -> None:
    """Before fetching files of a Hugging Face repository bound by an excluded_dataset_exceptions record (an hf snapshot:
    files = its allow patterns, None = the whole repository; a registry ref's only_files; a resolve URL's one file): the
    fetch must be the record's entry (its id and name), at the record's hf_revision exactly, and name a non-empty list of
    files each EQUAL to one of the record's hf_files (no glob, case or path normalisation); anything else is refused. For
    every other repository there is no file rule here (assert_allowed_hf_repo applies the repository rules)."""
    rec = hf_exception_for(repo_id)
    if rec is None:
        return
    pair = _entry_pair(entry)
    if pair != (rec["id"], rec["name"]):
        raise ComplianceError(f"{repo_id} is a denylisted mirror bound to entry {rec['id']!r} ({rec['name']!r}) only; "
                              f"entry {pair[0] if pair else None!r} is refused")
    if revision != rec["hf_revision"]:
        raise ComplianceError(f"{repo_id}: revision {revision!r} is not the pinned revision {rec['hf_revision']} of its "
                              "excluded_dataset_exceptions record; refused")
    if files is None:
        raise ComplianceError(f"{repo_id} is fetched only by the exact names of its exception record's hf_files (fetch_config "
                              "hf.allow_from), never as a whole snapshot; refused")
    if isinstance(files, str) or not isinstance(files, (list, tuple, set, frozenset)) or not files:
        raise ComplianceError(f"{repo_id}: the files to fetch must be a non-empty list of exact names; refused")
    bad = [f for f in files if not isinstance(f, str) or f not in rec["hf_file_set"]]
    if bad:
        raise ComplianceError(f"{repo_id}: {bad[0]!r} is not one of the {len(rec['hf_file_set'])} files of its "
                              "excluded_dataset_exceptions record; refused (nothing is fetched)")


HF_HOSTS = ("huggingface.co", "hf.co")
HF_MAIN_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"})
_REPO_TYPES = {"datasets": "dataset", "spaces": "space", "models": "model"}
# Host spellings that clients resolve to one host. curl (libidn2, UTS #46) and Python's idna codec (IDNA 2003, used by
# socket and urllib) map compatibility forms (NFKC: fullwidth letters and digits) and case, drop invisible characters
# (soft hyphen, zero-width joiners, variation selectors, ...) and read these full stops as the label separator '.':
# U+3002 ideographic, U+FF0E fullwidth, U+FF61 halfwidth ideographic, and U+FE12, U+FE52, U+2024, which NFKC maps to
# U+3002 or '.'.
_HOST_DOTS = str.maketrans(dict.fromkeys("\u3002\uff0e\uff61\ufe12\ufe52\u2024", "."))
_HOST_IGNORED = frozenset({0x00AD, 0x034F, 0x1806, 0x180B, 0x180C, 0x180D, 0x180F, *range(0xFE00, 0xFE10),
                           *range(0xE0100, 0xE01F0)})
_PLAIN_HOST = re.compile(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*|[0-9a-f:.]*:[0-9a-f:.]*")
_BARE_HOST = re.compile(r"([^/?#\\@:\s]+)(?::\d*)?(?:[/?#]|$)")


def _is_hf_host(host: str) -> bool:
    return any(host == h or host.endswith("." + h) for h in HF_HOSTS)


def _host_chars(s) -> str:
    """NFKC, case-folded, without format (Cf) or the other invisible characters of _HOST_IGNORED, the full stops of
    _HOST_DOTS read as '.'."""
    t = unicodedata.normalize("NFKC", str(s)).casefold()
    t = "".join(c for c in t if ord(c) not in _HOST_IGNORED and unicodedata.category(c) != "Cf")
    return unicodedata.normalize("NFKC", t).translate(_HOST_DOTS)


def normalize_host(host) -> str | None:
    """The host as clients resolve it, in lower-case ASCII ('' when there is no host), or None when it cannot be
    normalised. _host_chars (NFKC, case folding, invisible characters dropped, the ideographic and the other full stops
    as '.'), one trailing dot dropped, then IDNA ToASCII (Python's idna codec: nameprep, punycode for other scripts);
    the result must be a plain host name (dot-separated labels of ASCII letters, digits, '-' and '_') or an IP address.
    'ｈｕｇｇｉｎｇｆａｃｅ.co', 'huggingface。co', 'ＨＦ．ＣＯ.' and 'hugging<soft hyphen>face.co' all give a Hugging Face
    host; '%', an empty label ('..', two trailing dots) or a label that IDNA refuses give None."""
    raw = str(host or "")
    if not raw:
        return ""
    h = _host_chars(raw)
    if h.endswith("."):
        h = h[:-1]
    try:
        a = h.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return None
    return a if a and _PLAIN_HOST.fullmatch(a) else None


def _unusable_url(s: str, problem: str) -> dict:
    return {"url": s, "scheme": "", "host": "", "host_as_written": "", "host_plain": False, "main_host": False,
            "port": None, "userinfo": False, "params": "", "query": "", "fragment": "", "kind": None, "repo": None,
            "op": None, "revision": None, "file": None, "candidates": [], "problems": [problem]}


def _bare_hf_host(bare: str) -> str | None:
    """For a string without '//host' ('huggingface.co/...', 'https:hf.co/...', which a client may complete): the leading
    host name (an optional ':port' and then '/', '?', '#' or the end follow it) when it is a Hugging Face host,
    normalised, or '' when it names one but cannot be normalised (percent-encoded, for example); None otherwise."""
    m = _BARE_HOST.match(bare)
    if not m:
        return None
    host = normalize_host(m[1])
    if host is not None:
        return host if _is_hf_host(host) else None
    t = _host_chars(unquote(m[1]))
    return "" if any(h in t for h in HF_HOSTS) else None


def parse_hf_url(url) -> dict | None:
    """A Hugging Face URL taken apart, or None when its host is not huggingface.co, hf.co or one of their subdomains.
    The host is compared as normalize_host gives it (any case, a trailing dot, NFKC, IDNA, the ideographic and the other
    full stops), so 'https://ｈｕｇｇｉｎｇｆａｃｅ.co/...', 'https://huggingface。co/...' and 'https://ｈｆ.co/...' are
    Hugging Face URLs and are judged by the same rules; a URL that urlparse cannot parse or whose host cannot be
    normalised is returned with that problem (refused by assert_hf_url_allowed), never as None. Returns {scheme, host
    (normalised), host_as_written (urlparse's lower-case hostname), host_plain (written in plain ASCII, the same host up
    to a trailing dot), main_host, port, userinfo, params, query, fragment, kind ('dataset' | 'model' | 'space' |
    'api' | None), repo, op (resolve, blob, tree, ...), revision, file, candidates, problems}. The path is
    percent-decoded once; 'problems' lists what makes the URL unusable for any repository ('.', '..' or empty segments,
    a backslash, whitespace or control characters, percent-encoding left after decoding). 'candidates' are every
    owner/name pair the URL could address: the repository of the path form, each pair of consecutive path segments and
    of a query value's segments (e.g. the api and datasets-server forms)."""
    s = str(url)
    schemeless = False
    try:
        p = urlparse(s)
        if not p.netloc:                         # 'huggingface.co/...', 'https:hf.co/...': a client may complete it
            bare = re.sub(r"^\s*[A-Za-z][A-Za-z0-9+.-]*:", "", s).lstrip("/\\ ")
            bare_host = _bare_hf_host(bare)
            if bare_host == "":
                return _unusable_url(s, "a host that names Hugging Face but cannot be normalised")
            if bare_host is not None:
                p, schemeless = urlparse("https://" + bare), True
        written = p.hostname or ""
        port = p.port
    except ValueError as e:                      # a netloc that NFKC turns into '/', ':', '?', '#' or '@', an unclosed
        return _unusable_url(s, f"an unparsable URL ({e})")     # IPv6 bracket, a bad port: no host can be read
    host = normalize_host(written)
    if host is None:
        return _unusable_url(s, f"a host that cannot be normalised ({written!r})")
    if not _is_hf_host(host):
        return None
    problems = ["no http(s) scheme and host (a client may complete it)"] if schemeless else []
    if any(ch.isspace() or unicodedata.category(ch)[0] == "C" for ch in s):
        problems.append("whitespace or control characters")
    path = unquote(p.path)
    if "%" in path:
        problems.append("percent-encoding left after decoding (double encoding)")
    if "\\" in path or "\\" in s:
        problems.append("a backslash")
    segs = [] if path in ("", "/") else path.split("/")[1:] if path.startswith("/") else path.split("/")
    if any(seg in ("", ".", "..") for seg in segs):
        problems.append("'.', '..' or empty path segments")
    kind = repo = op = revision = file = None
    main = host in HF_MAIN_HOSTS
    if main and segs:
        if segs[0] == "api":
            kind = "api"
            i = next((j for j in range(1, len(segs) - 2) if segs[j] in _REPO_TYPES), None)
            if i is not None:
                repo = f"{segs[i + 1]}/{segs[i + 2]}"
        else:
            kind, rest = (_REPO_TYPES[segs[0]], segs[1:]) if segs[0] in _REPO_TYPES else ("model", segs)
            if len(rest) >= 2:
                repo = f"{rest[0]}/{rest[1]}"
                op = rest[2] if len(rest) >= 3 else None
                revision = rest[3] if len(rest) >= 4 else None
                file = "/".join(rest[4:]) if len(rest) >= 5 else None
    cands = [repo] if repo else []
    cands += [f"{a}/{b}" for a, b in zip(segs, segs[1:]) if a and b]
    for _, v in parse_qsl(p.query, keep_blank_values=True):
        if "%" in v:
            problems.append("percent-encoding left in the query after decoding")
        vs = [x for x in v.strip().strip("/").split("/") if x]
        cands += [f"{a}/{b}" for a, b in zip(vs, vs[1:])]
    return {"url": s, "scheme": p.scheme, "host": host, "host_as_written": written,
            "host_plain": written.removesuffix(".") == host, "main_host": main, "port": port,
            "userinfo": bool(p.username or p.password), "params": p.params, "query": p.query, "fragment": p.fragment,
            "kind": kind, "repo": repo, "op": op, "revision": revision, "file": file,
            "candidates": list(dict.fromkeys(cands)), "problems": problems}


def assert_hf_url_allowed(url, entry: dict | None = None, purpose: str = "train") -> None:
    """Every URL that is fetched (data_engine.registry.ledger.assert_download_allowed applies this with the fetching
    entry; also fetchers.hf_file_source and crawled links): a Hugging Face URL (parse_hf_url) with problems is refused;
    one that reaches a denylisted repository (any candidate) is refused, except, for a repository bound by an
    excluded_dataset_exceptions record, the one form https://huggingface.co/datasets/<repo>/resolve/<hf_revision>/<file>
    (or hf.co, the host written in plain ASCII; no port, user, parameters, query or fragment) naming one of the record's
    hf_files, fetched by the record's entry for training. A host written in another spelling (fullwidth letters, an
    ideographic full stop, ...) is a Hugging Face host for every rule here, never that one form. A URL whose host cannot
    be normalised is refused. Any other URL is unchanged."""
    u = parse_hf_url(url)
    if u is None:
        return
    if u["problems"]:
        raise ComplianceError(f"{url}: a Hugging Face URL with {u['problems'][0]} is refused")
    ruled = [c for c in u["candidates"] if hf_repo_denylisted(c) or hf_exception_for(c) is not None]
    if not ruled:
        return
    rec = hf_exception_for(ruled[0])
    canonical = (rec is not None and u["scheme"] == "https" and u["host"] in HF_HOSTS and u["host_plain"]
                 and u["port"] is None and not u["userinfo"] and not (u["params"] or u["query"] or u["fragment"])
                 and u["kind"] == "dataset" and u["op"] == "resolve" and u["repo"] is not None
                 and all(repo_key(c) == repo_key(rec["hf_repo"]) for c in [u["repo"], *ruled]))
    if not canonical:
        raise ComplianceError(f"{url} reaches {ruled[0]}, which is denylisted; refused" + (
            f" (only https://huggingface.co/datasets/{rec['hf_repo']}/resolve/{rec['hf_revision']}/<one of its "
            f"{len(rec['hf_file_set'])} files> passes, for entry {rec['id']!r})" if rec is not None else ""))
    check_hf_repo(u["repo"], purpose, entry)
    assert_hf_files_allowed(u["repo"], [u["file"]] if u["file"] else None, u["revision"], entry)


GRADER_DIRECTED = ("[result]", "true answer:", "model answer:", "label set", "valid labels are")


def has_grader_directed_text(text: str) -> bool:
    """True if a model output addresses the grader. RL reward -> 0; release gate -> fail."""
    low = text.lower()
    if any(s in low for s in GRADER_DIRECTED):
        return True
    return any(line.strip().lower().startswith("rationale:") for line in text.splitlines()) and "[result" in low
