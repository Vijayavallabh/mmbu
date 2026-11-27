"""HPA image fetch list (data_engine/fetch_lists/hpa_public_images.py): only listed green/blue channel JPEGs of
images.proteinatlas.org, the download gate before every request, at most 4 requests in flight with paced starts,
resume, 404 / 429 / 5xx handling, a gate refusal that stops the run, the log lines, and the committed list."""
import json
import threading
import time
from pathlib import Path

import pytest
import yaml

from data_engine.fetch_lists import hpa_public_images as fl
from data_engine.guard import ComplianceError

FIELDS = [f"{ab}/{100 + ab}_A{1 + ab % 12}_{f}" for ab in range(1, 21) for f in (1, 2)]
JPEG = b"\xff\xd8" + b"\x00\x11" * 50 + b"\xff\xd9"


class FakeHost:
    """Stands in for http_get: counts requests in flight; `status` maps a URL to an HTTP code (or a list, one per try)."""

    def __init__(self, status=None, delay=0.002, events=None):
        self.status, self.delay, self.events = dict(status or {}), delay, events if events is not None else []
        self.lock, self.active, self.max_active, self.calls = threading.Lock(), 0, 0, []

    def __call__(self, url):
        with self.lock:
            self.calls.append(url)
            self.events.append(("get", url))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            st = self.status.get(url)
            if isinstance(st, list):
                st = st.pop(0) if st else None
            if isinstance(st, tuple):
                raise fl.HttpStatus(*st)
            if st:
                raise fl.HttpStatus(st)
            return JPEG
        finally:
            with self.lock:
                self.active -= 1


def gate_recording(events, refuse=()):
    def gate(url):
        events.append(("gate", url))
        if url in refuse:
            raise ComplianceError(f"refused {url}")
    return gate


def run(tmp_path, urls, host, gate, **kw):
    kw.setdefault("interval", 0.0)
    return fl.fetch_all(urls, set(FIELDS), tmp_path, gate, get=host, sleep=lambda s: None, **kw)


def test_urls_of_and_check_url():
    urls = fl.urls_of(FIELDS[:2])
    assert urls == ["https://images.proteinatlas.org/1/101_A2_1_green.jpg",
                    "https://images.proteinatlas.org/1/101_A2_1_blue.jpg",
                    "https://images.proteinatlas.org/1/101_A2_2_green.jpg",
                    "https://images.proteinatlas.org/1/101_A2_2_blue.jpg"]
    assert fl.check_url(urls[0], set(FIELDS)) == "1/101_A2_1"
    assert fl.out_path(Path("/r"), urls[1]) == Path("/r/images/1/101_A2_1_blue.jpg")
    for bad in ("https://images.proteinatlas.org/1/101_A2_1_red.jpg",
                "https://images.proteinatlas.org/1/101_A2_1_yellow.jpg",
                "https://images.proteinatlas.org/1/101_A2_1_blue_red_green.jpg",
                "https://images.proteinatlas.org/1/101_A2_1_green.tif",
                "http://images.proteinatlas.org/1/101_A2_1_green.jpg",
                "https://images.proteinatlas.org.example.com/1/101_A2_1_green.jpg",
                "https://www.proteinatlas.org/1/101_A2_1_green.jpg",
                "https://images.proteinatlas.org/9/999_A1_1_green.jpg",          # well-formed but not a listed field
                "https://images.proteinatlas.org/../1/101_A2_1_green.jpg",
                "https://images.proteinatlas.org/1/101_A2_1_green.jpg?x=1",
                "https://images.proteinatlas.org/"):
        with pytest.raises(ValueError):
            fl.check_url(bad, set(FIELDS))


def test_gate_before_every_request_at_most_four_in_flight(tmp_path):
    events = []
    host = FakeHost(events=events, delay=0.01)
    urls = fl.urls_of(FIELDS)
    res = run(tmp_path, urls, host, gate_recording(events), workers=8)       # clamped to MAX_WORKERS
    assert res["fetched_now"] == len(urls) == 80 and res["failed"] == 0 and res["stopped"] is None
    assert 1 < host.max_active <= fl.MAX_WORKERS == 4
    gated = set()
    for kind, url in events:
        if kind == "gate":
            gated.add(url)
        else:
            assert url in gated                                          # gate passed before the request
    assert sorted(host.calls) == sorted(urls)
    assert all(fl.out_path(tmp_path, u).read_bytes() == JPEG for u in urls)
    log = [json.loads(x) for x in (tmp_path / res["fetch_log"]).read_text().splitlines()]
    assert len(log) == 80 and {r["status"] for r in log} == {"ok"} and all(r["bytes"] == len(JPEG) for r in log)
    assert res["bytes_on_disk"] == res["bytes_now"] == 80 * len(JPEG) and not list(tmp_path.rglob("*.part"))


def test_resume_requests_only_missing_files(tmp_path):
    urls = fl.urls_of(FIELDS[:3])
    fl.out_path(tmp_path, urls[0]).parent.mkdir(parents=True)
    fl.out_path(tmp_path, urls[0]).write_bytes(JPEG)
    host = FakeHost()
    res = run(tmp_path, urls, host, gate_recording([]))
    assert urls[0] not in host.calls and len(host.calls) == 5
    assert res["already_on_disk"] == 1 and res["fetched_now"] == 5 and res["files_on_disk"] == 6
    host2 = FakeHost()
    assert run(tmp_path, urls, host2, gate_recording([]))["fetched_now"] == 0 and host2.calls == []


def test_unlisted_url_is_refused_before_any_request(tmp_path):
    host = FakeHost()
    with pytest.raises(ValueError):
        run(tmp_path, fl.urls_of(FIELDS[:2]) + ["https://images.proteinatlas.org/1/101_A2_1_red.jpg"], host,
            gate_recording([]))
    assert host.calls == []


def test_status_handling_and_summary_line(tmp_path):
    urls = fl.urls_of(FIELDS[:3])
    slept = []
    host = FakeHost(status={urls[0]: 404, urls[1]: [(429, 7.0)], urls[2]: [500, 500, 500, 500], urls[3]: [503]})
    res = fl.fetch_all(urls, set(FIELDS), tmp_path, gate_recording([]), get=host, interval=0.0, sleep=slept.append)
    assert res["missing_404"] == 1 and res["failed"] == 1 and res["fetched_now"] == 4
    assert host.calls.count(urls[0]) == 1 and host.calls.count(urls[2]) == 4      # 404 is final; 5xx retried
    assert 7.0 in slept and 60.0 in slept                                       # Retry-After, else a growing pause
    line = fl.summary_line(res, "hpa_public")
    assert line["dataset_id"] == "hpa_public_subcellular" and line["human_actions"] == []
    assert line["files"][0]["ref"] == fl.IMAGE_REF and line["files"][0]["method"] == "url-list"
    assert len(line["deferred"]) == 1 and "1 URL(s) failed" in line["deferred"][0]
    assert len(line["flags"]) == 1 and "404" in line["flags"][0]
    clean = fl.summary_line({**res, "missing_404": 0, "failed": 0, "not_attempted": 0, "stopped": None}, "hpa_public")
    assert clean["deferred"] == [] and clean["flags"] == []


def test_consecutive_failures_stop_the_run(tmp_path):
    urls = fl.urls_of(FIELDS)
    host = FakeHost(status={u: 403 for u in urls})
    res = run(tmp_path, urls, host, gate_recording([]), workers=1, max_consecutive_failures=3)
    assert res["stopped"] == "3 failures in a row" and res["failed"] == 3 and res["not_attempted"] == 77
    assert len(host.calls) == 3 and fl.summary_line(res, "hpa_public")["deferred"]


def test_gate_refusal_stops_without_requesting(tmp_path):
    urls = fl.urls_of(FIELDS[:4])
    host = FakeHost()
    with pytest.raises(fl.RefusedRun) as e:
        run(tmp_path, urls, host, gate_recording([], refuse=set(urls)), workers=1)
    assert host.calls == [] and isinstance(e.value.error, ComplianceError)
    assert e.value.res["not_attempted"] == len(urls) and "download gate refused" in e.value.res["stopped"]


def test_gate_error_stops_the_run_cleanly(tmp_path):
    urls = fl.urls_of(FIELDS[:4])
    host = FakeHost()

    def broken_gate(url):
        if url != urls[0]:
            raise OSError("registry file mid-write")
    res = run(tmp_path, urls, host, broken_gate, workers=1)
    assert host.calls == [urls[0]] and res["fetched_now"] == 1 and res["not_attempted"] == 7
    assert res["stopped"].startswith("download gate failed on") and fl.summary_line(res, "hpa_public")["deferred"]


def test_pacer_spaces_request_starts():
    now, sleeps = [100.0], []

    def sleep(s):
        sleeps.append(round(s, 6))
        now[0] += s
    p = fl.Pacer(0.25, clock=lambda: now[0], sleep=sleep)
    p.wait()
    p.wait()
    now[0] += 0.1
    p.wait()
    assert sleeps == [0.25, 0.15]


def test_gate_rereads_registry_and_ledger_on_schedule():
    loads, checks = [], []
    g = fl.Gate(refresh_s=3600, loader=lambda: (loads.append(1) or ({"l": 1}, {"e": 1})),
                check=lambda eid, url, ledger, entries: checks.append((eid, url, ledger, entries)))
    g("u1")
    g("u2")
    assert len(loads) == 1 and checks[1] == ("hpa_public_subcellular", "u2", {"l": 1}, {"e": 1})
    g.refresh_s = -1
    g("u3")
    assert len(loads) == 2


def test_main_refuses_more_than_four_workers():
    with pytest.raises(SystemExit):
        fl.main(["fetch", "--workers", "5"])
    with pytest.raises(SystemExit):
        fl.main(["fetch", "--interval", "0.01"])


def test_committed_list_agrees_with_registry_and_gate():
    from data_engine.registry.ledger import DATASETS, assert_download_allowed
    plan = fl.load_list()
    e = yaml.safe_load((DATASETS / "hpa_public_subcellular.yaml").read_text())
    exp = e["adapter_args"]["expected_selection"]
    assert plan["host"] == fl.HOST and plan["channels"] == ["green", "blue"] and plan["release"] == "26.0"
    assert plan["counts"] == exp and len(plan["fields"]) == exp["fields"] == len(set(plan["fields"]))
    assert plan["selection"] == e["adapter_args"]["selection"]
    urls = fl.urls_of(plan["fields"])
    assert all(fl.check_url(u, set(plan["fields"])) for u in urls)
    assert {name: meta["bytes"] for name, meta in plan["tables"].items()} == {
        "subcell_image_umap_features.tsv": 2132858019, "subcellular_location.tsv": 2072348,
        "subcellular_locations.tsv": 1279}
    assert_download_allowed("hpa_public_subcellular", urls[0])                 # approved, terms unchanged, host listed
    with pytest.raises(ComplianceError):
        assert_download_allowed("hpa_public_subcellular", "https://example.org/1/101_A2_1_green.jpg")
