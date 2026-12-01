"""RUS-CHN hand small joints (rus_chn): the member-review rules on the archive's real member names (8,210 kept, no split),
the adapter on a synthetic release (atlas and grade labels from the folders; copy clusters from byte copies and from
registration links, including re-scaled and re-cropped copies; a copy under two grades dropped from the grade entry only,
a copy under two atlases dropped everywhere; neighbouring bones of one radiograph grouped by their pixel-identical
overlap without becoming copies or conflicts, including overlaps only 1, 3 and 5 px thick found by the edge-strip seeds
(the 5 px one with the first crop in sort order on the right), while an identical but flat edge overlap is not linked; a
coloured crop skipped, one group per crop across entries, every record train), the seed geometry and the refusal to run
when a seed was ignored, the layout guards, the ten registry entries with their ledger approvals, the disclosed fetch route
and holdout_frac 0, and, while the extracted files are on disk, the real release against the registry counts and the link
caches."""
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from scipy.ndimage import gaussian_filter

from data_engine.adapters.core import AdapterError, iter_dataset
from data_engine.adapters.custom import exposure_links as el
from data_engine.adapters.custom import registration_links as rl
from data_engine.adapters.custom import rus_chn as m
from data_engine.download import _excluded, _extract_cfg, raw_dir
from data_engine.registry.ledger import DATASETS, assert_dataset_approved, load_ledger, terms_hash

ATLASES = ["DIP", "DIPFirst", "MCP", "MCPFirst", "MIP", "PIP", "PIPFirst", "Radius", "Ulna"]
SUFFIX = {"Radius": "radius", "Ulna": "ulna", "MCPFirst": "mcpfirst", "PIPFirst": "pipfirst", "DIPFirst": "dipfirst",
          "MCP": "mcp", "PIP": "pip", "MIP": "mip", "DIP": "dip"}
GRADES = {"Radius": 14, "Ulna": 12, "MCPFirst": 11, "PIPFirst": 12, "DIPFirst": 11, "MCP": 10, "PIP": 12, "MIP": 12,
          "DIP": 11}
IDS = ["rus_chn_joint"] + [f"rus_chn_grade_{SUFFIX[a]}" for a in ATLASES]
E = {i: yaml.safe_load((DATASETS / f"{i}.yaml").read_text()) for i in IDS}
NOTES = ("approved in Claude Code session on user instruction (2026-11-28: 'you have my yes on RUS-CHN', accepting the "
         "provenance caveat: CC0 declared by an individual uploader, image source not stated); the user confirmed on "
         "2026-11-28 to keep this anonymously fetched copy (identical bytes to the LFS pointer, fetch disclosed); re-stamped "
         "by the coordinator on the user's RUS-CHN approval and this confirmation, licence unchanged | re-stamped in Claude "
         "Code session on the user's RUS-CHN approval (licence unchanged; 2026-11-29: the source.download note now lists "
         "every request of 2026-11-28 to the host, adding the 02:46 repository-page GET, the 02:54 --probe run, a "
         "verifier's three GETs at 07:13, the anonymous LFS batch request at 08:15:26 and the anonymous info/refs request at "
         "08:19:49)")


# ---- member review (fetch_config rus_chn.extract) ---------------------------------------------------------------------
REAL_NAMES = [   # verbatim member names from arthrosis.zip.members.txt (2026-11-28)
    "arthrosis/DIP/1/DIP_10061143.png", "arthrosis/DIP/6/DIP_235631.png", "arthrosis/PIP/6/PIP_235631.png",
    "arthrosis/PIP/12/PIP_71220.png", "arthrosis/MCPFirst/3/MCPFirst_71220.png", "arthrosis/MIP/6/MID_840780.png",
    "arthrosis/Radius/1/Radius_952346.png", "arthrosis/Ulna/1/Ulna_952346.png", "arthrosis/Radius/11/Radius_413359.png",
    "arthrosis/Radius/12/Radius_413358.png", "arthrosis/PIPFirst/1/PIPFirst_60016.png",
    "arthrosis/DIPFirst/11/DIPFirst_633358.png", "arthrosis/MCP/10/MCP_302713.png", "arthrosis/Ulna/5/Ulna_366254.png",
]


def test_member_rules_keep_every_real_member_and_skip_split_names():
    cfg = _extract_cfg("rus_chn")
    assert cfg["manual_reviewed"] is True
    excl = cfg["exclude"]
    assert not [n for n in REAL_NAMES + ["arthrosis.zip"] if _excluded(n, excl)]
    for name in ("arthrosis/test/DIP/1/x.png", "arthrosis/DIP/Test/x.png", "arthrosis/TEST/x.png", "arthrosis/val/x.png",
                 "val/x.png", "arthrosis/Validation/x.png", "arthrosis/VAL/x.png", "arthrosis/测试/x.png",
                 "arthrosis/验证集/x.png", "__MACOSX/arthrosis/._x.png", "arthrosis/.DS_Store", "arthrosis/Thumbs.db"):
        assert _excluded(name, excl), name


# ---- synthetic release ------------------------------------------------------------------------------------------------
def _base(seed: int, h: int, w: int) -> np.ndarray:
    """A grey radiograph-like field (smooth shape plus fine texture, distinct per seed), stored as RGB with R = G = B."""
    rng = np.random.default_rng(seed)
    smooth = np.asarray(Image.fromarray(rng.integers(40, 220, (6, 5), dtype=np.uint8)).resize((w, h), Image.BICUBIC),
                        dtype=np.float64)
    tex = gaussian_filter(rng.normal(size=(h, w)), 1.2)
    g = np.clip(smooth + 35.0 * tex / tex.std(), 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def _resized(a: np.ndarray, f: float) -> np.ndarray:
    h, w = a.shape[:2]
    return np.asarray(Image.fromarray(a).resize((round(w * f), round(h * f)), Image.BICUBIC))


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def make_release(tmp: Path) -> tuple[Path, dict]:
    """raw/arthrosis/<atlas>/<grade>/<prefix>_<n>.png with the cases the adapter must handle; returns (raw, files)."""
    raw = tmp / "raw"
    files = {}
    seed = 0

    def put(atlas, grade, n, a=None):
        nonlocal seed
        seed += 1
        a = _base(1000 + seed, 56, 40) if a is None else a
        prefix = "MID" if atlas == "MIP" else atlas
        rel = f"arthrosis/{atlas}/{grade}/{prefix}_{n}.png"
        _save(raw / rel, a)
        files[rel] = a
        return a

    def recrop_pair(seed_base):
        """Two crops of one exposure: a box of the base, and a wider box of a 0.7x re-scaled copy of the base."""
        b = _base(seed_base, 120, 90)
        return b[10:110, 8:80].copy(), _resized(b, 0.7)

    for atlas in ATLASES:                               # two distinct crops in grades 1 and 2 of every atlas
        for grade in (1, 2):
            put(atlas, grade, 10 * grade + 1)
            put(atlas, grade, 10 * grade + 2)
    same = put("Radius", 1, 100)                        # byte copy within one grade: the second is skipped
    put("Radius", 1, 101, same)
    a, b = recrop_pair(7)                               # one exposure under Radius 1 and 2: dropped from the grade entry
    put("Radius", 1, 300, a)
    put("Radius", 2, 301, b)
    a, b = recrop_pair(8)                               # one exposure under Radius and Ulna: dropped everywhere
    put("Radius", 1, 400, a)
    put("Ulna", 1, 401, b)
    a, b = recrop_pair(9)                               # one exposure twice in one grade: one group, both kept
    put("Ulna", 2, 500, a)
    put("Ulna", 2, 501, b)
    hand = _base(10, 120, 90)                           # neighbouring bones of one radiograph, boxes overlapping by
    put("MCP", 2, 700, hand[0:70, 10:80].copy())        # 20-24%: one group, no copy, no conflict, both kept
    put("PIP", 2, 701, hand[50:120, 0:60].copy())
    hand2 = _base(11, 120, 90)                          # boxes sharing a strip only 3 px wide (50 x 3 = 150 px): too thin
    put("DIP", 2, 710, hand2[0:60, 0:45].copy())        # for any 8 x 8 window, found by the 3 x 22 edge-strip seeds
    put("MIP", 2, 711, hand2[10:70, 42:87].copy())
    hand3 = _base(12, 140, 100)                         # boxes sharing one row (1 x 75 px): found by the 1 x 64 seeds
    put("MCPFirst", 2, 720, hand3[0:60, 5:85].copy())
    put("PIPFirst", 2, 721, hand3[59:120, 10:95].copy())
    hand4 = _base(15, 70, 100)                          # a 5 px strip (55 x 5 px) whose first crop in sort order (DIP) is
    put("DIP", 2, 740, hand4[5:65, 40:90].copy())       # the RIGHT one: its left strip meets the right strip of MID_741
    put("MIP", 2, 741, hand4[0:60, 0:45].copy())
    left, right = _base(13, 56, 40), _base(14, 56, 40)  # two other hands whose edges are the same flat grey (2 px wide):
    left[:, -2:] = 90                                   # identical over 112 px but without texture, so not linked
    right[:, :2] = 90
    put("DIPFirst", 2, 730, left)
    put("Radius", 2, 731, right)
    colour = _base(77, 56, 40)                          # coloured detector box burned in: skipped
    colour[2:6, 2:30] = [200, 0, 160]
    put("MCP", 1, 600, colour)
    return raw, files


def _entry(eid: str, raw: Path, **over) -> dict:
    e = copy.deepcopy(E[eid])
    counts = Counter(p.parts[-3] for p in (raw / "arthrosis").rglob("*.png"))
    e["adapter_args"].update({"expected_atlas_counts": dict(counts), **over})
    e["adapter_args"]["registration"]["workers"] = 1
    e["adapter_args"]["exposure"]["workers"] = 1
    if e["adapter_args"]["mode"] == "grade":
        atlas = e["adapter_args"]["atlas"]
        e["adapter_args"]["expected_grade_counts"] = dict(Counter(p.parts[-2] for p in (raw / "arthrosis" / atlas).rglob("*.png")))
    return e


def test_joint_and_grade_records_on_a_synthetic_release(tmp_path):
    raw, files = make_release(tmp_path)
    st_j, st_r, st_u = Counter(), Counter(), Counter()
    joint = list(iter_dataset(_entry("rus_chn_joint", raw), raw, tmp_path / "w", st_j, source="raw"))
    radius = list(iter_dataset(_entry("rus_chn_grade_radius", raw), raw, tmp_path / "w", st_r, source="raw"))
    ulna = list(iter_dataset(_entry("rus_chn_grade_ulna", raw), raw, tmp_path / "w", st_u, source="raw"))
    rels_j = {r["relpath"] for r in joint}
    # joint: every crop once, except the second byte copy, the Radius/Ulna copy and the coloured crop
    gone = {"arthrosis/Radius/1/Radius_101.png", "arthrosis/Radius/1/Radius_400.png", "arthrosis/Ulna/1/Ulna_401.png",
            "arthrosis/MCP/1/MCP_600.png"}
    assert rels_j == set(files) - gone
    assert st_j["skip:duplicate_image"] == 1 and st_j["skip:atlas_conflict_cluster"] == 2
    assert st_j["skip:colour_overlay"] == 1 and st_j["atlas_conflict_clusters"] == 1 and st_j["grade_conflict_clusters"] == 1
    assert st_j["byte_copies"] == 1 and st_j["copy_links"] == 4            # the byte copy and the three re-crops register
    assert st_j["exposure_links"] == 5 and st_j["exposure_links_thin"] == 3  # the byte copy and four neighbouring pairs
    assert all(r["labels"] == [r["relpath"].split("/")[1]] and r["official_split"] == "train" for r in joint)
    assert {r["split"] for r in joint + radius + ulna} == {"train"}          # holdout_frac 0: every record trains
    assert {"arthrosis/Radius/1/Radius_300.png", "arthrosis/Radius/2/Radius_301.png"} <= rels_j   # same atlas: kept in joint
    # grade entries: the folder grade; the two-grade copy is dropped from the Radius grades, the Radius/Ulna copy from both
    assert {r["relpath"] for r in radius} == {r for r in rels_j if r.startswith("arthrosis/Radius/")} - \
        {"arthrosis/Radius/1/Radius_300.png", "arthrosis/Radius/2/Radius_301.png"}
    assert st_r["skip:grade_conflict_cluster"] == 2 and st_r["skip:atlas_conflict_cluster"] == 1
    assert st_r["skip:duplicate_image"] == 1
    assert all(r["labels"] == [r["relpath"].split("/")[2]] for r in radius + ulna)
    assert {r["relpath"] for r in ulna} == {r for r in rels_j if r.startswith("arthrosis/Ulna/")}
    # one group per crop in every entry; the re-scaled re-crop shares its original's group
    g = {r["relpath"]: (r["group"], r["split"]) for r in joint}
    assert all(g[r["relpath"]] == (r["group"], r["split"]) for r in radius + ulna)
    a, b = "arthrosis/Ulna/2/Ulna_500.png", "arthrosis/Ulna/2/Ulna_501.png"
    assert g[a][0] == g[b][0] == a and next(r for r in joint if r["relpath"] == b)["cluster_size"] == 2
    assert g["arthrosis/Radius/1/Radius_300.png"][0] == g["arthrosis/Radius/2/Radius_301.png"][0]
    # neighbouring bones of one radiograph: one group, but neither a copy nor a conflict (both kept, own labels)
    m7, p7 = "arthrosis/MCP/2/MCP_700.png", "arthrosis/PIP/2/PIP_701.png"
    rec = {r["relpath"]: r for r in joint}
    assert {m7, p7} <= rels_j and g[m7] == g[p7] and rec[m7]["labels"] == ["MCP"] and rec[p7]["labels"] == ["PIP"]
    assert rec[m7]["cluster_size"] == rec[p7]["cluster_size"] == 1 and rec[m7]["exposure_group_size"] == 2
    # overlaps too thin for any 8 x 8 window (3 px and 1 px) join through the edge-strip seeds; a flat one does not
    d10, m11 = "arthrosis/DIP/2/DIP_710.png", "arthrosis/MIP/2/MID_711.png"
    c20, p21 = "arthrosis/MCPFirst/2/MCPFirst_720.png", "arthrosis/PIPFirst/2/PIPFirst_721.png"
    f30, r31 = "arthrosis/DIPFirst/2/DIPFirst_730.png", "arthrosis/Radius/2/Radius_731.png"
    assert g[d10] == g[m11] and g[c20] == g[p21] and g[f30] != g[r31]
    assert rec[d10]["cluster_size"] == 1 and rec[d10]["exposure_group_size"] == 2 and rec[m11]["labels"] == ["MIP"]
    d40, m41 = "arthrosis/DIP/2/DIP_740.png", "arthrosis/MIP/2/MID_741.png"
    assert g[d40] == g[m41] and rec[d40]["exposure_group_size"] == 2
    assert len({g[r][0] for r in rels_j}) == len(rels_j) - 6
    found = json.loads((raw / "_derived" / "registration_links.json").read_text())
    assert found["stats"]["pairs_scored"] == len(files) * (len(files) - 1) // 2   # every pair, no prefilter
    links = rl.copy_links(found, E["rus_chn_joint"]["adapter_args"]["registration"]["link"])
    assert {(s["a"], s["b"]) for s in links} >= {(a, b), ("arthrosis/Radius/1/Radius_400.png", "arthrosis/Ulna/1/Ulna_401.png")}
    assert (m7, p7) not in {(s["a"], s["b"]) for s in links}
    efound = json.loads((raw / "_derived" / "exposure_links.json").read_text())
    assert efound["stats"]["ignored_windows"] == 0 and efound["settings"]["strips"] == {
        "1": 64, "2": 32, "3": 22, "4": 16, "5": 13, "6": 11, "7": 10}
    ex = el.exposure_links(efound, E["rus_chn_joint"]["adapter_args"]["exposure"])
    hit = next(s for s in ex if (s["a"], s["b"]) == (m7, p7))
    assert hit["equal"] == 1.0 and hit["area"] == 20 * 50 and (hit["dy"], hit["dx"]) == (50, -10) and not hit["thin"]
    hit = next(s for s in ex if (s["a"], s["b"]) == (d10, m11))
    assert hit["equal"] == 1.0 and (hit["dy"], hit["dx"], hit["oh"], hit["ow"]) == (10, 42, 50, 3) and hit["thin"]
    assert hit["votes_window"] == 0 and hit["votes_strip"] == 50 - 22 + 1             # every 3 x 22 window of the strip
    hit = next(s for s in ex if (s["a"], s["b"]) == (c20, p21))
    assert hit["equal"] == 1.0 and (hit["dy"], hit["dx"], hit["oh"], hit["ow"]) == (59, 5, 1, 75) and hit["thin"]
    assert hit["votes_window"] == 0 and hit["votes_strip"] == 75 - 64 + 1
    hit = next(s for s in ex if (s["a"], s["b"]) == (d40, m41))                       # a = the right crop: b at (-5, -40)
    assert hit["equal"] == 1.0 and (hit["dy"], hit["dx"], hit["oh"], hit["ow"]) == (-5, -40, 55, 5) and hit["thin"]
    assert hit["votes_window"] == 0 and hit["votes_strip"] == 55 - 13 + 1
    assert not [s for s in ex if {s["a"], s["b"]} == {f30, r31}]
    assert not [o for o in efound["overlaps"] if {o[0], o[1]} == {f30, r31}]          # never even proposed


def test_seed_geometry_and_refusal_when_a_seed_is_ignored(tmp_path):
    cfg = E["rus_chn_joint"]["adapter_args"]["exposure"]
    assert el.strip_lengths(cfg) == {1: 64, 2: 32, 3: 22, 4: 16, 5: 13, 6: 11, 7: 10}
    assert all(w * L >= cfg["min_area"] and L >= cfg["k"] for w, L in el.strip_lengths(cfg).items())
    raw, _ = make_release(tmp_path)
    e = _entry("rus_chn_joint", raw)
    e["adapter_args"]["exposure"]["max_run"] = 1        # every shared window value now exceeds the cap
    with pytest.raises(AdapterError, match="ignored"):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_layout_guards(tmp_path):
    raw, _ = make_release(tmp_path)
    with pytest.raises(AdapterError, match="mode"):
        list(iter_dataset(_entry("rus_chn_joint", raw, mode="other"), raw, tmp_path / "w", Counter(), source="raw"))
    e = _entry("rus_chn_joint", raw)
    e["adapter_args"]["expected_atlas_counts"]["DIP"] += 1
    with pytest.raises(AdapterError, match="expected"):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))
    e = _entry("rus_chn_grade_radius", raw)
    e["adapter_args"]["expected_grade_counts"]["1"] += 1
    with pytest.raises(AdapterError, match="grade counts"):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))
    for bad in ("arthrosis/MIP/1/MIP_9.png", "arthrosis/Radius/1/radius_9.png", "arthrosis/Radius/x/Radius_9.png",
                "arthrosis/Radius/1/Radius_9.jpg"):
        raw2, _ = make_release(tmp_path / bad.replace("/", "_"))
        _save(raw2 / bad, _base(5, 56, 40))
        with pytest.raises(AdapterError, match="unexpected"):
            list(iter_dataset(_entry("rus_chn_joint", raw2), raw2, tmp_path / "w", Counter(), source="raw"))
    raw3, _ = make_release(tmp_path / "c")
    (raw3 / "arthrosis" / "Other").mkdir()
    with pytest.raises(AdapterError, match="atlas folders"):
        list(iter_dataset(_entry("rus_chn_joint", raw3), raw3, tmp_path / "w", Counter(), source="raw"))
    with pytest.raises(AdapterError, match="does not exist"):
        list(iter_dataset(_entry("rus_chn_joint", raw3), tmp_path / "none", tmp_path / "w", Counter(), source="raw"))


# ---- registry entries and ledger ----------------------------------------------------------------------------------------
def test_registry_entries_share_one_source_licence_and_grouping():
    hashes = {terms_hash(e) for e in E.values()}
    assert len(hashes) == 1
    reg0 = E["rus_chn_joint"]["adapter_args"]["registration"]
    for eid, e in E.items():
        assert e["source"]["download_group"] == "rus_chn" and e["adapter"] == "custom" and e["mmbu_source_risk"] == "possible_source"
        refs = e["source"]["download"]
        assert [(r["method"], r["ref"], r["filename"], r["bytes"], r["sha256"]) for r in refs] == [
            ("http", "https://git.aistudio.baidu.com/181096/SnGEHZ4Q.git", "arthrosis.zip", 148381355,
             "def74fd0d5c7d0c807e5f1aa637f58604ed7fc51e3db342271f0e1ee260e6253")]
        note = refs[0]["note"]
        assert "NOT A PUBLIC DOWNLOAD" in note and "git/2.40.0" in note and "not contacted again" in note
        for fact in ("Every request to git.aistudio.baidu.com, and to the storage href it returned",
                     "(1) 02:44:47-02:46:25, the coordinator's probes", "pointer-only clone",
                     "(2) 02:46:12-02:46:15, this registration: GET of the repository web page (HTTP 404",
                     "(3) 02:54:28-02:54:37, the placement script's --probe run", "(4) 02:54:43-02:55:45, the server placement",
                     "(5) 07:13:19-07:13:26, a verifier's three GETs", "contents/arthrosis.zip?ref=master (HTTP 200)",
                     "/api/v1/repos/181096/SnGEHZ4Q answer HTTP 404", "the only request behind the repository-endpoint 404",
                     "(6) 08:03", "git never sent the token", "stopped at 08:15",
                     "(7) 08:15:26, POST <this URL>/info/lfs/objects/batch without a credential (HTTP 200",
                     "'aistudio' (HTTP 401)", "(08:15:42)", "'Vijayavallabh' (08:19:28", "'Authorization: token' header",
                     "'default' (12:12)", "at 08:19:49 also GET <this URL>/info/refs?service=git-upload-pack without a "
                     "credential (HTTP 200)", "Provenance: the disclosed anonymous fetch (4)",
                     "user confirmed on 2026-11-28 to keep this anonymously fetched copy"):
            assert fact in note, fact
        text = json.dumps(e, ensure_ascii=False)
        assert "public git repository" not in text and "REST API" not in text and "pending the user" not in text
        notes = e["split"]["notes"]
        assert "share no image region" not in notes and "3,817 links" not in notes and "somewhat optimistic" not in notes
        for fact in ("4,342 links, all 100% equal", "525 are 1-7 px thick", "w x max(8, ceil(64 / w))", "none is ignored",
                     "found 524 textured pixel-identical overlaps 1-7 px thick, all among these links",
                     "Groups: 3,661, of which 2,367 hold 2-10 crops (6,916 crops", "1,294 are single crops",
                     "Not linked: overlaps without a textured seed", "no holdout",
                     "so no leak-free holdout exists: adapter_args.holdout_frac is 0 (2026-11-29), every record trains"):
            assert fact in notes, fact
        assert "holdout_frac 0" in e["notes"] and "no MSV-ID items" in e["notes"]
        assert e["adapter_args"]["holdout_frac"] == 0 and e["adapter_args"]["holdout_namespace"] is None
        assert e["license"]["tier"] == "A" and e["license"]["terms"].startswith("CC0") and e["license"]["permission"] is None
        assert e["split"]["use"] == ["train"] and e["split"]["group_key"] == "near_duplicate_cluster"
        a = e["adapter_args"]
        assert a["root"] == "arthrosis" and a["file_prefixes"] == {"MIP": "MID"} and "near_dup_tiers" not in a
        assert a["expected_atlas_counts"] == {"DIP": 1262, "DIPFirst": 632, "MCP": 1262, "MCPFirst": 633, "MIP": 1262,
                                              "PIP": 1262, "PIPFirst": 632, "Radius": 633, "Ulna": 632}
        assert a["registration"] == reg0 and a["registration"]["link"] == {"bp_ncc": 0.95, "raw_ncc": 0.98, "overlap": 0.5}
        assert a["exposure"] == {"k": 8, "min_std": 3.0, "max_run": 32, "seed": 12345, "min_equal": 0.99, "min_area": 64,
                                 "workers": 16}
        assert "training_hold" not in e and "RUS-CHN" not in e["question"]["context"]
        assert "478 copy clusters" in e["split"]["notes"] and "108 clusters" in e["split"]["notes"]
    joint = E["rus_chn_joint"]
    assert {lab["native"] for lab in joint["labels"]} == set(ATLASES) and joint["adapter_args"]["mode"] == "joint"
    assert joint["adapter_args"]["verified_counts"]["records"] == {"train": 8183}
    assert all(set(v) == {"train"} for e in E.values() for v in e["adapter_args"]["verified_counts"].values())
    total = 0
    for atlas in ATLASES:
        e = E[f"rus_chn_grade_{SUFFIX[atlas]}"]
        a = e["adapter_args"]
        assert a["mode"] == "grade" and a["atlas"] == atlas
        grades = [str(g) for g in range(1, GRADES[atlas] + 1)]
        assert [lab["native"] for lab in e["labels"]] == grades == list(a["expected_grade_counts"])
        assert sum(a["expected_grade_counts"].values()) == a["expected_atlas_counts"][atlas]
        v = a["verified_counts"]
        assert all(v[g]["train"] <= a["expected_grade_counts"][g] for g in grades)
        assert sum(v[g]["train"] for g in grades) == v["records"]["train"]
        total += v["records"]["train"]
    assert total == 7967


def test_ledger_rows_are_approved_on_the_user_instruction():
    ledger = load_ledger()
    for eid in IDS:
        row = ledger[eid]
        assert row["status"] == "approved" and row["approved_by"] == "Vijayavallabh" and row["approved_date"] == "2026-11-28"
        # later decisions (e.g. the user's 2026-12-01 ratification) are appended after NOTES
        assert row["tier"] == "A" and row["notes"].startswith(NOTES) and "git.aistudio.baidu.com" in row["host"]
        assert row["terms_hash"] == terms_hash(E[eid])
        assert_dataset_approved(eid)


# ---- the real release (while the extracted files are on disk) -----------------------------------------------------------
REAL = raw_dir(E["rus_chn_joint"]) / "arthrosis"
EXAMPLES = [("PIP/7/PIP_262613", "PIP/8/PIP_458763"), ("Radius/3/Radius_415265", "Radius/3/Radius_574379"),
            ("MIP/6/MID_531436", "MIP/6/MID_911742"), ("DIPFirst/5/DIPFirst_1047395", "DIPFirst/7/DIPFirst_711345"),
            ("Ulna/4/Ulna_426339", "Ulna/5/Ulna_674388")]   # re-scaled / re-cropped copies the hash tiers had missed
SAME_EXPOSURE = [("MCP/6/MCP_368703", "PIP/7/PIP_349703"), ("Radius/6/Radius_643512", "Ulna/4/Ulna_609511"),
                 ("DIP/6/DIP_116617", "MIP/11/MID_181617"), ("MIP/3/MID_124233", "PIP/4/PIP_195233"),
                 ("MCP/10/MCP_875790", "PIP/12/PIP_519694"), ("DIPFirst/4/DIPFirst_1029379", "PIPFirst/4/PIPFirst_676264")]
# neighbouring bones of one radiograph the copy links had left apart (the last two pair a crop with a re-scaled copy)
THIN_EXPOSURE = [("DIP/10/DIP_756482", "MIP/9/MID_711482"), ("MIP/1/MID_588636", "PIP/1/PIP_567636"),
                 ("DIP/11/DIP_194439", "MIP/7/MID_277439"), ("MCP/8/MCP_861730", "PIP/10/PIP_998730"),
                 ("DIP/8/DIP_999662", "MIP/7/MID_942662")]
# overlaps 1-7 px thick (7 x 119 px across the earlier holdout; 7 x 86 and 6 x 84 from the third verification's sample;
# 35 x 2 px with an overlap std of 2.97 but a textured 2 x 32 seed; 1 x 124 px)


@pytest.mark.skipif(not REAL.is_dir(), reason="arthrosis.zip not extracted (or raw released after compaction)")
def test_real_release_matches_the_registry():
    a = E["rus_chn_joint"]["adapter_args"]
    crops = m.list_crops(REAL, a["expected_atlas_counts"], a["file_prefixes"])
    assert len(crops) == 8210
    for atlas in ATLASES:
        got = Counter(g for at, g, _ in crops if at == atlas)
        assert dict(got) == E[f"rus_chn_grade_{SUFFIX[atlas]}"]["adapter_args"]["expected_grade_counts"], atlas
    found = json.loads((raw_dir(E["rus_chn_joint"]) / "_derived" / "registration_links.json").read_text())
    assert found["settings"] == rl.settings_of(a["registration"])
    assert found["polish"]["settings"] == rl.polish_settings(a["registration"])
    assert found["stats"]["pairs_scored"] == 8210 * 8209 // 2
    st = Counter()
    recs = list(iter_dataset(E["rus_chn_joint"], raw_dir(E["rus_chn_joint"]), None, st, source="raw"))
    assert dict(Counter(r["split"] for r in recs)) == a["verified_counts"]["records"]
    assert st["copy_links"] == 498 and st["byte_copies"] == 15 and st["skip:colour_overlay"] == 1
    assert st["atlas_conflict_clusters"] == 6 and st["grade_conflict_clusters"] == 108
    assert st["exposure_links"] == 4342 and st["exposure_links_thin"] == 525 and st["exposure_groups_multi"] == 2367
    efound = json.loads((raw_dir(E["rus_chn_joint"]) / "_derived" / "exposure_links.json").read_text())
    assert efound["settings"] == el.settings_of(a["exposure"])
    assert efound["stats"] == {"windows": 119360845, "strip_windows": 15117371, "longest_window_run": 4,
                               "longest_strip_run": 4, "ignored_windows": 0, "candidates_window": 3863,
                               "candidates_strip": 526, "candidates": 4389}
    links = el.exposure_links(efound, a["exposure"])
    assert len(links) == 4342 and all(s["equal"] == 1.0 for s in links)
    grp = {r["relpath"]: r["group"] for r in recs}
    assert len(set(grp.values())) == sum(a["verified_counts"]["groups"].values())
    for x, y in EXAMPLES + SAME_EXPOSURE + THIN_EXPOSURE:
        assert grp[f"arthrosis/{x}.png"] == grp[f"arthrosis/{y}.png"], (x, y)
    thin = {frozenset((s["a"], s["b"])) for s in links if s["thin"]}
    assert all(frozenset((f"arthrosis/{x}.png", f"arthrosis/{y}.png")) in thin for x, y in THIN_EXPOSURE)
    assert {r["split"] for r in recs} == {"train"} and a["holdout_frac"] == 0     # no holdout, no MSV-ID items
    sizes = []
    for _, _, p in crops:                       # every crop >= k px on every side: the edge-strip seeds see every thin
        with Image.open(p) as im:               # overlap (exposure_links docstring); adapter docstring: 37-401 x 45-528
            sizes.append(im.size)
    assert (min(w for w, _ in sizes), max(w for w, _ in sizes), min(h for _, h in sizes), max(h for _, h in sizes)) == \
        (37, 401, 45, 528)
