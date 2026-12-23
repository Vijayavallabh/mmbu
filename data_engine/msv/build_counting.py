"""Counting slice M1 (docs/overhaul_plan_2026-12-19.md section 6 M1; decision D3, approved by the user on 2026-12-19 at
23:38 CET): held-out counting items, in the MSV item format, for the purpose bar B7 (plan section 5) and its validity
check. No model is scored here.

Entries (`select`): registry entries with a counting task, ledger row approved, role train, no training_hold, with rows in
the frozen v9.4 training data (sft/v94 FREEZE_MANIFEST.json data.rows_per_dataset) and a holdout slice
(adapter_args.holdout_frac > 0: not lizard, endovis2017_ris_binary or zn_tb_sputum_bacilli), except hyperkvasir, whose
1,000 polyp images kvasir_seg holds too: each polyp image is used once, through kvasir_seg (plan sections 6 M1 and 7.2).

Records, per entry:
  - the holdout slice only (never trained: training uses split train only), registry exclusions
    (build_shards.apply_exclusions), records an adapter marks msv_ok false left out, counting-eligible (count > 0);
  - only records whose count answers the question an item asks (count_answers_question): the registry counting task names
    its objects; or the record names its counted class (count_label) and the item names that class (the record's most
    frequent box label, else its first most frequent label, as data_engine.tasks.build.counting_objects picks it); or,
    without count_label, the count equals the named label's number of boxes, or the record has no boxes and one label.
    A record whose count is of other objects than the named ones (e.g. a PanNuke tile: count = every nucleus, the most
    frequent class named; an NLM thin-smear crop with more uninfected than parasitized cells: the question names the
    uninfected cells, the count is of the parasitized ones) would ask for one thing and score another, so it is left out
    (composition 'count_mismatch_excluded');
  - every candidate image is hash-checked against every reference set (reference_hashes/*.npz with their set rules,
    dihedral rows and the candidate de-padded hashes) and against the v9.4 training-candidate index (the raw hashes of
    every training candidate of the 459 v9.4 entries, plan v9x, V94_INDEX_KEY: it holds every training image of these
    entries, so it also stands for each entry's own training images), and optionally against the images of further
    training files (--images-jsonl, e.g. the v9.5 counting extension); a hit drops the record's whole group, an
    unreadable image drops the record;
  - a group whose source identity the MSV closure already drops (eval.msv: a reference-filter drop in another set) is
    left out, and so is an entry tied to a dropped group by a link the identity cannot follow, so that installing M1
    never changes what scorers read elsewhere.
Byte copies among all candidates, and near-duplicate images (re-encodes, resizes) of different entries (e.g. a
kvasir_instrument frame that is a kvasir_seg image), form one cluster, and a cluster gives at most one item; near-duplicates
inside one entry stay distinct records (the group cap limits them).

Selection, per entry: at most PER_ENTRY items and at most PER_GROUP per group, round robin over the count buckets
min(count, 10) in numeric order, records shuffled within a bucket (seeded). Items: the bank's counting skeleton (question
bank v1) at full context, answer str(count) (scored by the exact-integer branch of eval.harness_replica.score: parse_int
of the extracted answer == int(answer)), no options (the held-out sets are open-ended VQA), the stored image as
build_msv stores an ungrounded item (storage resize, JPEG).

Constant baseline (validity check, plan section 6 M1): per entry the modal count (ties: the smaller count) of its counting
TRAINING records (split train, official training split, registry exclusions, the v9.4 drop list drops_v9x.json applied as
build_v9's PrecomputedDeduper applies it, count_answers_question), never of M1 or dev records. The check itself (rc5
against that constant, paired item CI) needs predictions from a GPU job (tools/v95/chain_v95_eval.sh t3 makes them) and
is decided ONLY by tools/v95/v95_gate.py m1-validity (and B7 by the gate's C1 decision), from the installed
constant_baseline.json. `score` reports the same numbers (same constants, the gate's seeds Random(5) for validity and
Random(4) for the paired difference, the same bootstrap) and decides nothing (fix round 2026-12-20: one rule decides).

  uv run python -m data_engine.msv.build_counting select [--json out.json]        # entries and reasons; reads no image
  uv run python -m data_engine.msv.build_counting build --out <scratch dir> [--workers 8] [--images-jsonl F ...]
  uv run python -m data_engine.msv.build_counting verify --build <scratch dir> [--frozen DIR ...] [--images-jsonl F ...]
  uv run python -m data_engine.msv.build_counting install --build <scratch dir> [--wait S]    # takes the root's lock
  uv run python -m data_engine.msv.build_counting accept --build <scratch dir> [--wait S]     # close --dry-run, leaks
  uv run python -m data_engine.msv.build_counting proof [--frozen DIR ...] [--images-jsonl F ...] [--wait S]
  uv run python -m data_engine.msv.build_counting score --preds <run_official preds.jsonl> [--vs <preds.jsonl>] \
      [--out report.json]                                       # CPU, after the GPU job; report only (the gate decides)

`verify` checks the stored item images of a build (what the reference filter and the scorers see) against the reference
sets (the same match msv_filter.py makes: install refuses unless it finds nothing, so the filter drops no group and the
closure changes no other file), the v9.4 training-candidate index and, with --frozen / --images-jsonl, every rendered
training image of a frozen SFT set (FREEZE_MANIFEST.json) or of a JSONL with 'images'. `install` copies the set into
<root>/counting_m1_v1 under the root's lock (eval.msv.root_lock), runs the reference filter (eval.msv.FILTER_TOOL) in
--check mode first and for real only when it drops nothing, and records the sha256 of every other item file and record
before and after. `accept` runs `eval.msv close --dry-run` (every filtered file 'unchanged') and `eval.msv leaks`, and
compares the sha256 of every pre-existing file with the install record. `proof` repeats the training-image check on the
installed filtered file (e.g. against sft/v95 once frozen) and appends it to manifest.json 'proof'. `score` reads the
installed set through eval.msv.read_items (its filtered file) and gives per-item exact-integer correctness, the constant
baseline and paired bootstrap CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

W = Path("/home/prachh/work/mmbu")
MSV_ROOT = Path("/home/prachh/work/mmbu/msv")     # written only by `install` / `proof` under eval.msv.root_lock
SET_NAME = "counting_m1_v1"
V94_FREEZE_DIR = W / "sft" / "v94"
# The v9.4 inputs are read from read-only copies saved on 2026-12-21, before the ext7 round rewrites the live
# v9/datasets_v9x.txt and v9/drops_v9x.json (docs/overhaul_addendum_newdata_2026-12-21.md NA-7 item 3). The freeze
# pinned them under their live paths (FREEZE_MANIFEST data.inputs_sha256), so v94_inputs() looks the pins up there.
V94_SAVED_DIR = W / "scratch" / "v96_prep" / "saved_v94"
V94_DATASETS = V94_SAVED_DIR / "datasets_v9x.txt"  # the 459 v9.4 entries (pinned by FREEZE_MANIFEST inputs_sha256)
V94_DROPS = V94_SAVED_DIR / "drops_v9x.json"       # the v9.4 drop list (pinned the same way)
V94_PIN_KEYS = {V94_DATASETS: W / "v9" / "datasets_v9x.txt", V94_DROPS: W / "v9" / "drops_v9x.json"}
# Content of the v9.4 training-candidate index: the raw hashes of every training candidate of the 459 entries of
# datasets_v9x.txt in plan v9x, the index the v9.4 MSV round (new_v9_ext6, manifest training_corpora_index: 3,336,935
# rows, 459 datasets) matched against (v9/trainsigns/signs_<key>_<rows>.npy).
V94_INDEX_KEY, V94_INDEX_ROWS = "abe3a87e5c4ce1e723a6", 3_336_935
PER_ENTRY = 15
PER_GROUP = 2
BUCKET_MAX = 10
SEED = "msv-counting-m1-v1"
POLYP_MIRROR = {"hyperkvasir": "its 1,000 polyp images are kvasir_seg's images: each polyp image is used once, through "
                               "kvasir_seg (plan sections 6 M1 and 7.2)"}
EXPECTED_NO_HOLDOUT = ("endovis2017_ris_binary", "lizard", "zn_tb_sputum_bacilli")     # plan section 6 M1
N_BOOT = 4000                                      # paired bootstrap draws (as the S3' decision of 2026-12-06)
VALIDITY_SEED, VS_SEED = 5, 4                      # tools/v95/v95_gate.py SEED["m1"] and SEED["b7"] (score reports only)
REPO = Path(__file__).resolve().parents[2]


# --- entries ----------------------------------------------------------------------------------------------------------
def counting_spec(entry: dict) -> dict | None:
    return next((t for t in entry.get("tasks") or [] if t.get("type") == "counting"), None)


def holdout_frac(entry: dict) -> float:
    """The largest holdout fraction any adapter part of the entry uses (adapter_args.holdout_frac, per-part overrides;
    default data_engine.adapters.core.DEFAULT_HOLDOUT_FRAC)."""
    from data_engine.adapters.core import DEFAULT_HOLDOUT_FRAC
    a = entry.get("adapter_args") or {}
    base = a.get("holdout_frac", DEFAULT_HOLDOUT_FRAC)
    return max(float(x) for x in [base] + [p.get("holdout_frac", base) for p in a.get("parts") or []])


def select_entries(entries: dict, ledger: dict, v94_rows: dict) -> tuple[list[str], dict]:
    """(entries to use, {entry: reason} for every other entry with a counting task)."""
    use, why = [], {}
    for i in sorted(entries):
        e = entries[i]
        if counting_spec(e) is None:
            continue
        status = (ledger.get(i) or {}).get("status") or "missing"
        if status != "approved":
            why[i] = f"ledger {status}"
        elif e.get("role", "train") != "train":
            why[i] = f"role {e.get('role')}"
        elif e.get("training_hold"):
            why[i] = f"training_hold since {(e['training_hold'] or {}).get('since')}"
        elif not v94_rows.get(i):
            why[i] = "no rows in the frozen v9.4 training data (sft/v94)"
        elif i in POLYP_MIRROR:
            why[i] = POLYP_MIRROR[i]
        elif holdout_frac(e) <= 0:
            why[i] = "holdout_frac 0: no holdout slice"
        else:
            use.append(i)
    return use, why


# --- records ----------------------------------------------------------------------------------------------------------
def named_label(rec: dict) -> str | None:
    """The native label a counting question about the record names: its most frequent box label, else its first most
    frequent label (the expression of data_engine.tasks.build.counting_objects)."""
    labs = rec.get("box_labels") or rec.get("labels") or []
    return Counter(labs).most_common(1)[0][0] if labs else None


def count_answers_question(entry: dict, rec: dict) -> bool:
    """True when the record's count is the number of the objects an item about it names: the registry counting task
    names its objects; or the record names its counted class (count_label) and that is the named label; or, without
    count_label, the count equals the named label's number of boxes, or the record has no boxes and one label."""
    if (counting_spec(entry) or {}).get("objects"):
        return True
    native = named_label(rec)
    if native is None:
        return False
    if rec.get("count_label") is not None:
        return native == rec["count_label"]
    boxes = rec.get("box_labels") or []
    if boxes:
        return int(rec["count"]) == Counter(boxes)[native]
    return len(set(rec.get("labels") or [])) == 1


def objects_of(entry: dict, rec: dict) -> str:
    """The counted objects as the training renderer names them (data_engine.render, counting branch)."""
    spec = counting_spec(entry) or {}
    if spec.get("objects"):
        return spec["objects"]
    from data_engine.tasks.build import counting_objects
    return counting_objects(entry, rec)[0]


def bucket(rec: dict) -> int:
    return min(int(rec["count"]), BUCKET_MAX)


def holdout_pool(entry: dict, recs: list[dict], stats: Counter) -> list[dict]:
    """The entry's counting candidates: holdout, msv_ok, eligible, count_answers_question (registry exclusions applied
    by the caller)."""
    from data_engine.build_shards import eligible
    hold = [r for r in recs if r["split"] == "holdout"]
    stats["holdout_records"] += len(hold)
    test = [r for r in hold if r.get("official_split") == "test"]
    stats["official_test_excluded"] += len(test)                   # adapters never yield them; refused if one did
    hold = [r for r in hold if r.get("official_split") != "test"]
    ok = [r for r in hold if r.get("msv_ok", True)]
    stats["msv_ok_excluded"] += len(hold) - len(ok)
    el = [r for r in ok if eligible(r, "counting")]
    stats["holdout_counting"] += len(el)
    valid = [r for r in el if count_answers_question(entry, r)]
    stats["count_mismatch_excluded"] += len(el) - len(valid)
    return valid


def training_pool(entry: dict, recs: list[dict], drop: dict | None, stats: Counter) -> list[dict]:
    """The entry's counting TRAINING records as the v9.4 build selected its records (build_shards.build_dataset: split
    train, official training split, registry exclusions, then the drop entry's whole groups and unreadable images,
    refused unless the record count is the count the dedup pass saw), counting-eligible and count_answers_question."""
    from data_engine.build_shards import apply_exclusions, eligible
    tr = [r for r in recs if r["split"] == "train" and r.get("official_split", "train") == "train"]
    tr = apply_exclusions(entry, tr, Counter())
    if drop is not None:
        if drop.get("candidate_variants") is not None:
            raise SystemExit(f"{entry['id']}: drop entry with candidate_variants; not a counting entry of v9.4")
        if len(tr) != drop["records"]:
            raise SystemExit(f"{entry['id']}: {len(tr)} training records, the v9.4 dedup pass saw {drop['records']}")
        bad, unread = set(drop["bad_groups"]), set(drop["unreadable_relpaths"])
        tr = [r for r in tr if r["group"] not in bad and r["relpath"] not in unread]
    el = [r for r in tr if eligible(r, "counting")]
    valid = [r for r in el if count_answers_question(entry, r)]
    stats["train_counting"] += len(el)
    stats["train_count_mismatch"] += len(el) - len(valid)
    return valid


def constant_answer(pool: list[dict]) -> dict | None:
    """The modal count of a training pool (ties: the smaller count)."""
    c = Counter(int(r["count"]) for r in pool)
    if not c:
        return None
    top = max(c.values())
    mode = min(k for k, v in c.items() if v == top)
    n = sum(c.values())
    return {"answer": str(mode), "train_records": n, "mode_records": top, "share": round(top / n, 4)}


def draft(pool: list[dict], rng: random.Random, per_entry: int = PER_ENTRY, per_group: int = PER_GROUP,
          cluster: dict | None = None, taken: set | None = None) -> list[dict]:
    """Round robin over count buckets (numeric order); each bucket gives its next record whose group has fewer than
    per_group picks and whose image cluster (cluster: image -> id) is not taken yet (taken is updated); at most
    per_entry picks. Records are sorted by relpath, then shuffled within their bucket."""
    by = defaultdict(list)
    for r in sorted(pool, key=lambda r: (r["relpath"], str(r["group"]))):
        by[bucket(r)].append(r)
    order = sorted(by)
    for b in order:
        rng.shuffle(by[b])
    taken = set() if taken is None else taken
    pos, used, out = Counter(), Counter(), []
    alive = [b for b in order if by[b]]
    while alive and len(out) < per_entry:
        gave = []
        for b in alive:
            if len(out) >= per_entry:
                break
            recs, i = by[b], pos[b]
            while i < len(recs) and (used[recs[i]["group"]] >= per_group
                                     or (cluster is not None and cluster[recs[i]["image"]] in taken)):
                i += 1
            if i < len(recs):
                r = recs[i]
                out.append(r)
                used[r["group"]] += 1
                if cluster is not None:
                    taken.add(cluster[r["image"]])
                pos[b] = i + 1
                gave.append(b)
            else:
                pos[b] = i
        alive = gave
    return out


def clusters(keys: list[str], hashes: list[tuple], owners: list[str], shas: list[str]) -> dict:
    """{key: cluster id}: byte copies (equal sha1) anywhere, and near-duplicate images (standard long-hash and near-exact
    rules of data_engine.decontam.index, so re-encodes and resizes) of DIFFERENT entries (owners), e.g. a frame two
    entries both hold. Near-duplicates inside one entry are distinct records and stay apart (the group cap limits them),
    so similar tiles of one entry never chain into one cluster. Cluster id = the smallest key in the cluster."""
    from data_engine.decontam.index import RefIndex
    if not keys:
        return {}
    parent = list(range(len(keys)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    first = {}
    for i, s in enumerate(shas):
        union(i, first.setdefault(s, i))
    idx = RefIndex.from_rows([("m1_self", k, "raw", h[1], h[2], h[3]) for k, h in zip(keys, hashes)])
    hits = idx.match(np.array([h[1] for h in hashes], np.uint64), np.array([h[2] for h in hashes], np.uint64),
                     np.stack([np.asarray(h[3], np.uint8) for h in hashes]))
    for i, row in enumerate(hits):
        for j in row:
            if owners[i] != owners[j]:
                union(i, j)
    root_key = {}
    for i, k in sorted(enumerate(keys), key=lambda x: x[1]):
        root_key.setdefault(find(i), k)
    return {k: root_key[find(i)] for i, k in enumerate(keys)}


# --- rendering --------------------------------------------------------------------------------------------------------
def _store(img, out_dir: Path, key: str, rng: random.Random) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{key}.jpg"
    img.convert("RGB").save(path, format="JPEG", quality=rng.randint(70, 95))
    return str(path)


def render_item(entry: dict, rec: dict, bank: dict, rng: random.Random, img_dir: Path) -> dict:
    """One counting item, stored as build_msv stores an ungrounded item (storage resize, JPEG, no overlay)."""
    from data_engine.harness_view import ViewConfig, storage_resize
    from data_engine.render import load_image
    ctx = entry["question"]["context"].rstrip(". ") + "."
    img, _ = storage_resize(load_image(rec["image"]), [], ViewConfig(native_prob=0.0), rng)
    key = hashlib.sha1(f"{entry['id']}|{rec['relpath']}|counting".encode()).hexdigest()[:16]
    objects = objects_of(entry, rec)
    q = rng.choice(bank["counting"]).format(context=ctx, objects=objects)
    return {"id": f"{entry['id']}-{key}", "dataset_id": entry["id"], "group": rec["group"], "msv_split": "id",
            "task": f"counting | {entry['id']}", "answer": str(int(rec["count"])), "synonyms": [], "options": [],
            "count_bucket": bucket(rec), "objects": objects, "question": q,
            "image": _store(img, img_dir, key, rng)}


# --- inputs -----------------------------------------------------------------------------------------------------------
def _sha256(p: Path) -> str | None:
    if not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def v94_inputs() -> dict:
    """The frozen v9.4 record: rows per dataset and the pinned inputs, refused unless the saved datasets_v9x.txt and
    drops_v9x.json are the files the freeze recorded (pins and the returned sha256 keyed by their live paths)."""
    man = json.loads((V94_FREEZE_DIR / "FREEZE_MANIFEST.json").read_text())
    pins = (man.get("data") or {}).get("inputs_sha256") or {}
    got = {}
    for p in (V94_DATASETS, V94_DROPS):
        key = str(V94_PIN_KEYS[p])
        got[key] = _sha256(p)
        if pins.get(key) != got[key]:
            raise SystemExit(f"{p}: sha256 {got[key]}, not the v9.4 freeze's {pins.get(key)} ({key}): nothing built")
    return {"freeze_manifest": str(V94_FREEZE_DIR / "FREEZE_MANIFEST.json"),
            "freeze_manifest_sha256": _sha256(V94_FREEZE_DIR / "FREEZE_MANIFEST.json"),
            "frozen_full_sha256": (man.get("verify") or {}).get("frozen_full.jsonl_sha256"), "rows": man.get("rows"),
            "rows_per_dataset": (man.get("data") or {}).get("rows_per_dataset") or {}, "inputs_sha256": got}


def v94_entries() -> list[str]:
    return sorted({x.strip() for x in V94_DATASETS.read_text().split() if x.strip()})


def v94_training_index():
    from data_engine.msv.build_proxy import candidate_index
    return candidate_index(v94_entries(), (V94_INDEX_KEY, V94_INDEX_ROWS), "v9.4")


def jsonl_images(path: Path) -> list[str]:
    out = set()
    with open(path) as f:
        for line in f:
            if line.strip():
                out.update(json.loads(line).get("images") or [])
    return sorted(out)


def images_index(path: Path, workers: int, cache_dir: Path):
    """RefIndex of the raw hashes of every image a JSONL names ('images'), e.g. the v9.5 counting extension's rows;
    hashes cached in cache_dir by the file's sha256."""
    from data_engine.decontam.index import RefIndex
    from data_engine.msv import build_proxy as bp
    sha = _sha256(path)
    paths = jsonl_images(path)
    cache = Path(cache_dir) / f"images_{Path(path).stem}_{sha[:16]}_{len(paths)}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if z["paths"].tolist() != paths:
                raise SystemExit(f"{cache}: other images than {path}")
            ok, ph, dh, lh = z["ok"], z["ph"], z["dh"], z["lh"]
    else:
        n = len(paths)
        ok, ph, dh = np.zeros(n, bool), np.zeros(n, np.uint64), np.zeros(n, np.uint64)
        lh = np.zeros((n, 128), np.uint8)
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) if workers > 1 and n > 64 else bp._Serial() as ex:
            for i, h in enumerate(ex.map(bp._raw_hash, paths, chunksize=256)):
                if h is not None:
                    ph[i], dh[i], lh[i], ok[i] = h[0], h[1], h[2], True
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, paths=np.array(paths), ok=ok, ph=ph, dh=dh, lh=lh)
        os.replace(tmp, cache)
    k = int(ok.sum())
    owner = np.array([Path(p).parent.name for p in paths])
    idx = RefIndex(ph[ok], dh[ok], lh[ok], np.full(k, "train_images"), owner[ok], np.full(k, "raw"))
    return idx, {"file": str(path), "sha256": sha, "images": len(paths), "unreadable": len(paths) - k,
                 "cache": str(cache)}


def training_indexes(frozen: list[Path], image_lists: list[Path], workers: int, cache_dir: Path) -> list:
    """[(name, RefIndex, info)]: the v9.4 training-candidate index, every rendered training image of each frozen SFT set
    (build_proxy.frozen_index) and every image of each JSONL."""
    from data_engine.msv.build_proxy import frozen_index
    out = [("v94_training", *v94_training_index())]
    for d in frozen:
        out.append((f"frozen_{Path(d).name}", *frozen_index(Path(d), cache_dir, workers)))
    for f in image_lists:
        out.append((f"images_{Path(f).stem}", *images_index(Path(f), workers, cache_dir)))
    return out


def closure_state(root: Path = MSV_ROOT):
    """(the MSV closure of the root, read-only; eval.msv.closure)."""
    from eval.msv import closure
    return closure(root)


# --- build ------------------------------------------------------------------------------------------------------------
def load_records(entry: dict, work: Path, stats: Counter) -> list[dict]:
    from data_engine.adapters.core import iter_dataset
    from data_engine.build_shards import apply_exclusions
    from data_engine.download import raw_dir
    recs = list(iter_dataset(entry, raw_dir(entry, W / "raw"), work, stats))
    return apply_exclusions(entry, recs, stats)


def _hash_cached(paths: list[str], work: Path, workers: int) -> dict:
    """{path: (sha1, hash tuple)} (build_proxy.hash_paths), cached in work/hashes.json."""
    from data_engine.msv.build_proxy import _dec, _enc, hash_paths
    f = work / "hashes.json"
    got = {p: (v[0], _dec(v[1])) for p, v in json.loads(f.read_text()).items()} if f.exists() else {}
    missing = [p for p in paths if p not in got]
    if missing:
        got.update(hash_paths(missing, workers))
        f.write_text(json.dumps({p: [v[0], _enc(v[1])] for p, v in got.items()}))
    return got


def index_key(image_lists: list[Path]) -> str:
    from data_engine.msv.build_proxy import REFS_DIR
    h = hashlib.sha1()
    for p in sorted(REFS_DIR.glob("*.npz")):
        st = p.stat()
        h.update(f"{p.name}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    h.update(f"v94\t{V94_INDEX_KEY}\t{V94_INDEX_ROWS}\n".encode())
    for f in image_lists:
        h.update(f"images\t{f}\t{_sha256(Path(f))}\n".encode())
    return h.hexdigest()


def counts(items: list[dict], entries: dict) -> dict:
    mod = lambda d: (entries[d].get("metadata") or {}).get("modality")            # noqa: E731
    n = len(items)
    p = sum(1 for i in items if i.get("constant_correct")) / n if n else 0.0
    return {"items": n, "entries": len({i["dataset_id"] for i in items}),
            "groups": len({(i["dataset_id"], str(i["group"])) for i in items}),
            "per_entry": dict(sorted(Counter(i["dataset_id"] for i in items).items())),
            "per_bucket": {str(b): c for b, c in sorted(Counter(i["count_bucket"] for i in items).items())},
            "per_entry_bucket": {d: {str(b): c for b, c in sorted(Counter(
                i["count_bucket"] for i in items if i["dataset_id"] == d).items())}
                for d in sorted({i["dataset_id"] for i in items})},
            "per_modality": dict(Counter(mod(i["dataset_id"]) for i in items).most_common()),
            "per_answer": {str(a): c for a, c in sorted(Counter(int(i["answer"]) for i in items).items())},
            "binomial_se_points_at_constant_accuracy": round(100 * (p * (1 - p) / n) ** 0.5, 3) if n else None}


def build(out: Path, workers: int, image_lists: list[Path] | None = None, datasets: list[str] | None = None,
          root: Path = MSV_ROOT) -> int:
    from data_engine.msv.build_msv import BANK
    from data_engine.msv.build_proxy import match_hits, reference_index
    from data_engine.registry.ledger import load_entries, load_ledger
    image_lists = [Path(f) for f in image_lists or []]
    t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%S%z")
    bank = yaml.safe_load(BANK.read_text())
    if bank.get("status") != "v1" or not bank.get("counting"):
        raise SystemExit(f"{BANK}: question bank v1 with a counting section needed (decision D3)")
    v94 = v94_inputs()
    entries, ledger = load_entries(), load_ledger()
    use, why = select_entries(entries, ledger, v94["rows_per_dataset"])
    no_hold = sorted(i for i, r in why.items() if r.startswith("holdout_frac 0"))
    if tuple(no_hold) != EXPECTED_NO_HOLDOUT:
        raise SystemExit(f"entries without a holdout slice {no_hold}, the plan names {list(EXPECTED_NO_HOLDOUT)}")
    if datasets:                                                  # tests and partial rebuilds only
        unknown = sorted(set(datasets) - set(use))
        if unknown:
            raise SystemExit(f"not selectable: {unknown} ({[why.get(d, '?') for d in unknown]})")
        use = [d for d in use if d in set(datasets)]
    lack = sorted(set(use) - set(v94_entries()))
    if lack:
        raise SystemExit(f"{lack}: not in {V94_DATASETS}, so not in the v9.4 training-candidate index")
    drops = json.loads(V94_DROPS.read_text())
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    cl = closure_state(root)
    pools, const, comp = {}, {}, {}
    for ds in use:                                                # 1. records, pools, constant baseline
        st = Counter()
        recs = load_records(entries[ds], work / "adapter" / ds, st)
        pools[ds] = holdout_pool(entries[ds], recs, st)
        const[ds] = constant_answer(training_pool(entries[ds], recs, drops.get(ds), st))
        if ds in cl.exposed:                                      # rows of it would be refused (eval.msv unfollowed)
            st["entry_excluded_unfollowed_link"] = len(pools[ds])
            pools[ds] = []
        before = len(pools[ds])
        pools[ds] = [r for r in pools[ds] if cl.sources.identity(ds, r["group"]) not in cl.dropped]
        st["closure_dropped_records"] = before - len(pools[ds])
        comp[ds] = st
        print(json.dumps({"stage": "records", "dataset": ds, "candidates": len(pools[ds]),
                          "constant": (const[ds] or {}).get("answer"), "s": round(time.time() - t0)}), flush=True)
    paths = sorted({r["image"] for ds in use for r in pools[ds]})
    hashed = _hash_cached(paths, work, workers)                   # 2. hashes of every candidate image
    key = index_key(image_lists)
    mfile = work / "matches.json"
    memo = json.loads(mfile.read_text()) if mfile.exists() else {}
    if memo and memo.get("key") != key:
        raise SystemExit(f"{work}: matches were made against other reference / training files; use a new --out")
    hits = memo.get("hits") or {}
    todo = sorted({hashed[p][0] for p in paths} - {None} - set(hits))
    info = memo.get("info") or {}
    if todo:                                                      # 3. match distinct contents
        ref_idx, ref_info = reference_index()
        trs = training_indexes([], image_lists, workers, work / "cache")
        info = {"reference_index": ref_info, **{f"{n}_index": i for n, _, i in trs}}
        by_sha = {}
        for p in paths:
            sha, h = hashed[p]
            if sha is not None:
                by_sha.setdefault(sha, h)
        for s in range(0, len(todo), 2048):
            part = todo[s:s + 2048]
            hs = [by_sha[k] for k in part]
            rh, ths = match_hits(ref_idx, hs), [match_hits(x, hs) for _, x, _ in trs]
            hits.update({k: [bool(rh[j])] + [bool(t[j]) for t in ths] for j, k in enumerate(part)})
            print(json.dumps({"stage": "match", "done": len(hits), "of": len(todo), "s": round(time.time() - t0)}),
                  flush=True)
        mfile.write_text(json.dumps({"key": key, "info": info, "names": ["reference"] + [n for n, _, _ in trs],
                                     "hits": hits}))
    names = (json.loads(mfile.read_text()) if mfile.exists() else {}).get("names") or ["reference", "v94_training"]
    clean = {}
    for ds in use:                                                # 4. whole groups dropped on any hit
        st, bad, ok = comp[ds], defaultdict(set), []
        for r in pools[ds]:
            sha = hashed[r["image"]][0]
            if sha is None:
                st["unreadable"] += 1
                continue
            ok.append(r)
            for name, hit in zip(names, hits[sha]):
                if hit:
                    st[f"{name}_hit_images"] += 1
                    bad[name].add(r["group"])
        groups = set().union(*bad.values()) if bad else set()
        for name in names:
            st[f"groups_dropped_{name}"] = len(bad.get(name, ()))
        clean[ds] = [r for r in ok if r["group"] not in groups]
        st["clean_records"] = len(clean[ds])
        if bad.get("reference"):                                  # for the coordinator: other sets' rows of the case
            st["reference_dropped_groups"] = sorted(map(str, bad["reference"]))
    owner = {r["image"]: ds for ds in use for r in clean[ds]}
    keys = sorted(owner)                                          # 5. one item per cluster of copies
    cluster = clusters(keys, [hashed[p][1] for p in keys], [owner[p] for p in keys], [hashed[p][0] for p in keys])
    members = defaultdict(list)
    for p in keys:
        members[cluster[p]].append(p)
    multi = {c: v for c, v in members.items() if len(v) > 1}
    cluster_info = {"images": len(keys), "clusters": len(members), "clusters_with_copies": len(multi),
                    "largest": max((len(v) for v in members.values()), default=0),
                    "cross_entry": sorted(sorted({owner[p] for p in v}) for v in multi.values()
                                          if len({owner[p] for p in v}) > 1)}
    taken, items = set(), []
    for ds in use:                                                # 6. selection and rendering
        e, st = entries[ds], comp[ds]
        st["clusters_shared"] = sum(1 for r in clean[ds] if cluster[r["image"]] != r["image"])
        picks = draft(clean[ds], random.Random(f"{SEED}:{ds}:select"), cluster=cluster, taken=taken)
        st["available_picks"] = len(draft(clean[ds], random.Random(f"{SEED}:{ds}:select"), per_entry=10 ** 9))
        rng = random.Random(f"{SEED}:{ds}:render")
        for r in picks:
            it = render_item(e, r, bank, rng, out / "images" / ds)
            c = (const[ds] or {}).get("answer")
            it.update(constant_answer=c, constant_correct=c is not None and c == it["answer"])
            items.append(it)
            st[f"bucket:{it['count_bucket']}"] += 1
        st["items"] = len(picks)
        print(json.dumps({"stage": "items", "dataset": ds, "items": len(picks), "clean": len(clean[ds]),
                          "s": round(time.time() - t0)}), flush=True)
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate item ids")
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    man = {"set": SET_NAME, "builder": "data_engine.msv.build_counting",
           "purpose": "counting slice M1 (docs/overhaul_plan_2026-12-19.md section 6 M1, decision D3): held-out counting "
                      "items of the counting-capable entries v9.4 trains, for bar B7 and its validity check; no model "
                      "scored",
           "use": {"pass1": str(root / SET_NAME / "items_f2.jsonl"),
                   "scorer": "eval.harness_replica.score (counting branch: parse_int(extracted answer) == int(answer)); "
                             "per item: data_engine.msv.build_counting score",
                   "scope": "rows are holdout records of entries v9.4 and v9.5 train: unseen images of seen sources"},
           "bank_status": bank.get("status"), "bank_sha256": _sha256(BANK),
           "rules": {"per_entry": PER_ENTRY, "per_group": PER_GROUP, "buckets": f"min(count, {BUCKET_MAX})",
                     "order": "round robin over count buckets in numeric order; records sorted by relpath, then shuffled "
                              "within a bucket", "seed": SEED, "split": "holdout only", "options": "none (open-ended)",
                     "count_answers_question": count_answers_question.__doc__,
                     "dedup": "whole group dropped on a reference or training-index hit; unreadable images dropped; one "
                              "item per near-duplicate cluster across entries",
                     "constant_baseline": "per entry the modal count (ties: smaller) of its counting training records "
                                          "(v9.4 selection and drop list, count_answers_question)"},
           "entries": use, "excluded": dict(sorted(why.items())), "v94": {k: v for k, v in v94.items()
                                                                         if k != "rows_per_dataset"},
           "index_key": key, **info, "copies": cluster_info,
           "composition": {d: dict(s) for d, s in comp.items()},
           "constant_baseline": {d: const[d] for d in use},
           "counts": counts(items, entries),
           "constant_baseline_accuracy": round(sum(i["constant_correct"] for i in items) / max(1, len(items)), 4),
           "non_ascii_questions": sum(1 for i in items if not i["question"].isascii()),
           "built": {"started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                     "seconds": round(time.time() - t0)}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"items": len(items), "entries": man["counts"]["entries"], "per_bucket": man["counts"]["per_bucket"],
                      "constant_baseline_accuracy": man["constant_baseline_accuracy"]}))
    print("M1-BUILD-DONE", flush=True)
    return 0


# --- verify, install, accept, proof -----------------------------------------------------------------------------------
def image_check(items: list[dict], workers: int, frozen: list[Path], image_lists: list[Path], cache_dir: Path) -> dict:
    """Stored item images against the reference sets (as msv_filter.py matches them) and the training indexes."""
    from data_engine.msv.build_proxy import hash_paths, match_hits, reference_index
    paths = sorted({i["image"] for i in items})
    hashed = hash_paths(paths, workers)
    ok = [p for p in paths if hashed[p][0] is not None]
    by_image = defaultdict(list)
    for i in items:
        by_image[i["image"]].append(i)
    rep = {"stored_images": len(paths), "unreadable": len(paths) - len(ok)}
    ref_idx, ref_info = reference_index()
    rf = {p for p, h in zip(ok, match_hits(ref_idx, [hashed[p][1] for p in ok])) if h}
    del ref_idx
    rep.update(reference_hits=len(rf), reference_hit_groups=sorted(
        {f"{i['dataset_id']}|{i['group']}" for p in rf for i in by_image[p]}), reference_files=ref_info["files"])
    hit_tr, per = set(), {}
    for name, idx, info in training_indexes(frozen, image_lists, workers, cache_dir):
        hit = {p for p, h in zip(ok, match_hits(idx, [hashed[p][1] for p in ok])) if h}
        del idx
        hit_tr |= hit
        per[name] = {"hits": len(hit), **info}
    rep.update(training_hits=len(hit_tr), training_indexes=per,
               training_hit_items=sorted(i["id"] for p in hit_tr for i in by_image[p]))
    rep["clean"] = not rep["unreadable"] and not rf and not hit_tr
    return rep


def verify(build_dir: Path, workers: int, frozen: list[Path], image_lists: list[Path], cache_dir: Path) -> int:
    items = [json.loads(x) for x in (build_dir / "items.jsonl").read_text().splitlines() if x.strip()]
    rep = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **image_check(items, workers, frozen, image_lists, cache_dir)}
    (build_dir / "verify.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("training_indexes", "reference_files")}))
    print("M1-VERIFY-OK" if rep["clean"] else "M1-VERIFY-FAILED", flush=True)
    return 0 if rep["clean"] else 1


def record_files(root: Path, skip: str | None = None) -> dict:
    """{path relative to the root: sha256} of every item file (*.jsonl) and record (*.json) under the MSV root, walked as
    eval.msv.item_files walks it (image folders, panel predictions and build work skipped); `skip`: a set directory
    left out."""
    from eval.msv import SKIP_DIRS
    r = Path(root)
    out = {}
    for d, dirs, files in os.walk(r):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not (Path(d) == r and x == skip))
        for f in sorted(files):
            if f.endswith((".jsonl", ".json")):
                p = Path(d) / f
                out[p.relative_to(r).as_posix()] = _sha256(p)
    return out


def _filter(files: list[Path], report: Path, check: bool) -> int:
    from data_engine.msv.build_proxy import REF_SIGNS_CACHE
    from eval.msv import FILTER_TOOL
    env = {**os.environ, "MMBU_REPO": str(REPO), "PYTHONDONTWRITEBYTECODE": "1",
           "MMBU_REF_SIGNS_CACHE": str(REF_SIGNS_CACHE)}
    cmd = [sys.executable, "-I", FILTER_TOOL, str(report), *(["--check"] if check else []), *map(str, files)]
    print("build_counting: " + " ".join(cmd), file=sys.stderr, flush=True)
    return subprocess.call(cmd, env=env, cwd=REPO)


def install(build_dir: Path, root: Path, wait: float) -> int:
    """Copy the build into <root>/<SET_NAME> and filter it, holding the root's lock throughout (module docstring)."""
    from eval.msv import root_lock
    ver = json.loads((build_dir / "verify.json").read_text())
    if not ver.get("clean"):
        raise SystemExit(f"{build_dir}/verify.json: not clean (reference or training hits, unreadable images)")
    man = json.loads((build_dir / "manifest.json").read_text())
    if man.get("set") != SET_NAME:
        raise SystemExit(f"{build_dir}: a build of {man.get('set')}, not {SET_NAME}")
    dest = root / SET_NAME
    with root_lock(root, wait) as lock:
        print(f"build_counting: holding {lock}", file=sys.stderr, flush=True)
        if dest.exists():
            raise SystemExit(f"{dest} exists: nothing written")
        before = record_files(root)
        old = os.umask(0o077)
        try:
            src_images, dst_images = str(build_dir / "images") + "/", str(dest / "images") + "/"
            shutil.copytree(build_dir / "images", dest / "images")
            rows = [json.loads(x) for x in (build_dir / "items.jsonl").read_text().splitlines() if x.strip()]
            for r in rows:
                if not r["image"].startswith(src_images):
                    raise SystemExit(f"items.jsonl: image outside the build: {r['image']}")
                r["image"] = dst_images + r["image"][len(src_images):]
                if not Path(r["image"]).is_file():
                    raise SystemExit(f"items.jsonl: missing {r['image']}")
            (dest / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            check_report = build_dir / "filter_check_report.json"
            code = _filter([dest / "items.jsonl"], check_report, check=True)
            rep = json.loads(check_report.read_text()) if check_report.is_file() else {}
            got = rep.get(str(dest / "items.jsonl")) or {}
            if code != 0 or got.get("dropped") != 0 or got.get("items") != len(rows):
                shutil.rmtree(dest)                               # never left installed: the closure would see drops
                print(f"M1-INSTALL-REFUSED filter check: {got or code}", flush=True)
                return 1
            report = build_dir / "filter_report.json"
            code = _filter([dest / "items.jsonl"], report, check=False)
            filtered = dest / "items_f2.jsonl"
            kept = [json.loads(x)["id"] for x in filtered.read_text().splitlines() if x.strip()] if filtered.is_file() \
                else []
            if code != 0 or kept != [r["id"] for r in rows]:
                shutil.rmtree(dest)
                print(f"M1-INSTALL-REFUSED filter run: exit {code}, kept {len(kept)} of {len(rows)}", flush=True)
                return 1
            shutil.copy2(report, dest / "filter_report.json")
            after = record_files(root, skip=SET_NAME)
            changed = sorted(k for k in before if before[k] != after.get(k))
            added = sorted(set(after) - set(before))
            const = {r["id"]: {"dataset_id": r["dataset_id"], "answer": r["answer"],
                               "constant_answer": r["constant_answer"], "constant_correct": r["constant_correct"]}
                     for r in rows}
            (dest / "constant_baseline.json").write_text(json.dumps(
                {"rule": man["rules"]["constant_baseline"], "per_entry": man["constant_baseline"],
                 "accuracy": man["constant_baseline_accuracy"], "items": const}, indent=1) + "\n")
            images = sorted((dest / "images").rglob("*.jpg"))
            man["verify"] = {k: v for k, v in ver.items() if not k.endswith("hit_items")}
            man["installed"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "from": str(build_dir), "root": str(root),
                                "files_sha256": {n: _sha256(dest / n) for n in ("items.jsonl", "items_f2.jsonl",
                                                                                "filter_report.json",
                                                                                "constant_baseline.json")},
                                "images": len(images), "images_sha256_digest": hashlib.sha256("".join(
                                    f"{p.relative_to(dest).as_posix()}\t{_sha256(p)}\n" for p in images).encode()
                                ).hexdigest(),
                                "other_files": len(before), "other_files_changed": changed,
                                "other_files_added": added}
            (dest / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
            (build_dir / "install_snapshot.json").write_text(json.dumps({"before": before, "after_other": after},
                                                                        indent=1) + "\n")
        finally:
            os.umask(old)
    good = not changed and not added
    print(json.dumps({"installed": str(dest), "items": len(rows), "other_files": len(before),
                      "other_files_changed": changed, "other_files_added": added}))
    print(f"M1-INSTALL-{'DONE' if good else 'OTHER-FILES-CHANGED'} {dest}", flush=True)
    return 0 if good else 1


def accept(build_dir: Path, root: Path, wait: float) -> int:
    """Plan M1 acceptance after install: every pre-existing MSV file byte-identical (sha256 against the install
    snapshot), `eval.msv close --dry-run` changes nothing anywhere, `eval.msv leaks` is ok; recorded in manifest.json."""
    from eval.msv import close, leaks, root_lock
    snap = json.loads((build_dir / "install_snapshot.json").read_text())
    now = record_files(root, skip=SET_NAME)
    changed = sorted(k for k in snap["before"] if snap["before"][k] != now.get(k))
    added = sorted(set(now) - set(snap["before"]))
    cd = close(root, dry_run=True, wait=wait)
    would = [f["file"] for f in cd["files"] if f["removed"] or f["removed_label_sets"] or f["raw_removed_label_sets"]]
    lk = leaks(root)
    mine = [f for f in lk["files"] if f["set"] == SET_NAME]
    rep = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "other_files": len(snap["before"]),
           "other_files_changed_since_install_snapshot": changed, "other_files_added": added,
           "close_dry_run": {"files": len(cd["files"]), "files_to_change": would, "dropped_groups": cd["dropped_groups"],
                             "rows_before": cd["rows_before"], "rows_after": cd["rows_after"]},
           "leaks": {"ok": lk["ok"], "leak_rows": lk["leak_rows"], "dropped_groups": lk["dropped_groups"],
                     "m1_files": mine, "unknown_datasets": lk["unknown_datasets"],
                     "inconsistent_pairs": lk["inconsistent_pairs"]},
           "shared_with_other_sets": None}
    from data_engine.msv.build_proxy import shared_with_sets
    from eval.msv import read_items
    items = read_items(root / SET_NAME / "items.jsonl", root)
    rep["shared_with_other_sets"] = shared_with_sets(root, SET_NAME, items, [])
    rep["ok"] = not changed and not added and not would and lk["ok"]
    with root_lock(root, wait):
        man_path = root / SET_NAME / "manifest.json"
        man = json.loads(man_path.read_text())
        man["acceptance"] = rep
        man_path.write_text(json.dumps(man, indent=1) + "\n")
    (build_dir / "acceptance.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "shared_with_other_sets"}, indent=1))
    print("M1-ACCEPT-OK" if rep["ok"] else "M1-ACCEPT-FAILED", flush=True)
    return 0 if rep["ok"] else 1


def proof(root: Path, wait: float, workers: int, frozen: list[Path], image_lists: list[Path], cache_dir: Path) -> int:
    """The installed filtered file's images against the v9.4 training candidates and the given frozen sets / image
    lists (e.g. sft/v95 or the v9.5 extension once they exist); appended to manifest.json 'proof'."""
    from eval.msv import read_items, root_lock
    dest = root / SET_NAME
    items = read_items(dest / "items.jsonl", root)
    sha = _sha256(dest / "items_f2.jsonl")
    rep = image_check(items, workers, frozen, image_lists, cache_dir)
    with root_lock(root, wait):
        if _sha256(dest / "items_f2.jsonl") != sha:
            raise SystemExit(f"{dest}: the filtered file changed during the check; run proof again")
        man = json.loads((dest / "manifest.json").read_text())
        man.setdefault("proof", []).append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "items_f2_sha256": sha,
                                            "frozen": [str(d) for d in frozen],
                                            "images_jsonl": [str(f) for f in image_lists], **rep})
        (dest / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("training_indexes", "reference_files")}))
    print("M1-PROOF-OK" if rep["clean"] else "M1-PROOF-FAILED", flush=True)
    return 0 if rep["clean"] else 1


# --- scoring (CPU; predictions come from a GPU job) -------------------------------------------------------------------
def item_correct(items: dict, preds: list[dict]) -> dict:
    """{item id: 0/1} by the exact-integer branch of eval.harness_replica.score (strict JSON for JSON containers); an
    item without a prediction counts 0 and is reported by the caller."""
    from eval.harness_replica.parsers import parse_int
    from eval.harness_replica.score import extract
    out = {i: 0 for i in items}
    for p in preds:
        if p["id"] not in items:
            continue
        ex = extract(p["raw"], p.get("container", "tags"), True)
        out[p["id"]] = int(parse_int(ex.answer) == int(items[p["id"]]["answer"]))
    return out


def paired_boot(d: list[float], n_boot: int = N_BOOT, seed: int = 0) -> list[float]:
    """95% percentile CI of the mean of paired differences: per draw n x rng.randrange(n) (random.Random(seed)), the
    bounds at int(0.025 n_boot) and int(0.975 n_boot) - 1 of the sorted means (proxy_score.boot)."""
    rng = random.Random(seed)
    n = len(d)
    m = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(m[int(0.025 * n_boot)], 5), round(m[int(0.975 * n_boot) - 1], 5)]


def score(preds_file: Path, vs: Path | None, root: Path, n_boot: int = N_BOOT) -> dict:
    """REPORT ONLY (decides nothing: tools/v95/v95_gate.py m1-validity and its C1 decision's B7 decide). Per-item
    exact-integer correctness of a run on the installed M1 filtered file; the validity numbers (the run against each
    entry's constant answer from constant_baseline.json: paired bootstrap CI of the difference, Random(5) as the gate),
    and with `vs` the paired difference run - vs (B7 reads C1 - rc5; Random(4) as the gate). A missing prediction counts
    0 here and is reported ('missing', 'complete'); the gate refuses such predictions."""
    from eval.msv import read_items
    items = {r["id"]: r for r in read_items(root / SET_NAME / "items.jsonl", root)}
    const = json.loads((root / SET_NAME / "constant_baseline.json").read_text())["items"]

    def load(f):
        rows = [json.loads(x) for x in open(f) if x.strip()]
        return rows, {"rows": len(rows), "missing": len(set(items) - {r["id"] for r in rows}),
                      "not_in_items": sum(1 for r in rows if r["id"] not in items),
                      "truncated": sum(1 for r in rows if r.get("truncated"))}
    order = sorted(items)
    rows, meta = load(preds_file)
    a = item_correct(items, rows)
    c = {i: int(bool(const[i]["constant_correct"])) for i in order}
    d = [a[i] - c[i] for i in order]
    rep = {"set": SET_NAME, "items": len(order), "preds": str(preds_file), **meta,
           "accuracy": round(sum(a.values()) / len(order), 5),
           "constant_accuracy": round(sum(c.values()) / len(order), 5),
           "decides": "nothing (report only): tools/v95/v95_gate.py m1-validity and B7 decide",
           "complete": meta["missing"] == 0,
           "validity": {"diff": round(sum(d) / len(d), 5), "ci95": paired_boot(d, n_boot, VALIDITY_SEED),
                        "boot": n_boot, "seed": VALIDITY_SEED},
           "per_entry": {ds: {"n": sum(1 for i in order if items[i]["dataset_id"] == ds),
                              "accuracy": round(sum(a[i] for i in order if items[i]["dataset_id"] == ds)
                                                / sum(1 for i in order if items[i]["dataset_id"] == ds), 4)}
                         for ds in sorted({items[i]["dataset_id"] for i in order})}}
    rep["validity"]["pass_report_only"] = rep["validity"]["ci95"][0] > 0
    if vs is not None:
        vrows, vmeta = load(vs)
        b = item_correct(items, vrows)
        dv = [a[i] - b[i] for i in order]
        rep["vs"] = {"preds": str(vs), **vmeta, "accuracy": round(sum(b.values()) / len(order), 5),
                     "complete": vmeta["missing"] == 0, "diff": round(sum(dv) / len(dv), 5),
                     "ci95": paired_boot(dv, n_boot, VS_SEED), "boot": n_boot, "seed": VS_SEED}
    return rep


# --- CLI --------------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    from data_engine.msv.build_proxy import FROZEN_CACHE, no_hugepage_madvise
    no_hugepage_madvise()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--json", type=Path)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--datasets", nargs="*")
    v = sub.add_parser("verify")
    v.add_argument("--build", type=Path, required=True)
    v.add_argument("--workers", type=int, default=8)
    i = sub.add_parser("install")
    i.add_argument("--build", type=Path, required=True)
    a_ = sub.add_parser("accept")
    a_.add_argument("--build", type=Path, required=True)
    pr = sub.add_parser("proof")
    pr.add_argument("--workers", type=int, default=16)
    sc = sub.add_parser("score")
    sc.add_argument("--preds", type=Path, required=True)
    sc.add_argument("--vs", type=Path, default=None)
    sc.add_argument("--out", type=Path, default=None)
    for p in (b, v, pr):
        p.add_argument("--images-jsonl", type=Path, action="append", default=[],
                       help="a training JSONL ('images'), e.g. the v9.5 counting extension's ext.jsonl")
    for p in (v, pr):
        p.add_argument("--frozen", type=Path, action="append", default=[],
                       help="a frozen SFT directory (FREEZE_MANIFEST.json), e.g. /home/prachh/work/mmbu/sft/v94")
        p.add_argument("--cache-dir", type=Path, default=FROZEN_CACHE)
    for p in (i, a_, pr):
        p.add_argument("--wait", type=float, default=600)
    for p in (b, i, a_, pr, sc):
        p.add_argument("--root", type=Path, default=MSV_ROOT)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        from data_engine.registry.ledger import load_entries, load_ledger
        use, why = select_entries(load_entries(), load_ledger(), v94_inputs()["rows_per_dataset"])
        if a.json:
            a.json.write_text(json.dumps({"use": use, "excluded": why}, indent=1) + "\n")
        print("\n".join([f"USE {d}" for d in use] + [f"NOT {d}: {r}" for d, r in sorted(why.items())]))
        print(f"{len(use)} entries selected, {len(why)} other entries with a counting task")
        return 0
    if a.cmd == "build":
        return build(a.out, a.workers, a.images_jsonl, a.datasets, a.root)
    if a.cmd == "verify":
        return verify(a.build, a.workers, a.frozen, a.images_jsonl, a.cache_dir)
    if a.cmd == "install":
        return install(a.build, a.root, a.wait)
    if a.cmd == "accept":
        return accept(a.build, a.root, a.wait)
    if a.cmd == "proof":
        return proof(a.root, a.wait, a.workers, a.frozen, a.images_jsonl, a.cache_dir)
    rep = score(a.preds, a.vs, a.root)
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    import multiprocessing as _mp
    _mp.set_start_method("forkserver", force=True)
    raise SystemExit(main())
