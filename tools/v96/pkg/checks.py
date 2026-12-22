"""CPU checks of an N2/N3 package (tools/v96/INTERFACES.md section 8, step 6_checks). They print counts, names and
booleans only: no reply, no dev text and no accuracy. Exit 0 = pass. Adapted from scratch/rc6_t3/rc6_t3_checks.sh,
reply_scan_t3.py and dev_md_check_t3.py, and scratch/xp_t3/chain's copies of them.

  checks.py replies --work W        grader-directed strings (docs/compliance.md section 7), think tags and code fences
                                    stop; truncated replies and replies that are not one JSON object are warnings
  checks.py devrule --new S --prev S --package P     dev_summary.py aggregates: the previous package's rule and snapshot,
                                    3 examples, made on this package's weights
  checks.py devmd --package P --work W    MMBU_EVAL.md renders dev_examples.json exactly
  checks.py files --package P --previous Q --track 2|3 [--trim T --prev-trim T0]    same file set and yaml; only the
                                    texts and weights differ (and the vocabulary files, if the kept token set changed)
  checks.py params --count J --previous-params N --track 2|3 [--trim T --prev-trim T0]     P as expected
  checks.py private --package P     no e-mail address, local path, token, private repo or placeholder in the text files
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

TEXTS = {"README.md", "TRAINING_DATA.md", "MMBU_EVAL.md"}
VOCAB = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"}
GRADER = [("[RESULT]", re.compile(re.escape("[RESULT]"))), ("TRUE ANSWER", re.compile("TRUE ANSWER")),
          ("label set", re.compile("label set", re.I)), ("judge", re.compile(r"judge", re.I)),
          ("Rationale: at line start", re.compile(r"(?m)^\s*Rationale:"))]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def one_object(text: str) -> bool:
    s = text.strip()
    try:
        return isinstance(json.JSONDecoder().raw_decode(s)[0], dict) and json.JSONDecoder().raw_decode(s)[1] == len(s)
    except ValueError:
        return False


def replies(a) -> bool:
    w, stops, warns = Path(a.work), 0, 0
    src = {f"{d.name}/{f}": [json.loads(x) for x in open(d / f)] for d in sorted(w.glob("dryrun_*"))
           for f in ("preds_p1.jsonl", "preds_p2.jsonl", "preds_seq_p1.jsonl", "preds_seq_p2.jsonl")}
    if (w / "identity").is_dir():
        src |= {f"identity/{f}": [json.loads(x) for x in open(w / "identity" / f)] for f in ("repo.jsonl", "export.jsonl")}
    li = json.loads((w / "large_images" / "large_images.json").read_text())
    src["large_images"] = [{"raw": s["reply"]} for s in li["single"]]
    for name, rows in src.items():
        t = [r["raw"] for r in rows]
        bad = {"think_tags": sum("<think>" in x or "</think>" in x for x in t), "code_fences": sum("```" in x for x in t),
               **{f"grader:{k}": sum(bool(rx.search(x)) for x in t) for k, rx in GRADER}}
        warn = {"truncated": sum(bool(r.get("truncated")) or r.get("finish_reason", "stop") != "stop" for r in rows),
                "not_one_json_object": sum(not one_object(x) for x in t)}
        if not t:
            bad["empty_file"] = 1
        stops, warns = stops + sum(bad.values()), warns + sum(warn.values())
        print(json.dumps({name: {"replies": len(t), **bad, **warn}}))
    if warns:
        print(f"REPLY-SCAN WARNING: {warns} truncated or not one JSON object")
    print("REPLY-SCAN", "OK" if not stops else f"FOUND {stops}")
    return not stops


def devrule(a) -> bool:
    from package.submission import weights_sha256
    n, p = json.loads(Path(a.new).read_text()), json.loads(Path(a.prev).read_text())
    res = {"same_rule": n["rule_sha256"] == p["rule_sha256"], "same_snapshot": n["dev_snapshot"] == p["dev_snapshot"],
           "three_examples": len(n["examples"]) == 3,
           "weights_equal_package": n["weights_sha256"] == weights_sha256(Path(a.package))}
    print(json.dumps(res))
    return all(res.values())


def devmd(a) -> bool:
    from package.submission import exact_note, reply_json, weights_sha256
    md, d = (Path(a.package) / "MMBU_EVAL.md").read_text(), json.loads((Path(a.work) / "dev_examples.json").read_text())
    sec = md[md.index("## Dev-set examples with exact expected outputs"):]
    fence = re.compile(r"^(`{3,})(json)?\n(.*?)\n\1$", re.DOTALL | re.MULTILINE)
    heads = list(re.finditer(r"^### Example (\d): (.+?), dev item `(.+?)`$", sec, re.MULTILINE))
    ends = [h.start() for h in heads[1:]] + [len(sec)]
    ok = len(heads) == len(d["examples"]) == 3
    for h, end, e in zip(heads, ends, d["examples"]):
        b = [m.group(3) for m in fence.finditer(sec[h.end():end])]
        want = []
        for p in ("pass1", "pass2"):
            r = e[p]["reply"]
            want += [("messages", e[p]["messages"]), ("reply", r)] + ([("json", reply_json(r))] if exact_note(r) else [])
        good = [len(b) == len(want), h.group(2) == e["task_type"], h.group(3) == e["dev_item_id"],
                hashlib.sha256((d["selection"]["order_salt"] + e["dev_item_id"]).encode()).hexdigest() == e["order_key"],
                f"- Image: `{e['image_file_name']}`" in sec,
                all(e[p]["finish_reason"] == "stop" for p in ("pass1", "pass2")),
                all(f"reply ({e[p]['n_tokens']:,} generated tokens)" in sec for p in ("pass1", "pass2"))]
        good += [json.loads(x) == v if k == "messages" else x in (v, reply_json(v)) if k == "reply" else x == v
                 for x, (k, v) in zip(b, want)]
        print(f"example {h.group(1)}: {sum(good)}/{len(good)} render checks ok")
        ok &= all(good)
    w = weights_sha256(Path(a.package))
    ok &= bool(w) and d["weights_sha256"] == w and all(x in sec for x in w.values()) and d["dev_snapshot"]["commit"] in sec
    print("DEV-MD-CHECK", "OK" if ok else "FAILED")
    return ok


def keep(trim: str) -> list[int]:
    return json.loads((Path(trim) / "vocab_remap.json").read_text())["keep"]


def files(a) -> bool:
    new, old = ({p.name: sha256(p) for p in Path(d).iterdir()} for d in (a.package, a.previous))
    differ = {n for n in set(new) & set(old) if new[n] != old[n]}
    allowed = TEXTS | {n for n in new if n.endswith(".safetensors")}
    if a.trim and keep(a.trim) != keep(a.prev_trim):
        allowed |= VOCAB
    res = {"only_new": sorted(set(new) - set(old)), "only_previous": sorted(set(old) - set(new)), "differ": sorted(differ),
           "not_allowed": sorted(differ - allowed), "weights_unchanged": sorted(n for n in new if n.endswith(".safetensors")
                                                                             and new[n] == old.get(n))}
    print(json.dumps(res))
    single = "model.safetensors" in new                     # shards of the 9B that hold no trained tensor may be equal
    return not (res["only_new"] or res["only_previous"] or res["not_allowed"]) and "mmbu_eval.yaml" not in differ and \
        any(n.endswith(".safetensors") for n in differ) and not (single and res["weights_unchanged"])


def params(a) -> bool:
    total, want = json.loads(Path(a.count).read_text())["total"], a.previous_params
    if a.trim:
        want += row_params(a) * (len(keep(a.trim)) - len(keep(a.prev_trim)))
    print(json.dumps({"P": total, "expected": want, "below_4e9": total < 4_000_000_000}))
    return total == want and (a.track == 2 or total < 4_000_000_000)


def row_params(a) -> int:
    """Parameters per vocabulary row, from the trim's own report (removed / removed rows)."""
    r = json.loads((Path(a.trim) / "trim_report.json").read_text())
    s, t = r["proofs"]["params"]["source"]["total"], r["proofs"]["params"]["trimmed"]["total"]
    row, rest = divmod(s - t, r["source_rows"] - r["kept"])
    if rest:
        sys.exit("trim_report.json: the removed parameters are not a whole number per vocabulary row")
    return row


def private(a) -> bool:
    mail = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    priv = re.compile(r"/home/|/work/mmbu|jvv7|hf_[A-Za-z0-9]{20,}|prachh|claude-me|quarantine|ltu\.se")
    ok = True
    for p in sorted(Path(a.package).iterdir()):
        if p.name in TEXTS | {"mmbu_eval.yaml"} or (p.suffix == ".json" and p.name in
                                                   VOCAB - {"tokenizer.json", "vocab.json"} | {"preprocessor_config.json",
                                                                                               "video_preprocessor_config.json"}):
            for n, line in enumerate(p.read_text().splitlines(), 1):
                hit = [k for k, rx in (("e-mail", mail), ("private reference", priv)) if rx.search(line)
                       and (k != "e-mail" or p.name in TEXTS | {"mmbu_eval.yaml"})]
                if p.name == "MMBU_EVAL.md" and "TODO" in line:
                    hit.append("TODO")
                if hit:
                    ok = False
                    print(f"{p.name}:{n}: {', '.join(hit)}")
    print("PRIVATE-SCAN", "OK" if ok else "FOUND")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("replies", "devrule", "devmd", "files", "params", "private"))
    for k in ("work", "new", "prev", "package", "previous", "trim", "prev-trim", "count"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--previous-params", type=int)
    ap.add_argument("--track", type=int, choices=(2, 3))
    a = ap.parse_args(argv)
    return 0 if globals()[a.cmd](a) else 1


if __name__ == "__main__":
    sys.exit(main())
