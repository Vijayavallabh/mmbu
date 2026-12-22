"""The NA-9 disclosures of an N2/N3 package (docs/overhaul_addendum_newdata_2026-12-21.md, NA-9). Run from ND, whose
ledger, inventory and registry it reads.

  disclosures.py facts --cand n2|n3 --meta <v96a full.meta.jsonl> --old-meta <v94 full.meta.jsonl> --verified
      <V96A_VERIFIED.json> --shards <v9/shards> --export <shipped export> --out <facts.json> --text <form_numbers.md>
  disclosures.py apply --facts <facts.json> --package <dir>      after every (re-)render of the texts, before validate

facts counts everything mechanically: rows, dataset entries, sources, the overlap clause and the metadata rows come from
the card's own code (package/model_card.py); the new entries are the ids of v9.6a that v9.4 lacks, and must equal
ready_ids. It writes the filled sentences for Texts A, B and C to --text, for the independent verifier and the user;
nothing is sent anywhere. For both candidates these include the card's sentence on images that other datasets use for
evaluation (NU16 (a), and the user's "disclose ISIC 2017" of 2026-12-22, AMENDMENTS.md A9) and the change of Text C item (1)
from three to several runs (docs/overhaul_plan_2026-12-19.md section 9).
apply adds what the card code cannot say: the new entries by name, with licence, split statement, rows and, for an entry
with a training_exclude list, what the list left out and why. That text comes from RULES: a rule recognises the registry's
reason by its wording and checks every number it states against the ids file. A reason that no rule knows stops, and so
does a number that differs. Exit 0, or 1 with the reason."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

LISTS = "data_engine/fetch_lists"
WORDS = {4: "four", 5: "five", 6: "six", 7: "seven"}
MARK = "Added in the last training-data round:"
HEAD = "## Entries added in the last training-data round"


def count(n: int, one: str, many: str) -> str:
    return f"{n:,} {one if n == 1 else many}"


def text_c(k: int) -> str:
    """Text C's sentence on k new public datasets (sources). With k = 1 other new entries may come from known sources, so the
    held-out items are then those of the new data, not of the one dataset."""
    return (f"For the final models we also added {count(k, 'public dataset', 'public datasets')} of image types in which aggregate "
            "dev scores and dev item counts per modality and medical domain, together with our own training mix, showed the "
            "largest coverage gaps; the dev score changes that followed two earlier additions informed how large each new "
            "dataset could be. The amounts came from our own caps, not from dev shares, and we checked the change on our own "
            f"validation sets, including held-out items of the new {'data' if k == 1 else 'datasets'}.")


def plain(m, doc: dict, n: int) -> tuple[int, str]:
    return n, (f"{count(n, 'training id', 'training ids')} left out because an earlier version of the release used "
               f"{'it' if n == 1 else 'them'} for validation or test")


def derm12345(m, doc: dict, n: int) -> tuple[int, str]:
    same = [n, doc["n_v21_train"], doc["n_v21_train"] - doc["n_in_both"], doc["n_in_both"]]
    if [int(x.replace(",", "")) for x in (m[1], m[2], m[1], m[3])] != same:
        raise ValueError(f"the reason's numbers {m.groups()} are not the ids file's {same}")
    return n, (f"{count(n, 'training id', 'training ids')} left out because {'it is not a training id' if n == 1 else 'they are not training ids'} "
               "of version 1.0 of the release and may be test images there")


def kromp(m, doc: dict, n: int) -> tuple[int, str]:
    why, c = list(doc["reasons"].values()), doc["counts"]
    copies = sum(x == "byte copy (CRC-32 and size) of an earlier-version image outside its training list" for x in why)
    twice = sum(x == "listed more than once in the current training CSV (ambiguous grades)" for x in why)
    if sorted(doc["reasons"]) != sorted(doc["ids"]) or not copies or not twice or copies + twice != n or int(m[1]) != n or \
            (c["excluded"], c["excluded_byte_copy_of_earlier_eval_image"], c["excluded_repeated_in_current_csv"]) != (n, copies, twice):
        raise ValueError(f"its {n} ids are not {copies} byte copies and {twice} listed twice")
    return copies, (f"{n:,} training images left out: {copies:,} because {'it is a copy' if copies == 1 else 'they are copies'} of images that "
                    f"an earlier version of the release holds outside its training list, {twice:,} because the training list "
                    f"names {'it' if twice == 1 else 'them'} twice with different grades")


def milk10k(m, doc: dict, n: int) -> tuple[int, str]:
    left, lesions, images, evals, train, bench = (int(x.replace(",", "")) for x in m.groups())
    if (left, lesions, images, evals + train + bench) != (n, doc["n_lesions"], 2 * n, n) or doc["n_images"] != 2 * lesions or bench:
        raise ValueError(f"the reason's numbers {m.groups()} do not fit the ids file ({n} of {doc['n_lesions']} lesions)")
    return 0, (f"{n:,} of {lesions:,} training lesions left out, with both their images, because the ISIC Archive also holds "
               f"public images of the lesion outside MILK10k ({evals:,} of them in a validation or test collection of an ISIC "
               "challenge of 2016 to 2020)")


def uaal(m, doc: dict, n: int) -> tuple[int, str]:
    c, k = doc["counts"], int(m[1].replace(",", ""))
    if n or k != c["current_training_ids"] or any(c[x] for x in ("not_training_in_v1", "not_training_in_v3", "excluded")):
        raise ValueError(f"the list is not empty, or the reason's {k} is not the ids file's {c['current_training_ids']}")
    return 0, (f"the exclusion list is empty: all {k:,} training images of the release are also training images of its "
               "versions 1 and 3")


# The wordings of training_exclude reasons that we can state, each with the number of ids that an earlier version of the
# release holds outside its training list, and the text. A rule must match the whole statement it relies on.
RULES = (
    (re.compile(r"an earlier version of the release used them for validation or test"), plain),
    (re.compile(r"(\d+) of the ([\d,]+) version-2\.1 training ids are not training ids of version 1\.0 \(.*\): possibly "
                r"version-1\.0 test images\. ([\d,]+) ids are in both; none of them changed patient\."), derm12345),
    (re.compile(r"NA-10 \(\S+\): version-3 training images that are not training images of figshare versions 1 and 2 \(an earlier "
                r"version's test images, or images new in version 3\), or byte copies \(CRC-32, size\) of an earlier image outside "
                r"its training list or of a version-3 image outside the version-3 training list \(a test image\), or listed twice "
                r"with different grades in the version-3 training CSV; never fetched \(not on kromp_blastocyst_members\.json\) "
                r"\((\d+) ids\)"), kromp),
    (re.compile(r"READY item 17, .*: the (\d+) of ([\d,]+) training lesions whose ISIC lesion id has public images outside MILK10k "
                r"\(collection 425\) on the ISIC Archive API \(2026-12-22\), excluded with both their images \(([\d,]+)\)\. (\d+) of "
                r"them have images in an ISIC 2016-2020 challenge test or validation collection \([\d, ]+\), (\d+) in a training "
                r"collection \([\d, ]+\), (\d+) in the MILK10k Benchmark \(424\)\. The released tables have no column naming an "
                r"earlier ISIC image or lesion\."), milk10k),
    (re.compile(r"NA-10 \(.*\): current training images that are not training images of the earlier versions v1 and v3, which may "
                r"be validation images there\. Compared 2026-12-22 by file name and frame size: all ([\d,]+) are training images "
                r"of v1 \([\d,]+ training images\) and of v3 \([\d,]+\), so the list is empty \(0 excluded\)\."), uaal))


def left_out(entry: dict, manifest: dict) -> tuple[int, str]:
    """(training ids that an earlier version of the release used for validation or test, or probably did; what the entry's
    training_exclude list left out and why). (0, '') without a list."""
    from package.model_card import exclusion_applied
    te = entry.get("training_exclude")
    if not te:
        return 0, ""
    if not exclusion_applied(entry, manifest):
        sys.exit(f"{entry['id']}: the shard build did not apply its training_exclude list")
    reason = " ".join(str(te.get("reason", "")).split())
    hits = [(m, say) for rx, say in RULES if (m := rx.fullmatch(reason))]
    if len(hits) != 1:
        sys.exit(f"{entry['id']}: no rule knows the wording of its training_exclude reason, so what the list left out cannot "
                 f"be stated: {reason[:200]!r}")
    doc = json.loads((Path(LISTS) / Path(te["ids_file"]).name).read_text())
    (m, say), n = hits[0], len(set(doc["ids"]))
    if not n and say is not uaal:
        sys.exit(f"{entry['id']}: its reason speaks of ids left out, but the list is empty")
    try:
        return say(m, doc, n)
    except (KeyError, ValueError) as e:
        sys.exit(f"{entry['id']}: its training_exclude reason and ids file do not agree: {e}")


def soup_ingredients(export: Path) -> list[str]:
    r = json.loads((export / "soup_report.json").read_text())
    runs = [i["export"] for i in r["ingredients"]]
    if r.get("verify_ok") is not True or len(set(runs)) != len(runs) or len(runs) not in WORDS:
        sys.exit(f"{export}/soup_report.json: not a verified soup of 4 to 7 different runs")
    return runs


def facts(a) -> None:
    from package import model_card as M
    rows, old = M.dataset_rows([a.meta]), M.dataset_rows([a.old_meta])
    new, gone = sorted(set(rows) - set(old)), sorted(set(old) - set(rows))
    ver = json.loads(a.verified.read_text())
    if gone or not new:
        sys.exit(f"entries of v9.4 missing from v9.6a: {gone}; new entries: {new}")
    if sorted(ver["ready_ids"]) != new:
        sys.exit(f"the new entries {new} are not V96A_VERIFIED.json's ready_ids {sorted(ver['ready_ids'])}")
    n_rows, n_new = sum(rows.values()), sum(rows[d] for d in new)
    if (n_rows, n_new) != (ver["rows"], ver["new_rows"]):
        sys.exit(f"{n_rows} rows ({n_new} new) are not V96A_VERIFIED.json's {ver['rows']} ({ver['new_rows']} new)")
    manifests, reg = M.shard_manifests(a.shards), M.load_registry(rows)
    disc = M.disclosure(rows, registry=reg, shards=manifests)
    by_id = {r["dataset_id"]: r for r in disc["datasets"]}
    inv = {r["dataset_id"]: r for r in csv.DictReader(open(M.DEFAULT_INVENTORY, newline=""))}
    entries = []
    for d in new:
        r = by_id[d]
        if inv[d].get("split_used_for_training") != r["split"]:
            sys.exit(f"{d}: the inventory's split statement is not the card's: regenerate docs/training_data_inventory.*")
        n_earlier, why = left_out(reg[d], manifests[d])
        entries.append({"id": d, "name": r["name"], "licence": r["licence"], "tier": r["tier"], "split": r["split"],
                        "source": r["source"], "rows": rows[d], "excluded_earlier_version": n_earlier, "left_out": why})
    known = {M._source_key(r["source"]) for r in disc["datasets"] if r["dataset_id"] in old}
    k = len({M._source_key(e["source"]) for e in entries} - known)
    ov, soup = disc["mmbu_overlap"], soup_ingredients(a.export) if a.cand == "n3" else []
    res = {"cand": a.cand, "rows": n_rows, "entries": disc["n_datasets"], "sources": disc["n_sources"], "new_rows": n_new,
           "new_sources": k, "new_entries": entries, "metadata_rows": M.task_rows([a.meta]).get("metadata", 0),
           "outside_official": len(disc["outside"]), "inseparable": len(disc["inseparable"]),
           "overlap": ov and {"n": ov["n"], "clause": M.overlap_clause(ov)}, "soup_ingredients": soup,
           "cross_use": M.cross_use_sentence(disc)}
    if k < 1:
        sys.exit("no new source: Text C's sentence would be wrong")
    if not all(x in res["cross_use"] for x in ("ISIC 2017", "ISIC 2016", "Cholec80")):
        sys.exit("the card's sentence on images that other datasets use for evaluation lacks ISIC 2016, ISIC 2017 or Cholec80")
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    sents = [f"fine-tuning on {n_rows:,} examples rendered from the labels and documentation of {M.entries_phrase(disc)}",
             f"{res['outside_official']} datasets also contribute labelled images that their published split does not list; "
             f"the released training data of {res['inseparable']} entries includes evaluation images",
             f"the {res['metadata_rows']:,} image-metadata examples"]
    if ov:
        sents.append(f"Known overlap with MMBU: by our own mapping, {ov['n']} of the {disc['n_datasets']} entries are or may "
                     f"be MMBU source datasets{M.overlap_clause(ov)}; we can send the per-entry mapping.")
    if a.cand == "n3":
        sents.append(f"The submitted weights are a uniform average of {WORDS[len(soup)]} such fine-tuning runs that differ "
                     "only in seed and data order; unused vocabulary rows were then removed.")
    else:
        sents.append("supervised fine-tuning of only the language model's MLP gate and up projections (every other weight "
                     "is the base model's, unchanged)")
    sents += [res["cross_use"], M.own_split_sentence(disc, M.DATA_LIST_NAME)]
    a.text.write_text(f"Numbers for Text {'B' if a.cand == 'n2' else 'A'} (docs/final_form_draft.md), filled in "
                      "mechanically; to be checked by an independent verifier and confirmed by the user at designation.\n\n"
                      + "".join(f"- {s}\n" for s in sents) + "\nText C item (1): 'averaging "
                      "three runs' becomes 'averaging several runs' (both forms: Text C stays identical).\n\nText C item (1), after 'to find weak areas, which we then "
                      "investigated and tested on our own validation sets':\n\n> " + text_c(k) + "\n")
    print(json.dumps({x: res[x] for x in ("rows", "entries", "sources", "new_rows", "new_sources")}
                     | {"new_entries": len(entries), "excluded": sum(e["excluded_earlier_version"] for e in entries)}))


def phrase(e: dict) -> str:
    return f"{e['licence']}; {e['split']}; {count(e['rows'], 'training example', 'training examples')}" + (
        f"; {e['left_out']}" if e["left_out"] else "")


def apply(a) -> None:
    from package.model_card import assert_public
    f = json.loads(a.facts.read_text())
    lines = [f"`{e['id']}` ({phrase(e)})" for e in f["new_entries"]]
    n = count(len(lines), "dataset entry", "dataset entries")
    bullet = f"- {MARK} {n}: " + "; ".join(lines) + "."
    table = f"{HEAD}\n\n{n}, {count(f['new_rows'], 'training example', 'training examples')}.\n\n" + "".join(f"- {x}\n" for x in lines) + "\n"
    assert_public(bullet + table, "the new entries' disclosure")
    card, data = a.package / "README.md", a.package / "TRAINING_DATA.md"
    c, d = card.read_text(), data.read_text()
    if MARK in c or HEAD in d:
        sys.exit("the disclosure is there already: render the texts first")
    at = re.search(r"^## ", d, re.M)
    if [x for x in re.findall(r"^## .*", c, re.M)][-1:] != ["## Training data"] or not at or \
            not all(f"(`{e['id']}`)" in d for e in f["new_entries"]):
        sys.exit("README.md does not end with '## Training data', or TRAINING_DATA.md lacks a section or a new entry")
    card.write_text(c.rstrip("\n") + "\n" + bullet + "\n")
    data.write_text(d[:at.start()] + table + d[at.start():])
    print(f"disclosed {n} in README.md and TRAINING_DATA.md")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("facts", "apply"))
    ap.add_argument("--cand", choices=("n2", "n3"))
    for k in ("meta", "old-meta", "verified", "shards", "export", "out", "text", "facts", "package"):
        ap.add_argument(f"--{k}", type=Path)
    a = ap.parse_args(argv)
    {"facts": facts, "apply": apply}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
