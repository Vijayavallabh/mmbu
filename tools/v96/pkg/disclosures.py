"""The NA-9 disclosures of an N2/N3 package (docs/overhaul_addendum_newdata_2026-12-21.md, NA-9). Run from ND, whose
ledger, inventory and registry it reads.

  disclosures.py facts --cand n2|n3 --meta <v96a full.meta.jsonl> --old-meta <v94 full.meta.jsonl> --verified
      <V96A_VERIFIED.json> --shards <v9/shards> --export <shipped export> --out <facts.json> --text <form_numbers.md>
  disclosures.py apply --facts <facts.json> --package <dir>      after every (re-)render of the texts, before validate

facts counts everything mechanically: rows, dataset entries, sources, the overlap clause and the metadata rows come from
the card's own code (package/model_card.py); the new entries are the ids of v9.6a that v9.4 lacks, and must equal
ready_ids. It writes the filled sentences for Texts A, B and C to --text, for the independent verifier and the user;
nothing is sent anywhere. For both candidates these include the ISIC 2016 sentence (the user's decision NU16 (a)) and the
change of Text C item (1) from three to several runs (docs/overhaul_plan_2026-12-19.md section 9).
apply adds what the card code cannot say: the new entries by name, with licence, split statement, rows and the count of
training ids left out because an earlier version of the release used them for validation or test. A training_exclude
list is of that kind if its reason names an earlier version; another reason needs the word 'overlap', 'linked' or
'lesion' and is stated by the card's own split phrase. Any other case stops. Exit 0, or 1 with the reason."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

LISTS = "data_engine/fetch_lists"
EARLIER = re.compile(r"\bearlier (?:public )?(?:version|release)\b|\bprevious (?:version|release)\b", re.I)
OTHER = re.compile(r"overlap|linked|lesion", re.I)
WORDS = {4: "four", 5: "five", 6: "six", 7: "seven"}
MARK = "Added in the last training-data round:"
HEAD = "## Entries added in the last training-data round"
# NU16 (a): ids of the ISIC 2016 official test set inside each release's official training set (addendum header). They count
# ids in the releases, not trained images: both entries leave out the ids of ISIC16_LIST.
ISIC16 = {"isic2019": 353, "isic2018_task1_2": 339}
ISIC16_LIST = "isic2016_test_candidates.json"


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


def excluded_ids(entry: dict, manifest: dict) -> int:
    """Training ids left out because an earlier version of the release used them for validation or test (0: none)."""
    from package.model_card import exclusion_applied
    te = entry.get("training_exclude")
    if not te:
        return 0
    if not exclusion_applied(entry, manifest):
        sys.exit(f"{entry['id']}: the shard build did not apply its training_exclude list")
    if not EARLIER.search(str(te.get("reason", ""))):
        if OTHER.search(str(te.get("reason", ""))):
            return 0
        sys.exit(f"{entry['id']}: cannot tell from its reason whether training_exclude is about an earlier version")
    return len(set(json.loads((Path(LISTS) / Path(te["ids_file"]).name).read_text())["ids"]))


def isic2016(rows: dict, reg: dict, manifests: dict) -> dict:
    """Per entry: ISIC 2016 test ids in the release, and the ids that the exclusion list left out of our training."""
    from package.model_card import exclusion_applied
    out = {}
    for d, n in ISIC16.items():
        te = reg[d].get("training_exclude") if d in rows else None
        if not te or Path(te["ids_file"]).name != ISIC16_LIST or not exclusion_applied(reg[d], manifests[d]):
            sys.exit(f"{d}: not in the training data, or built without {ISIC16_LIST}: the ISIC 2016 sentence would be wrong")
        out[d] = {"ids_in_release": n, "ids_left_out": json.loads((Path(LISTS) / ISIC16_LIST).read_text())["contained_in"][d]}
    return out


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
        entries.append({"id": d, "name": r["name"], "licence": r["licence"], "tier": r["tier"], "split": r["split"],
                        "source": r["source"], "rows": rows[d], "excluded_earlier_version": excluded_ids(reg[d], manifests[d])})
    known = {M._source_key(r["source"]) for r in disc["datasets"] if r["dataset_id"] in old}
    k = len({M._source_key(e["source"]) for e in entries} - known)
    ov, soup = disc["mmbu_overlap"], soup_ingredients(a.export) if a.cand == "n3" else []
    res = {"cand": a.cand, "rows": n_rows, "entries": disc["n_datasets"], "sources": disc["n_sources"], "new_rows": n_new,
           "new_sources": k, "new_entries": entries, "metadata_rows": M.task_rows([a.meta]).get("metadata", 0),
           "outside_official": len(disc["outside"]), "inseparable": len(disc["inseparable"]),
           "overlap": ov and {"n": ov["n"], "clause": M.overlap_clause(ov)}, "soup_ingredients": soup,
           "isic2016_test": isic2016(rows, reg, manifests)}
    if k < 1:
        sys.exit("no new source: Text C's sentence would be wrong")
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
    i19, i18 = (res["isic2016_test"][d] for d in ISIC16)
    sents.append(f"The official training sets of ISIC 2019 and of ISIC 2018 Tasks 1 and 2 contain images of the official test set "
                 f"of the ISIC 2016 challenge ({i19['ids_in_release']} and {i18['ids_in_release']} image ids; these count ids in "
                 "the releases, not images we trained on). We left out the ids that we had identified as probable ISIC 2016 "
                 f"test images ({i19['ids_left_out']} and {i18['ids_left_out']}); the others were not excluded.")
    a.text.write_text(f"Numbers for Text {'B' if a.cand == 'n2' else 'A'} (docs/final_form_draft.md), filled in "
                      "mechanically; to be checked by an independent verifier and confirmed by the user at designation.\n\n"
                      + "".join(f"- {s}\n" for s in sents) + "\nOpen, for the coordinator: how many of the ISIC 2016 test "
                      "ids are still in the training data. The numbers above do not say it.\n\nText C item (1): 'averaging "
                      "three runs' becomes 'averaging several runs' (both forms: Text C stays identical).\n\nText C item (1), after 'to find weak areas, which we then "
                      "investigated and tested on our own validation sets':\n\n> " + text_c(k) + "\n")
    print(json.dumps({x: res[x] for x in ("rows", "entries", "sources", "new_rows", "new_sources")}
                     | {"new_entries": len(entries), "excluded": sum(e["excluded_earlier_version"] for e in entries)}))


def phrase(e: dict) -> str:
    x = e["excluded_earlier_version"]
    return f"{e['licence']}; {e['split']}; {count(e['rows'], 'training example', 'training examples')}" + (
        f"; {count(x, 'training id', 'training ids')} left out because an earlier version of the release used "
        f"{'it' if x == 1 else 'them'} for validation or test" if x else "")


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
