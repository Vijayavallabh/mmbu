"""X3 itself, packed again with fewer rows of its vocabulary (docs/addendum_x3_small_vocabulary_2026-12-25.md). Nothing is trained, averaged or chosen: every tensor except the
input embedding and the output projection keeps its bytes, and so does every row of these two that is kept.

fewer_rows.json is made once (python -m package.fewer_rows read ...) and then checked by sha256: the new weights compared tensor by tensor with X3's export and with X3's package of
before, the counts of both, and the examples of X3's trainings that show a patient, video, image or other unit of a validation part. package.submission --moe-later takes it like the
record of a model that was developed further (package/later_rounds.py); package.model_card.later_words tells the two apart by "kind". The functions at the end word it: X3's own words
for changes 1 to 8 and for the data, new ones for the vocabulary, the choice of this package, the use of the dev set and the shared patients. No dev score is printed (docs/compliance.md, section 10).
What this package was asked on the dev set is read from the record of the example step (dev_step), never typed in; the record of the package of before says whether it had answered the same items (asked).
Since 2026-12-26 both texts name the former test cases of two earlier challenges that KiTS23 released as training cases (former_tests), with the counts of the record."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from package import fewer_experts as F
from package import later_rounds as L

KIND = "mmbu_fewer_rows"
load, more_cases, by_label_note, vocabulary_change = L.load, L.more_cases, L.by_label_note, L.vocabulary_change


def refuse(what, why: str):
    raise SystemExit(f"fewer rows: {what}: {why}")


# ------------------------------------------------------------------------------------------------------------------ the record
def read(export: Path, trim: Path, previous: Path, previous_trim: Path, earlier: Path, union: Path, *, round_facts: dict | None = None, shared: dict | None = None) -> dict:
    """fewer_rows.json. export: X3 with the whole vocabulary; trim: the new weights (train/trim_vocab.py, --margin list); previous: X3's package of before, previous_trim: the folder
    that it was built from, whose vocab_remap.json says which rows it holds; union: gets every example of X3's trainings once."""
    e = L.load_earlier(earlier)
    if not F._same(e["x3"], export) or F.weights_sha(Path(export)) != e["x3_weights"]:
        refuse(export, f"not X3's export, whose changes 1 to 8 {earlier} describes")
    low = e["context"]["low"]
    files = {d: "" for d in low["continued"]["data"] + low["again"]["data"]}
    if [L.data_name(x) for x in files] != list(L.OLD_DATA):
        refuse(earlier, f"X3's trainings used {list(files)}")
    data = L.data_facts({f: L.OLD_DATA[L.data_name(f)] for f in files}, union, shared)
    tr, keep, old = load(Path(trim) / "trim_report.json"), load(Path(trim) / "vocab_remap.json")["keep"], load(Path(previous_trim) / "vocab_remap.json")["keep"]
    if not F._same(tr.get("source"), export) or (tr.get("proofs") or {}).get("ok") is not True or tr.get("kept") != len(keep) or tr.get("margin") != "list":
        refuse(trim, f"not the proven trim of {export} with a fixed list of rows")
    scanned = {x["path"]: x["sha256"] for x in tr["corpus"].get("sft_files") or []}
    if missing := sorted(f for f in files if scanned.get(f) != F.sha256(Path(f))):
        refuse(trim, f"its proofs did not read the training files {missing}")
    at = {row: i for i, row in enumerate(old)}
    if new := [r for r in keep if r not in at]:
        refuse(trim, f"{len(new)} of its rows were not in X3's package, e.g. {new[:3]}: the texts say that rows were only removed")
    if (Path(previous_trim) / "tokenizer.json").read_bytes() != (Path(previous) / "tokenizer.json").read_bytes():
        refuse(previous_trim, f"not the folder that {previous} was built from")
    whole, before = F.same_check(Path(trim), Path(export), keep), F.same_check(Path(trim), Path(previous), [at[r] for r in keep])
    if whole["problems"] or before["problems"]:
        refuse(trim, "; ".join(whole["problems"] + before["problems"]))
    g, was, source = L.geometry(trim), L.geometry(previous), L.geometry(export)
    if g["rows"] != len(keep) or was["rows"] != len(old) or any(g[k] != was[k] for k in ("layers", "linear", "full", "experts", "top_k")) or not g["active"] < was["active"]:
        refuse(trim, f"it has {g}, X3's package {was}")
    course = (round_facts or {}).get("candidates") or {}
    if course and (course["scored_on_dev"] != {"weights": e["x3_weights"], "rows": source["rows"], "active": was["active"]} or course["after"]["rows"] != g["rows"]):
        refuse(export, "the texts say that X3 was scored on the dev set with its whole vocabulary and the active parameters of its package of before, and the candidate after it with this list of rows")
    return L._plain({"kind": KIND, "export": str(Path(export).resolve()), "trim": str(Path(trim).resolve()), "previous": str(Path(previous).resolve()), "earlier": str(earlier),
                     "earlier_sha256": F.sha256(earlier), "stages": [], "steps": L.ROOT_X3, "geometry": g, "previous_geometry": was, "whole_rows": source["rows"], "package_weights": F.weights_sha(Path(trim)),
                     "previous_weights": F.weights_sha(Path(previous)), "vocabulary_check": {k: whole[k] for k in ("tensors", "identical")},
                     "previous_check": {k: before[k] for k in ("tensors", "identical")}, "data": data, "round": round_facts or {}})


# --------------------------------------------------------------------------------------------------- package.submission's side
def check_inputs(moe_in: dict, given: list[str], trainable: str, src: Path, limit: int) -> dict:
    """The MoE inputs of such a package: the record with its earlier.json, and only what the dry runs, the template check and the runs of our own validation sets add. A record of a dev
    look is refused: this package was not scored on the dev set. {"later", "earlier", "kernel", "template_check", "length", "runs", "look": None}."""
    from package import submission as S
    other = sorted(set(given) - {"later", "kernel", "template_check", "gate_record"})
    if trainable != "moe_heal" or other:
        raise SystemExit(f"--moe-later with a record of fewer rows goes with --trainable moe_heal and holds the stages itself: not with {other or trainable}")
    doc = load(moe_in["later"])
    if doc.get("kind") != KIND or F.sha256(Path(doc["earlier"])) != doc["earlier_sha256"]:
        raise SystemExit("--moe-later: not the record that package.fewer_rows read wrote, or its earlier.json changed")
    if F.weights_sha(src) != doc["package_weights"]:
        raise SystemExit(f"--moe-later: the weights in {src} are not those that were compared")
    gate, length, runs = moe_in.get("gate_record"), None, None
    if gate is not None:
        if (gate.get("phase"), gate.get("result")) != ("own sets", "PASS") or (gate.get("run") or {}).get("safetensors") != doc["package_weights"]:
            raise SystemExit(f"--moe-gate-record: not the passed comparison of this package's weights on our own validation sets (phase {gate.get('phase')!r}, result {gate.get('result')!r})")
        runs = check_runs(gate)
        length = {"truncated": gate["bars"]["FORMAT"]["cut_off"]["total"], "note": F.cut_replies(gate, limit)}
        if length["note"]:
            length["note"] = length["note"].replace(" (before the vocabulary reduction)", f" ({L._runs_words(runs)})")
    return {"later": doc, "earlier": L.load_earlier(Path(doc["earlier"]))["context"], "kernel": S.kernel_record(moe_in["kernel"]) if moe_in.get("kernel") is not None else None,
            "template_check": S.template_check_record(moe_in["template_check"], src) if moe_in.get("template_check") is not None else None, "length": length, "runs": runs, "look": None}


def check_runs(gate: dict) -> dict:
    """In how many runs of our own validation sets the package was compared with X3's package of before: {"sets", "each", "counting": runs of the counting questions, "replies": of this
    package, "again": how many runs broke off and were made again as a whole, "limits": [smallest, largest] of what the mean accuracy of a set could be lower, in points}."""
    r = gate.get("runs")
    if not isinstance(r, dict) or any(type(r.get(k)) is not int or r[k] < 0 for k in ("sets", "each", "counting", "replies", "again")) or min(r["sets"], r["each"], r["counting"]) < 1 \
            or r["replies"] != gate["bars"]["FORMAT"]["replies"]:
        raise SystemExit(f"--moe-gate-record: does not say in how many runs of our own validation sets this package was scored: {r!r}")
    lim = r.get("limits")
    if not isinstance(lim, list) or len(lim) != 2 or not all(isinstance(x, (int, float)) for x in lim) or not 0 < lim[0] <= lim[1]:
        raise SystemExit(f"--moe-gate-record: does not name the limits: {lim!r}")
    return r


def context(repo: Path, cfg: dict, c: dict, base: str, base_dir: Path, inputs: dict) -> dict:
    """later_rounds.context with X3 as the released model: change 8 is told as in X3's own card. Its tensor check was made on X3's export; the record says that the package's tensors are
    the export's, the two vocabulary tables on the rows that were kept."""
    from package.submission import VOCAB_TENSORS
    ctx = L.context(repo, cfg, c, base, base_dir, inputs)
    checks = ctx["earlier"]["checks"] | {"again": ctx["earlier"]["checks"]["again"] | {"rows": sorted(VOCAB_TENSORS)}}
    return ctx | {"checks": checks, "earlier": ctx["earlier"] | {"superseded": False, "checks": checks}, "dev_step": dev_step(inputs.get("dev_examples"), inputs["later"]["round"]["candidates"]["asked_before"])}


# ------------------------------------------------------------------------------------------------------------------ the words
def stages(moe: dict) -> list[str]:
    return []                                                    # nothing happened to the weights after change 8


def layers_clause(moe: dict) -> str:
    return ""


def examples_word(moe: dict) -> str:
    return ""


def sizes_sentence(moe: dict) -> str:
    return ""


def answers_note(moe: dict) -> str:
    return ""                                                    # the corrected answers of the last round are not in X3's data


KITS23 = ("kits23_histology", "kits23_segmentation")            # the two dataset entries made from the training set of KiTS23, with the same cases


def former_tests(moe: dict, disc: dict) -> str:
    """The clause on the KiTS23 cases that had been test cases of two earlier challenges, for the list of such images in README.md's "Splits" and in the first paragraph of TRAINING_DATA.md
    (package.model_card.cross_use_sentence). rows_facts.py counts those that we trained on: {"KiTS19" | "KNIGHT": {"cases", "examples"}}, or {} if no training used KiTS23: then ''."""
    n, held = moe["later"]["round"].get("former_tests"), sorted({r["dataset_id"] for r in disc["datasets"]} & set(KITS23))
    if n == {} and not held:
        return ""
    if not held or not isinstance(n, dict) or set(n) != {"KiTS19", "KNIGHT"} or not all(isinstance(x, dict) and all(type(x.get(k)) is int for k in ("cases", "examples")) and 1 < x["cases"] <= x["examples"]
                                                                                        for x in n.values()):
        refuse("the former test cases", f"the card has no words for this count of the former test cases in the KiTS23 training set, with {held or 'no entry of KiTS23'} in the training data: {n!r}")
    return (f"former test cases of two earlier kidney CT challenges in the KiTS23 training set ({n['KiTS19']['cases']:,} cases of KiTS19 and {n['KNIGHT']['cases']:,} of KNIGHT; KiTS23 released them as "
            "training cases)")


def data_note(moe: dict) -> str:
    from package import model_card as M
    return M.moe_data_note(moe["earlier"])


NO_ITEM = ("No text of the public dev set was used", "No text of an item of the public dev set was used")                      # our prompts repeat the prompt format of the dev set's card, and the list holds their rows (other_uses)


def vocabulary_line(moe: dict, trim: dict) -> str:
    from package import model_card as M
    return (L.vocabulary_line(moe, trim).replace(*NO_ITEM) + f" {share_limits(moe['later']['round']['vocabulary']['uneven'])} On the public dev set we scored this model before any row was removed, with "
            f"all {moe['later']['whole_rows']:,} rows (see '{M.HOW_CHOSEN}').")


def share_limits(u: dict) -> str:
    """What the share of items that need a removed row does not say. u: "first" and "second", the two calculations: the dataset entries in the test, those above 1%, the entry with the highest share and that share in
    percent, the share of items over groups of datasets ("share") and the same with the ranked rows alone ("without": no word lists, no punctuation, no words of the paper), in percent; "lists_came_later": that the word
    lists were added after the first results of both calculations; "only_validation": entries of the first one that no training used; "word": the word behind the highest share; "definitions": percent of the whole
    definitions, without the example sentences, that need a removed row."""
    a, b = u["first"], u["second"]
    if u["lists_came_later"] is not True or not a["without"] > a["share"] or not b["without"] > b["share"]:
        refuse("the share of removed rows", f"the card says that the word lists came after the first results and that the share is higher without them: {u}")
    if a["highest"][0] != b["highest"][0] or not a["above"] <= a["entries"] // 50 or not b["above"] <= b["entries"] // 50 or min(a["highest"][1], b["highest"][1]) < 50 or not u["definitions"] > 0.5:
        refuse("the share of removed rows", f"the card's words on its limits do not fit {u}")
    return ("This estimate has three weaknesses. The public word lists were added after the first results of this test were known, so they may fit it too well; without the rows from these lists, the punctuation and the "
            f"words of the paper, the share was {a['without']:.2f}% in one calculation and {b['without']:.2f}% in the other. Our own questions share their wording, so the list still holds most question words of a dataset that "
            f"is left out; text by other authors needs removed rows more often, for example about {u['definitions']:.0f}% of WordNet's definitions of diseases and other states. And "
            f"the share is very uneven: in one calculation it was above 1% for only {a['above']:,} of {a['entries']:,} dataset "
            f"entries (the {a['entries']:,} include {u['only_validation']:,} that we use only for validation), in the other for {b['above']:,} of {b['entries']:,}, but for one entry, `{a['highest'][0]}`, it was {a['highest'][1]:g}% and "
            f"{b['highest'][1]:g}%, because of the word '{u['word']}'.")


def vocabulary_note(moe: dict, trim: dict) -> str:
    return L.vocabulary_note(moe, trim).replace("(every text of our training files, the prompts,", "(every text of this model's training files, the prompts,").replace(*NO_ITEM)


def choice_lines(moe: dict) -> list[str]:
    """The card's section on the choice: X3's own item on the experts per token, the candidates and the dev set up to today, the limits that were loosened for this model, the smaller vocabulary, and the other uses
    of the dev set. It tells who was scored on the dev set with which vocabulary, what this package was asked there, and no score."""
    from package import model_card as M
    c, g, was, whole, words = moe["later"]["round"]["candidates"], moe["later"]["geometry"], moe["later"]["previous_geometry"], moe["later"]["whole_rows"], M.ORDINALS
    d, fifth = c["dev_models"], c["after"]
    if "S" in c or "S" in fifth or not 2 <= fifth["met_the_limits"] <= fifth["models"]:
        refuse("the candidates", f"a dev score, or other counts than the card has words for: {c}")
    waived = "".join(f"; for one earlier candidate we waived one of these limits (no cut-off reply; it had {x['cut_off']:,} of {x['replies']:,}) after seeing that result and "
                     "before its dev score" for x in c["waived"])
    lines = M.moe_choice(dict(moe["earlier"], look=None))[:3]     # heading and the item on the experts per token
    lines.append(f"- Candidates and the public dev set: over the whole project we scored {d['scored']:,} Track 3 models on the public MMBU dev set (checkpoints and averages, this model with "
                 f"its whole vocabulary included, and {d['copies']:,} {'copy' if d['copies'] == 1 else 'copies'} of a checkpoint with a reduced vocabulary), {d['two_versions']:,} "
                 "of them on two versions of it and some of them before any test on our own validation sets. We used the aggregate scores to choose between them and to help decide which datasets "
                 f"to add; for the datasets added for the last training (change {M.LAST_TRAINING}) we also looked at how many dev items there are per modality and medical domain. In the last rounds "
                 f"of our work each Track 3 candidate was first tested on our own validation sets, and one that met our own limits there was then scored once on the dev set (in the last round "
                 f"{L.NUMBERS[fifth['models']]} models went through the deciding runs on our own sets, {L.NUMBERS[fifth['met_the_limits']]} of them met the limits, and only the "
                 f"{'better' if fifth['met_the_limits'] == 2 else 'best'} one was scored){waived}. Aggregate dev scores "
                 f"decided whether a candidate replaced the one before it: this model was the {words[c['number']]} candidate scored in this way, and it replaced the one before. The "
                 f"{words[c['number'] + 1]} was the best model of a further round among those that met our limits on our own validation sets: a plain average of {L.NUMBERS[fifth['trainings']]} models that we had "
                 "trained further from this one, on examples of the same dataset entries of which a part was new. It did not replace this model: the Track 3 score that we calculated from the dev "
                 f"set, each model with the active parameters of its package, was lower for it than for this model. The {words[c['number'] + 1]} candidate had answered with the vocabulary of "
                 f"{fifth['rows']:,} rows. This model had answered with its whole vocabulary of {whole:,} rows, and we used the {was['active']:,} active parameters of its package of that time, which kept "
                 f"{was['rows']:,} rows. No dev-set item was used for training.")
    fewer = (f"- The smaller vocabulary: after that we packed this model again with {g['rows']:,} instead of {was['rows']:,} rows of the vocabulary (change 9), for fewer active parameters "
             f"({g['active']:,} instead of {was['active']:,}). Nothing was trained, and every weight that is left is the same, byte for byte. This package was not scored on the public dev set, and "
             f"neither was the one with {was['rows']:,} rows, so we cannot show what the smaller vocabulary changes there. {example_step(moe.get('dev_step'), was)} The list of rows had been fixed before the "
             f"{words[c['number'] + 1]} candidate was scored on the dev set. ")
    return lines + [loosened_line(c["loosened"], g["top_k"]), fewer + runs_words(moe.get("runs"), was), other_uses(c["other_uses"]), ""]


def other_uses(x: dict) -> str:
    """The uses that no other item of the card names (docs/compliance.md, section 2 (a), (b) and the additions to (e), the published prompt format, and what we decided with the help of aggregate dev scores); the scoring
    stands in the item on the candidates, the comparison by hashes under 'Exclusions'. x: "scale": what we decided with aggregate dev scores of our models as the scale; "never_trained": the weight of the datasets that we
    never trained on in the mean that ranked the models of the last round; "new_to_us": the share of the benchmark that we had estimated to come from such datasets. No score."""
    if x["scale"] != ["experts per token", "vocabulary rows"] or x["never_trained"] != 0.5 or not 0.45 <= x["new_to_us"] <= 0.55:
        refuse("the other uses of the dev set", f"the card says what used an aggregate dev score as its scale, that half of the weight is on datasets that we never trained on, and that about half of the benchmark is new to us: {x}")
    return ("- Other uses of the public dev set, besides the search for copies (see 'Exclusions' under Training data): aggregate statistics of it, without the text of any item, set defaults for how our training examples and "
            "some of our own validation questions are made, among them the image size, the JPEG quality, the look of the boxes and masks drawn on images and the number of answer options. How the aggregate scores had changed "
            "after two earlier additions of datasets informed how large each dataset added for the last training could be. We also used aggregate scores to find weak areas, which we then investigated on our own validation sets, and to estimate which further changes were worth trying. Aggregate dev scores of our models also served as the scale when we decided how much accuracy we could "
            "give up for a smaller size: for the number of experts per token and for the number of vocabulary rows (the rows themselves were not chosen by these scores). And the weighted mean with which we ranked models on our "
            "own validation sets in the last round gives half of its weight to datasets that we never trained on, because we had estimated, with the help of an aggregate dev score, that about half of the benchmark comes from "
            "datasets that are new to our models. We also checked the format of our replies on the dev set. And many of our training prompts repeat, word for word, the prompt format that is published on the dev set's card.")


def loosened_line(x: dict, top_k: int) -> str:
    """The limits on our own validation sets that we changed for this model, before its last training. x: "datasets", "left_out": those in the limit on datasets that we never trained on, and how many it lost;
    "missed_over_all": that the model would have missed the limit over all of them; "cut_off": [allowed before, allowed then, the model's own]; "when": the times of the proposal, of the result that gave 4 experts per
    token (our own sets, before the last training), of the approval, and of the start of the last training."""
    from package import model_card as M
    before, then, own = x["cut_off"]
    when = [datetime.fromisoformat(t) for t in x["when"]]
    if len(when) != 4 or any(a >= b for a, b in zip(when, when[1:])):
        refuse("the limits that were loosened", f"the card says that they were proposed, then 4 experts per token were chosen, then they were approved, all before the last training: {x['when']}")
    if (before, then, own) != (1, 2, 0) or x["missed_over_all"] is not True or not 0 < x["left_out"] < x["datasets"]:
        refuse("the limits that were loosened", f"the card has words for one cut-off reply before, two then and none of this model, and for a limit that it would have missed: {x}")
    return (f"- Limits that we loosened for this model: before its last training (change {M.LAST_TRAINING}) we changed two of the limits on our own validation sets. The limit for datasets that we never trained on had "
            f"covered {L.NUMBERS[x['datasets']]} datasets; from then on it left out {L.NUMBERS[x['left_out']]} of them, because our models answered these {L.NUMBERS[x['left_out']]} no better than by guessing. Over all "
            f"{L.NUMBERS[x['datasets']]}, this model would have missed the earlier limit. The other limit allowed two cut-off replies instead of one; this model had none then. We proposed these changes when we "
            f"knew the results of the model before this one, its dev score included. When we approved them, we also knew how this model did with {top_k} experts per token on our own validation sets, before its last training.")


def asked(doc: dict) -> dict:
    """What decides which items an example step asked, from its record: the rule, the salt of the order, the task types that it left out, how many items of each type, and the version of the dev set. No item. Two packages
    with the same values answered the same items."""
    s = doc["selection"]
    return {"rule_sha256": hashlib.sha256(s["rule"].encode()).hexdigest(), "salt": s.get("order_salt"), "left_out": s.get("excluded_task_types"), "of_each_type": s["probed"]["by_task_type"], "dev_set": doc["dev_snapshot"]["commit"]}


def dev_step(doc: dict | None, before: dict) -> dict | None:
    """What the package was asked on the dev set for the three examples of MMBU_EVAL.md, from the record of that step (eval/harness_replica/sanity/dev_examples.py, "selection"): {"items", "types", "each", "shown"}.
    Every request was sent once in a batch and once alone. before: asked() of X3's package of before. A record that the card's sentences do not fit is refused."""
    if doc is None:
        return None
    s = doc["selection"]
    if missing := sorted({"probed", "stable", "probe_per_type", "batched_equals_one_at_a_time", "rule"} - set(s)):
        refuse("the example step", f"its record does not say what it asked on the dev set: {missing}")
    n, kinds, each = s["probed"]["items"], s["probed"]["by_task_type"], s["probe_per_type"]
    if sum(kinds.values()) != n or set(kinds.values()) != {each} or len(kinds) not in L.NUMBERS or len(doc["examples"]) != 3 or s["stable"]["items"] < 3 \
            or any(x.split("/")[1] != str(n) for x in s["batched_equals_one_at_a_time"].values()) or set(s["batched_equals_one_at_a_time"]) != {"pass1", "pass2"} \
            or f"the first {each} pool items of each task type" not in s["rule"] or "then every request again one at a time" not in s["rule"] or "each byte-identical batched and one at a time" not in s["rule"]:
        refuse("the example step", "the card says that it asked the same number of items of every task type, every request twice, and that a rule picked three; its record says something else")
    if asked(doc) != before:
        refuse("the example step", "the card says that the package of before had answered the same items; the two records say something else")
    return {"items": n, "types": len(kinds), "each": each, "shown": len(doc["examples"])}


def example_step(x: dict | None, was: dict) -> str:
    from package import model_card as M
    if x is None:
        return M.fill("what the run for the three example items of MMBU_EVAL.md asked this package on the dev set (--dev-examples)") + "."
    return (f"The only run of this package on the dev set was for the {L.NUMBERS[x['shown']]} example items of `MMBU_EVAL.md`, which the Submission Guide asks for: it answered {x['items']:,} items (the first {x['each']:,} of "
            f"each of {L.NUMBERS[x['types']]} task types in a fixed order), each request twice, and a rule fixed in code picked {L.NUMBERS[x['shown']]} whose replies were the same both times. The package with "
            f"{was['rows']:,} rows had answered the same {x['items']:,} items for its own examples. No reply was scored, and none was used to choose a model or a setting.")


def runs_words(r: dict | None, was: dict) -> str:
    from package import model_card as M
    if r is None:
        return M.fill("what the runs of this package on our own validation sets gave (--moe-gate-record: the passed comparison with the package of before)")
    again = "" if not r["again"] else (f"; {r['again']:,} {'run that broke' if r['again'] == 1 else 'runs that broke'} off {'was' if r['again'] == 1 else 'were'} made again as a whole")
    low, high = (f"{x:g}" for x in r["limits"])
    return (f"Before any test of this package we wrote down the limits that it had to meet, and we allowed ourselves one try. This package and the one with {was['rows']:,} rows were each run "
            f"{L.TIMES.get(r['each'], str(r['each']) + ' times')} on {L.NUMBERS.get(r['sets'], r['sets'])} of our own validation sets and {L.TIMES.get(r['counting'], str(r['counting']) + ' times')} on "
            f"a set of counting questions ({r['replies']:,} replies of this package in all{again}). The mean accuracy could be at most {low} to {high} points lower, depending on the set and the kind of "
            "question; a weighted mean of them, times the size factor of Track 3, could not be lower; and the limits for replies that cannot be read or are cut off had to be met in every single run. "
            "This package met all of them. These sets show whether it works as the package before did. They cannot show what unknown words cost, because the list covers all their texts.")


def repair_lines(moe: dict) -> list[str]:
    return [shared_line(moe)]


COUNTED = "We counted these examples only on 24 and 25 December 2026, after the trainings of this model."


def shared_line(moe: dict) -> str:
    """The card's item on the examples on a patient, video, slide, image or other unit that also belongs to a validation part or to our own holdout."""
    from package import model_card as M
    s = L.shared_facts(moe)
    n = {k: sum(s[k]["entries"].values()) for k in L.KINDS}
    return (f"- {L.SHARED}: {L.SHARED_WHAT[0].lower()}{L.SHARED_WHAT[1:]} In {len(s['searched']):,} of the {s['of']:,} dataset entries we searched by id and by picture and found {n['both']:,} "
            f"examples. In the other {s['of'] - len(s['searched']):,} entries we searched by id and found {n['by_id']:,} examples; a comparison by picture found {n['by_picture']:,} more. Some cases may "
            f"still be missing. {L._scope_of_search(s)} {COUNTED} Some of the overlaps we had known before the first training and had accepted. The datasets and what we had known before: "
            f"[`{M.DATA_LIST_NAME}`]({M.DATA_LIST_NAME}), section \"{L.SHARED}\".")


def data_sections(moe: dict) -> list[str]:
    """TRAINING_DATA.md's section on the same, in full."""
    s = L.shared_facts(moe)
    n, rest = len(s["searched"]), s["of"] - len(s["searched"])
    row = lambda what, k: f"| {what} | {sum(s[k]['entries'].values()):,} |"  # noqa: E731
    return ["", f"## {L.SHARED}", "", L.SHARED_WHAT, "", "| Where and how we searched | Training examples |", "|---|---:|", row(f"{n:,} of the {s['of']:,} dataset entries, by id and by picture", "both"),
            row(f"The other {rest:,} entries, by id", "by_id"), row(f"The same {rest:,} entries, by picture (examples that are not in the row above)", "by_picture"), "",
            "- All these examples are in the data of every training of this model (changes 1, 3, 4 and 7).",
            f"- First row: the examples are from {L._ranked(s['both']['entries'])}. {L._whole_units(s)}",
            *L._rows_and_cases(s), f"- {L._scope_of_search(s)}", f"- {COUNTED} {L.KNOWN_BEFORE}", "", L._searched_entries(s)]


# -------------------------------------------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a = ap.add_subparsers(dest="cmd", required=True).add_parser("read", help="the record of the package, from its folders")
    for k in ("export", "trim", "previous", "previous-trim", "earlier", "union", "round-facts", "shared", "out"):
        a.add_argument(f"--{k}", type=Path, required=True)
    p = ap.parse_args(argv)
    doc = read(p.export, p.trim, p.previous, p.previous_trim, p.earlier, p.union, round_facts=json.loads(p.round_facts.read_text()), shared={k: set(v) for k, v in json.loads(p.shared.read_text()).items()})
    tmp = p.out.with_name(p.out.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(p.out)
    print(json.dumps({"written": str(p.out), "geometry": doc["geometry"], "previous": doc["previous_geometry"], "checks": [doc["vocabulary_check"], doc["previous_check"]]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
