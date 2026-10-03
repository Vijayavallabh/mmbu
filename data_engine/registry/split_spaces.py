"""Split a registry entry that mixes several label spaces into one YAML per space (feat-010 review helper).

One YAML = one label space = one `options_name`, so a sample's answer set never mixes attributes (e.g.
CBIS-DDSM pathology vs. breast density, whose native codes collide). Source, licence, split and metadata are
copied unchanged; the original file is removed.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DATASETS = Path(__file__).resolve().parent / "datasets"


def split_entry(entry_id: str, spaces: list[dict], directory: Path = DATASETS) -> list[str]:
    """spaces: [{suffix, options_name, natives: [...], tasks: [type...], targets: {native: target}, renderings:
    {native: [...]}, label_source: str}]. Every native of the source must land in exactly one space."""
    src = directory / f"{entry_id}.yaml"
    d = yaml.safe_load(src.read_text())
    by_native = {lab["native"]: lab for lab in d["labels"]}
    used = [n for sp in spaces for n in sp["natives"]]
    if sorted(used) != sorted(by_native):
        raise ValueError(f"{entry_id}: natives not partitioned exactly: missing {set(by_native) - set(used)}, "
                         f"unknown {set(used) - set(by_native)}, duplicated {[n for n in used if used.count(n) > 1]}")
    task_src = {t["type"]: t for t in d["tasks"]}
    written = []
    for sp in spaces:
        e = copy.deepcopy(d)
        e["id"] = f"{entry_id}_{sp['suffix']}"
        e["name"] = f"{d['name']} ({sp['options_name']})"
        labels = []
        for n in sp["natives"]:
            lab = copy.deepcopy(by_native[n])
            if n in sp.get("targets", {}):
                old = lab["target"]
                lab["target"] = sp["targets"][n]
                lab["renderings"] = sorted({*(lab.get("renderings") or []), old, n} - {lab["target"]})
            if n in sp.get("renderings", {}):
                lab["renderings"] = sorted({*(lab.get("renderings") or []), *sp["renderings"][n]} - {lab["target"]})
            labels.append(lab)
        e["labels"] = labels
        e["tasks"] = [dict(task_src.get(t, {"type": t}), type=t,
                           **({"label_source": sp["label_source"]} if sp.get("label_source") else {}))
                      for t in sp["tasks"]]
        e["question"] = dict(d["question"], options_name=sp["options_name"])
        e["notes"] = f"{d.get('notes') or ''} | Split from {entry_id} (one label space per YAML): {sp['options_name']}.".strip(" |")
        (directory / f"{e['id']}.yaml").write_text(yaml.safe_dump(e, sort_keys=False, allow_unicode=True, width=120))
        written.append(e["id"])
    src.unlink()
    return written
