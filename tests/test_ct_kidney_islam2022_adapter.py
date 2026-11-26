"""CT KIDNEY DATASET adapter: slice-run groups from neighbour byte sizes, the long-hash merge-back of a false break, the
folder / name / count / CSV guards, holdout_frac 0 and the registry entry."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from data_engine.adapters.core import AdapterError, Context, iter_dataset
from data_engine.adapters.custom import ct_kidney_islam2022 as m

ROOT = "_fetch/kaggle/CT/CT"
CLASSES = ("Cyst", "Normal", "Stone", "Tumor")


def _img(path: Path, seed: int, noise: float, quality: int = 90) -> None:
    rng = np.random.default_rng(seed)
    base = np.tile(np.linspace(30, 220, 128, dtype=np.float32), (128, 1))
    a = np.clip(base + rng.normal(0, noise, base.shape), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.stack([a] * 3, -1)).save(path, quality=quality)


def make_raw(tmp: Path, csv_conflict: bool = False) -> Path:
    raw = tmp / "raw"
    rows = ["Unnamed,image_id,path,diag,target,Class"]
    for c in CLASSES:
        for n in range(1, 7):                    # run 1 = n 1-3 (noisy, large files), run 2 = n 4-6 (smooth, small)
            _img(raw / ROOT / c / f"{c}- ({n}).jpg", seed=n, noise=40.0 if n <= 3 else 0.5)
            cls = "Normal" if (csv_conflict and c == "Stone" and n == 2) else c
            rows.append(f"{n},{c}- ({n}),/x/{c}- ({n}).jpg,{cls},0,{cls}")
    (raw / "_fetch/kaggle/kidneyData.csv").write_text("\n".join(rows) + "\n")
    return raw


def entry(**args) -> dict:
    a = {"root": ROOT, "csv": "_fetch/kaggle/kidneyData.csv", "folder_labels": {c: c for c in CLASSES},
         "expected_counts": {c: 6 for c in CLASSES}, "run_break_rel_size": 0.12, "run_merge_max_dist": 0.15,
         "holdout_frac": 0}
    a.update(args)
    return {"id": "ct_kidney_islam2022", "adapter": "custom", "adapter_args": a,
            "source": {"download_group": "ct_kidney_islam2022"}, "split": {"official": "none", "use": ["train"]},
            "labels": [{"native": c} for c in CLASSES]}


def test_runs_from_sizes():
    assert m.runs_from_sizes([100, 101, 99, 150, 151, 100], 0.12) == [0, 3, 5]
    assert m.runs_from_sizes([100], 0.12) == [0]


def test_merge_breaks_keeps_real_and_merges_false_breaks(tmp_path):
    a, b, c = tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "c.jpg"
    _img(a, 1, 30.0, quality=95)
    _img(b, 1, 30.0, quality=40)                 # same slice, other JPEG quality: different size, same content
    _img(c, 9, 0.5)
    stats = Counter()
    assert m.merge_breaks([0, 1, 2], [a, b, c], 0.15, stats) == [0, 2]
    assert stats["run_breaks_merged"] == 1
    assert m.merge_breaks([0, 1, 2], [a, b, c], 0, Counter()) == [0, 1, 2]


def test_records_groups_and_holdout_zero(tmp_path):
    raw = make_raw(tmp_path)
    stats = Counter()
    recs = list(iter_dataset(entry(), raw, tmp_path / "work", stats, source="raw"))
    assert len(recs) == 24 and stats["records"] == 24
    assert {r["split"] for r in recs} == {"train"} and {r["official_split"] for r in recs} == {"train"}
    by = {(r["labels"][0], r["slice_n"]): r for r in recs}
    for c in CLASSES:
        assert by[(c, 1)]["group"] == by[(c, 3)]["group"] == f"{c}/run1"
        assert by[(c, 4)]["group"] == by[(c, 6)]["group"] == f"{c}/run4"
        assert stats[f"runs:{c}"] == 2
    assert by[("Stone", 2)]["size"] == [128, 128] and by[("Stone", 2)]["relpath"] == f"{ROOT}/Stone/Stone- (2).jpg"


def test_neighbour_buffer_with_holdout(tmp_path, monkeypatch):
    raw = make_raw(tmp_path)
    monkeypatch.setattr(Context, "assign", lambda self, g: "holdout" if g.endswith("run1") else "train")
    stats = Counter()
    recs = list(iter_dataset(entry(holdout_frac=0.5, neighbour_buffer=1), raw, tmp_path / "w", stats, source="raw"))
    assert {r["split"] for r in recs} == {"holdout"} and stats["skip:neighbour_buffer"] == 12


@pytest.mark.parametrize("breakage", ["extra_folder", "bad_name", "count", "csv"])
def test_guards(tmp_path, breakage):
    raw = make_raw(tmp_path, csv_conflict=breakage == "csv")
    e = entry()
    if breakage == "extra_folder":
        (raw / ROOT / "Other").mkdir()
    elif breakage == "bad_name":
        _img(raw / ROOT / "Cyst" / "Tumor- (7).jpg", 1, 1.0)
    elif breakage == "count":
        e = entry(expected_counts={c: 7 for c in CLASSES})
    with pytest.raises(AdapterError):
        list(iter_dataset(e, raw, tmp_path / "w", Counter(), source="raw"))


def test_registry_entry_agrees_with_the_module():
    from data_engine.registry.ledger import DATASETS
    e = yaml.safe_load((DATASETS / "ct_kidney_islam2022.yaml").read_text())
    a = e["adapter_args"]
    assert e["adapter"] == "custom" and e["source"]["download_group"] == "ct_kidney_islam2022"
    assert {lab["native"] for lab in e["labels"]} == set(CLASSES) == set(a["folder_labels"].values())
    assert a["holdout_frac"] == 0 and a["run_break_rel_size"] == 0.12 and a["run_merge_max_dist"] == 0.15
    assert a["expected_counts"] == {"Cyst": 3709, "Normal": 5077, "Stone": 1377, "Tumor": 2283}
    assert a["root"].startswith("_fetch/kaggle/") and a["csv"] == "_fetch/kaggle/kidneyData.csv"
    assert e["split"]["official"] == "none" and e["split"]["use"] == ["train"]
    assert [t["type"] for t in e["tasks"]] == ["ungrounded_classification"]
    ctx = Context(e, Path("/x"), Path("/x"), a)
    assert ctx.official_split(f"{a['root']}/Cyst/Cyst- (1).jpg") == "train" and ctx.assign("Cyst/run1") == "train"
