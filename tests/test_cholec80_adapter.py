from collections import Counter

import pytest

from data_engine.adapters.core import AdapterError
from data_engine.adapters.custom import cholec80_cvs as m


def test_phase_seconds_strides_by_phase():
    phases = ["Preparation"] * 100 + ["CalotTriangleDissection"] * 150 + ["Unknown"] * 25    # 11 whole seconds
    st = Counter()
    picks = m.phase_seconds(phases, {"Preparation": 2, "CalotTriangleDissection": 3}, st)
    # seconds 0-3 are Preparation (frames 0-75), 4-9 Calot (frames 100-225), 10 Unknown (frame 250)
    assert picks == [(0, "Preparation"), (2, "Preparation"), (6, "CalotTriangleDissection"),
                     (9, "CalotTriangleDissection")]
    assert st["unknown_label:Unknown"] == 1


def test_tool_seconds_single_tool_rows_only():
    tools = {0: ["Grasper"], 25: [], 50: ["Grasper", "Hook"], 75: ["Hook"], 100: ["Grasper"], 110: ["Hook"],
             125: ["Scissors"]}
    st = Counter()
    picks = m.tool_seconds(tools, {"Grasper": 4}, st)
    assert picks == [(0, "Grasper"), (3, "Hook"), (4, "Grasper"), (5, "Scissors")]
    assert st["skip:no_tool"] == 1 and st["skip:multiple_tools"] == 1 and st["skip:tool_row_off_second"] == 1


def test_read_tools_checks_header(tmp_path):
    good = tmp_path / "video01-tool.txt"
    good.write_text("Frame\t" + "\t".join(m.TOOLS) + "\n0\t1\t0\t0\t0\t0\t0\t0\n25\t1\t0\t1\t0\t0\t0\t0\n")
    assert m.read_tools(good) == {0: ["Grasper"], 25: ["Grasper", "Hook"]}
    bad = tmp_path / "video02-tool.txt"
    bad.write_text("Frame\tHook\tGrasper\tBipolar\tScissors\tClipper\tIrrigator\tSpecimenBag\n0\t1\t0\t0\t0\t0\t0\t0\n")
    with pytest.raises(AdapterError, match="tool header"):
        m.read_tools(bad)


def test_read_phases_requires_consecutive_frames(tmp_path):
    p = tmp_path / "video01-phase.txt"
    p.write_text("Frame\tPhase\n0\tPreparation\n1\tPreparation\n2\tCalotTriangleDissection\n")
    assert m.read_phases(p) == ["Preparation", "Preparation", "CalotTriangleDissection"]
    q = tmp_path / "video02-phase.txt"
    q.write_text("Frame\tPhase\n0\tPreparation\n2\tPreparation\n")
    with pytest.raises(AdapterError, match="out of order"):
        m.read_phases(q)


def test_video_splits_never_admit_videos_above_max():
    with pytest.raises(AdapterError):
        m.video_splits({"train_videos": [3, 41], "max_video": 40})
    with pytest.raises(AdapterError):
        m.video_splits({"train_videos": [3], "test_videos": [3]})
    assert m.video_splits({"train_videos": [3], "val_videos": [1], "test_videos": [5]}) == {3: "train", 1: "val"}
