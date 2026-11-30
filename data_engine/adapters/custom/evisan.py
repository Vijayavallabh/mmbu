"""EVISAN adapter (registry evisan_sperm; download_group evisan): PARKED, yields nothing.

Release layout (verified 2026-11-30; member review in fetch_config evisan.extract): images/<n>.jpg and xml_file/<n>.xml for
n = 1..6000 (1200 x 936 frames; readme: the first 3,000 at 200x, the last 3,000 at 600x, an Olympus CX31; 'a continuous
video can be generated for every 1000 pictures', so six 1,000-frame sequences), Pascal VOC boxes on sperm heads with the
names 'black' (82,349) and 'white' (5,113), 2-45 boxes per frame; readme.txt. The two test videos (video/test_*.wmv) were
never extracted.
The batch-5 approval (item 6) is conditional: 'Check the XML class names and use only fully annotated frames, since labels
are partial'. The readme defines neither 'black' nor 'white', and no frame is marked as fully annotated (on frame 2001 a
dark-headed sperm with a tail has no box), so neither the label space nor the frame subset can be fixed from the release:
the registry entry carries a training_hold and an open question, and this module raises instead of guessing.
"""
from __future__ import annotations

from typing import Iterator

from data_engine.adapters.core import AdapterError, Context


def iter_records(ctx: Context) -> Iterator[dict]:
    hold = ctx.entry.get("training_hold") or {}
    raise AdapterError(f"evisan: {ctx.entry['id']} is parked (training_hold since {hold.get('since')}): "
                       f"{str(hold.get('reason', ''))[:160]}")
    yield {}                                              # pragma: no cover (makes this a generator)
