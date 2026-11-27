"""HuSHeM adapter (registry entry hushem_head_shape, download_group hushem).

Layout (verified 2026-11-27 on HuSHem.rar from Mendeley Data tt3yj2pf38 v3, sha256 equal to the registered one; extracted
by data_engine.download, the archive deleted after its sha256 was logged), below <raw>/HuSHem/:
  01_Normal/image_<NNN>.BMP      54 RGB crops, NNN = 001..054
  02_Tapered/image_<NNN>.BMP     53
  03_Pyriform/image_<NNN>.BMP    57
  04_Amorphous/image_<NNN>.BMP   52
216 files, all RGB BMP, 131 x 131 except six (131 x 127, 131 x 120, 118 x 131, 131 x 118, 131 x 124, 131 x 123); no other
file and no byte-identical pair. The names carry no patient or source-image token. No official split: every crop is
official 'train'.

Labels: the class folder (adapter_args.label_values maps the four folder names to the registry natives, i.e. the folder
name without its order prefix); counts equal the record description (54 / 53 / 57 / 52), checked on every run.

Groups (split.group_key image): near-duplicate clusters (crop_groups.near_dup_groups). Every crop is centred on one head
on a plain pink background (orientations vary: tails point down, sideways or up, so a hand rotation to one direction, as
a secondary source reports, is not apparent), so different heads correlate highly: measured 2026-11-27 at 128 x 128 with
shifts up to 16 px, at min_score 0.92 union-find already joins crops of different classes (12 links), at 0.90 it builds
a 59-crop chain; at 0.94 there are 7 links, all within one class, all pairs (among them Amorphous 042 / 043, Tapered
032 / 033 and Pyriform 031 / 032: the same head with the same background specks; the others same-class look-alikes).
min_score 0.94 is used: 209 groups. A cluster whose members sit in different class folders would be dropped whole (none
at 0.94). Cached in <raw>/_derived/near_dup_xcorr.json.
"""
from __future__ import annotations

from typing import Iterator

from data_engine.adapters.core import Context
from data_engine.adapters.custom.crop_groups import class_folder_records


def iter_records(ctx: Context) -> Iterator[dict]:
    yield from class_folder_records(ctx, "hushem")
