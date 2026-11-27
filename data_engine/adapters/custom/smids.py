"""SMIDS adapter (registry entry smids_sperm_class, download_group smids).

Layout (verified 2026-11-27 on SMIDS.zip from Mendeley Data 6xvdhc9fyb v1, sha256 equal to the registered one; extracted
by data_engine.download, the archive deleted after its sha256 was logged), below <raw>/SMIDS/:
  Normal_Sperm/Normal_Sperm (<n>).bmp       1,021 RGB patches, n = 1..1021
  Abnormal_Sperm/Abnormal_Sperm (<n>).bmp   1,005
  Non-Sperm/Non-Sperm (<n>).bmp               974
3,000 files, all RGB BMP of varying size (672-839 distinct sizes per class); no other file and no byte-identical pair.
The names carry no subject or source-image token. No official split: every patch is official 'train'.

Labels: the class folder (adapter_args.label_values maps the three folder names to the registry natives 'normal',
'abnormal' and 'non-sperm', the class words of the record description); counts equal the record description
(1,021 / 1,005 / 974), checked on every run before any drop.

Groups (split.group_key image): near-duplicate clusters (crop_groups.near_dup_groups; the dataset authors' group reports
82 patches with an exact or near duplicate, Gul et al. 2026, PMC13706106). Measured 2026-11-27 (shift-tolerant normalised
cross-correlation at 64 x 64, shifts up to 8 px there): 97 pairs at >= 0.99 (49 pixel-identical in grey), 32 at 0.98-0.99,
50 at 0.97-0.98, then the bulk (236 at 0.96-0.97, 779 at 0.95-0.96, rising). Pairs at 0.97-0.98 are mostly the same sperm
cropped twice or with another white balance (e.g. Normal_Sperm (611) / (613), (641) / (645)), pairs at 0.96-0.97 mostly
different sperm in the same pose, and union-find chains below 0.97 (largest cluster 3 at 0.97, 44 at 0.96, 275 at 0.95).
min_score 0.97: 179 linked pairs, 2,827 groups before the conflict drop. 12 links join patches of two classes, among them
pixel copies (Abnormal_Sperm (144) = Normal_Sperm (933), (935) = (1001), (936) = (1002), Abnormal_Sperm (9) = Non-Sperm
(952)) and the same sperm cropped twice (Abnormal_Sperm (752) / Normal_Sperm (192)); a cluster whose members carry
different labels is dropped whole (skip:near_dup_label_conflict). Cached in <raw>/_derived/near_dup_xcorr.json.
"""
from __future__ import annotations

from typing import Iterator

from data_engine.adapters.core import Context
from data_engine.adapters.custom.crop_groups import class_folder_records


def iter_records(ctx: Context) -> Iterator[dict]:
    yield from class_folder_records(ctx, "smids")
