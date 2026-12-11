"""Build perceptual-hash references for decontamination (feat-012). QUARANTINE-ALLOWED MODULE.

This is the only module allowed to fetch benchmark images (docs/compliance.md sections 1-2). It downloads a
reference set into a scratch directory, hashes every image (all reference variants), writes
/home/prachh/work/mmbu/reference_hashes/<set>.npz with opaque ids and hashes only, and deletes the raw
files (scratch dir incl. its HF cache). It never extracts questions, options, labels or metadata.

  uv run python -m data_engine.decontam.build_reference_hashes --set gmai_test
  uv run python -m data_engine.decontam.build_reference_hashes --set mmbu_dev     # after feat-011 (dev access)
  uv run python -m data_engine.decontam.build_reference_hashes --set mmbu_dev --dev-dir <snapshot> --out-dir <staging>
      # one side-by-side dev snapshot (sanity/dev_access.py fetch <commit>; build_dev)
  uv run python -m data_engine.decontam.build_reference_hashes --set mmbu_dev_cf3445eb --out-dir <staging>
      # a later dev revision as a reference set of its own (DEV_REVISION_SETS; its snapshot folder only)
  uv run python -m data_engine.decontam.build_reference_hashes --set msd01_test   # after the reference-only re-fetch

Gated sets need the gate accepted on the Hub first (a human action; GMAI-MMBench is authorized in WS0 for
dedup hashes only). Official test splits of training datasets (TEST_SPLIT_SETS) are hashed the same way; the
'volumes' kind reads test volumes that data_engine.download received into a reference-only folder, and the 'images'
kind reads 2D test images that a fetch-list module received into one; the folder is deleted by hand (literal paths)
once the .npz is written and checked. build_test_split_spec builds a test-split set from an explicit spec into any
out_dir without registering it (staging, e.g. data_engine/decontam/stage_arcade_test.py). A rebuild of an installed
set goes to a staging --out-dir, is compared with the live file and installed by hand, the live file kept as
<set>.npz.prev_<date> (not matched by the '*.npz' globs that load the reference sets); --workers sets the hashing
processes. Images are decoded with Pillow's decompression-bomb limit raised for the run only (HASH_MAX_PIXELS comment).
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import io
import shutil
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

from PIL import Image

from data_engine.decontam.hashing import hash_image
from data_engine.decontam.index import RefIndex
from data_engine.guard import assert_allowed_hf_repo, assert_not_quarantined

OUT_DIR = Path("/home/prachh/work/mmbu/reference_hashes")
SCRATCH = Path("/home/prachh/work/mmbu/scratch")
DEV_DIR = Path("/home/prachh/work/mmbu/dev_quarantine")
DEV_SET = "mmbu_dev"
# Later revisions of the public dev set, each a reference set of its own beside DEV_SET (2026-12-05, data round v9.2):
# set name -> mmbu/mmbu-public commit. The organizers updated mmbu-public on 2026-11-10 (cf3445eb); DEV_SET holds our copy
# of 2026-10-03 (069da7bb), and the dev reference must cover both revisions. A revision set is hashed exactly as DEV_SET
# (build_dev) from its side-by-side snapshot folder (eval/harness_replica/sanity/dev_access.py fetch <commit>:
# DEV_DIR / 'mmbu-public@<first 12 hex digits>'), under its own set name, so the DEV_SET file stays as it is, every dedup
# pass and MSV filter recorded against it stays valid, and the new set is matched from the cached candidate signatures
# like any newly registered set. Registered here only after its .npz is in OUT_DIR (as TEST_SPLIT_SETS).
DEV_REVISION_SETS = {"mmbu_dev_cf3445eb": "cf3445ebef3544cb974ee48926554502da9efa38"}
DEV_SNAPSHOT = "mmbu-public"                             # dev_access.SNAPSHOT
IMG_EXT ={".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
DATA_EXT = {".tsv", ".parquet", ".zip", ".arrow", ".tar", ".tgz", ".gz"} | IMG_EXT
MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"BM", b"II*\x00", b"MM\x00*", b"RIFF")

# set name -> (HF repo, allow_patterns). Splits are taken whole: every image in a reference set is hashed.
# gmai_val / gmai_test rebuilt 2026-12-02 under the whole-image build's raised Pillow limit (HASH_MAX_PIXELS), with the
# user's approval of 2026-12-02 00:20 (progress.md: compliance section 1's exception, fetch, hash, delete, hashes only),
# because the 2026-11-26 builds had each left one image above Pillow's default limit unhashed. Fetched from
# OpenGVLab/GMAI-MMBench @ a8c7450a (VAL: 1 file, TEST: 11 files) into the builder's scratch folder, which the builder
# deleted: gmai_val 4,550 images / 66,593 rows (was 4,549 / 66,584), gmai_test 21,281 / 312,375 (was 21,280 / 312,357);
# unreadable 0 and over_pillow_limit 1 in each; every earlier id kept with byte-identical rows, one image added per set
# (9 and 18 rows). Staged in reference_hashes_staging/gmai_rebuild_2026-12-02/, compared with the live files and
# installed 2026-12-02 (npz sha256 4fec4b7d... / c2132252...); the previous files are kept as <set>.npz.prev_2026-12-01
# (sha256 76bdca48... / 9c7a752e...) until the v9.1 coverage round has run. Logs: logs/refhash_gmai_rebuild_2026-12-02/.
REFERENCE_SETS = {
    "gmai_val": ("OpenGVLab/GMAI-MMBench", ["*VAL*", "*val*"]),
    "gmai_test": ("OpenGVLab/GMAI-MMBench", ["*TEST*", "*test*"]),
    "ubench": ("jnirschl/uBench", ["*"]),
    "microvqa": ("jmhb/microvqa", ["*"]),
    "biomedica_eval": ("BIOMEDICA/Biomedica2025EvalSet", ["*"]),
}


# Official TEST splits of training datasets whose images also appear in other training datasets (user decision
# 2026-10-18): ChestX-Det images are renamed NIH ChestX-ray14 images, so NIH / CheXmask training must not contain
# ChestX-Det test images and ChestX-Det training must not contain NIH official test images. Hashed here (hash only,
# never trained on); the http set is fetched through the ledger download gate of its own registry entry.
#   set name -> ("http", registry id, url) | ("local", raw dir, image subdir, list file of the test image names)
#             | ("volumes", registry id, reference-only folder, volume glob): NIfTI volumes that data_engine.download
#               received into a folder no adapter path covers (fetch_config.yaml <group>.extract.into); every axial
#               slice with brain of every channel is rendered like the BraTS-family adapters render their training
#               slices (volume_slices) and hashed.
#             | ("images", registry id, reference-only folder, image glob): 2D image files that a fetch-list module
#               received into a folder no adapter path covers (e.g. data_engine/fetch_lists/arcade_test_reference.py),
#               hashed like every image set (hash_files: all reference variants) and keyed by their path below the
#               folder, because two test folders can hold equal file names.
# A set is registered here only after its .npz is in OUT_DIR (build_shards and build_msv refuse to start while a
# registered set has no .npz); build_test_split_spec builds one from its spec into a staging out_dir before that.
TEST_SPLIT_SETS = {
    "chestx_det_test": ("http", "chestx_det", "http://resource.deepwise.com/ChestX-Det/test_data.zip"),
    # NIH test = every 'Image Index' of Data_Entry not in train_val_list.txt (README: 112,120 = 86,524 + 25,596)
    "nih_cxr14_test": ("local", "/home/prachh/work/mmbu/raw/nih_chestxray14", "images", "_downloads/train_val_list.txt",
                       "_downloads/Data_Entry_2017_v2020.csv"),
    # MSD Task01 imagesTs: MSD's 266 official test cases (labels withheld) are BraTS 2016/2017 scans, and BraTS 2021
    # training (brats2021, brats2021_mgmt) re-includes the BraTS 2017-2020 cases under other names (coordinator decision
    # 2026-11-01, applying the 2026-10-18 rule). The group's training raw is released, so the approved AWS tar is
    # received once more by `data_engine.download msd_task01_braintumour --force-released`, which writes only imagesTs
    # into this folder (fetch_config.yaml msd_task01_braintumour.extract); the volumes are deleted after hashing.
    "msd01_test": ("volumes", "msd_task01_braintumour",
                   "/home/prachh/work/mmbu/raw/msd_task01_braintumour/_reference_only/msd01_test",
                   "Task01_BrainTumour/imagesTs/BRATS_*.nii.gz"),
    # ARCADE official test frames (docs/compliance.md section 4, user approval 2026-11-26): the test folders of both
    # objectives of the approved arcade.zip (Zenodo 10390295; 2 x 300 PNG frames, no annotation), range-fetched alone
    # into this reference-only folder by `uv run python -m data_engine.fetch_lists.arcade_test_reference`, hashed, then
    # deleted by hand (`... --confirm-deleted` checks it). The two objectives share re-exported frames between their
    # train and val folders, so a training frame of one objective could be a test frame of the other; measured
    # 2026-11-27 (data_engine/decontam/stage_arcade_test.py, staged in reference_hashes_staging/): no train or val frame
    # matches this set. Installed 2026-11-27 (npz sha256 8ab6b845...); ARCADE's training hold was lifted with it.
    "arcade_test": ("images", "arcade_syntax", "/home/prachh/work/mmbu/raw/arcade/_reference_only/arcade_test",
                    "arcade/*/test/images/*.png"),
    # IDRiD official testing-set images (docs/compliance.md section 4, user approval 2026-11-27): the 27 'A. Segmentation'
    # and 103 'B. Disease Grading' Set-B fundus images of the approved local archives (IEEE DataPort doi:10.21227/H25W98;
    # images only, never a groundtruth mask or a labels CSV), copied alone into this reference-only folder by
    # `uv run python -m data_engine.fetch_lists.idrid_test_reference`, hashed, then deleted (`... --confirm-deleted`
    # checks it; the receive, build and re-hash ran under the stager's earlier uncommitted code, and the download_log
    # line listing exactly the 130 members is the evidence that only testing images were read). The two parts share
    # photographs under different numbering, so a training image of one part can be a testing image of the other.
    # Measured 2026-11-27 (data_engine/decontam/stage_idrid_test.py; counts only): 3 of the 54 segmentation training
    # images and 18 of the 413 grading training images are copies (long-hash distance < 0.025) of testing images (one of
    # them a duplicate across IDRiD's own official grading split). The standard '*' rule is kept on purpose (coordinator,
    # 2026-11-27, after the independent audit): it also drops same-eye re-takes of testing eyes and about 170 other IDRiD
    # photographs of the one camera, field and mask (distance 0.2-0.275), about 44% of the grading training images; a
    # tighter set-specific cutoff would let re-takes of testing eyes into training. No image of the other colour-fundus
    # training sets matches (nearest distance >= 0.299). Installed 2026-11-27 (npz sha256 5885f69d...). IDRiD's
    # training_hold is lifted only after the merged same-eye grouping fix.
    "idrid_test": ("images", "idrid_segmentation", "/home/prachh/work/mmbu/raw/idrid/_reference_only/idrid_test",
                   "*/1. Original Images/b. Testing Set/*.jpg"),
    # Chile ear imagery database official testing images (docs/compliance.md section 4, user approval 2026-11-28): the
    # source study's 160 otoscopy testing frames (Datos/Testing/<class>/<prefix><1..40>.jpg, 40 per class) of the
    # approved local Datos.rar (figshare 11886630; images only), copied alone into this reference-only folder by
    # `uv run python -m data_engine.fetch_lists.chile_ear_test_reference`, hashed, then deleted by hand (`...
    # --confirm-deleted` checks it). A 2026 audit (PMC13152134) found a near-duplicate copy in the training images for 84
    # of the 160. Measured 2026-11-28 (data_engine/decontam/stage_chile_ear_test.py; counts only): the standard rule hits
    # 197 of the 720 training frames (78 testing frames have a training copy below long-hash distance 0.025); on the
    # compact cache it drops 46 of the 84 train clusters (448 of 678 train records) and all 3 holdout clusters (41
    # records), i.e. 49 of the 87 clusters overall. 85 testing frames have a training frame inside the adapter's own
    # near-duplicate tiers; 50 of the 87 clusters hold one, and the rule drops 49 of them (the 50th is dropped by
    # chile_ear_imagery's training_exclude, data_engine/fetch_lists/chile_ear_test_neardup.json). No hit in
    # otitismediakpj_diagnosis (nearest distance >= 0.399) or in a 40-record sample of every other compact cache.
    # Installed 2026-11-28 (npz sha256 86a94d2d...). chile_ear_imagery enters training only after the dedup against
    # this set.
    "chile_ear_test": ("images", "chile_ear_imagery",
                       "/home/prachh/work/mmbu/raw/chile_ear/_reference_only/chile_ear_test",
                       "Datos/Testing/*/*.jpg"),
    # RAM-W600 and RAM-H1200-v1 official validation and test images (docs/compliance.md section 4, user approval
    # 2026-11-28): RAM-W600 BoneSegmentation images of the segmentation validation / test identifiers (69 + 124, 38 of
    # them EXT_* external-centre images) and JointLocationDetection images of the erosion validation / test identifiers
    # (81 + 160); RAM-H1200-v1 Segmentation/{val,test} hand radiographs (140 + 267). Images only (no mask, score file or
    # joint crop), fetched read-only at the pinned revisions (98af1c15 / 4fd528bb) from the gated Hugging Face
    # repositories into this reference-only folder by `uv run python -m data_engine.fetch_lists.ram_test_reference`,
    # hashed, then deleted by hand (`... --confirm-deleted` checks it); one set of 841 images keyed by <release>/<repo
    # path>. The releases store a shared radiograph at different framings (RAM-W600 a wrist crop at the native 0.15
    # mm/pixel, RAM-H1200 the whole hand at ~0.175 mm/pixel, left hands mirrored), which whole-image hashes cannot link,
    # and RAM-W600 stores some radiographs under two patient identifiers as shifted crops: while the images were on disk,
    # data_engine/decontam/stage_ram_test.py matched them crop-tolerantly (2026-11-28; counts only) and wrote the drop
    # list data_engine/registry/ram_test_drop.json: 66 RAM-W600 and 32 RAM-H1200 patient groups, i.e. 127 of 261
    # ram_w600_wrist_bones, 1,400 of 3,136 ram_w600_erosion_score, 182 of 793 ram_h1200_hand_bones, 3,094 of 13,481
    # ram_h1200_erosion_score and 2,912 of 12,688 ram_h1200_jsn_score records. This set's standard rule also drops 3
    # RAM-W600 and 22 RAM-H1200 groups that the list does not hold (30 RAM-H1200 test radiographs are byte copies of
    # RAM-H1200 training radiographs filed under other patient numbers); no hit outside the RAM caches (fracatlas,
    # grazpedwri_dx, rsna_bone_age_2017, a 40-record sample of every compact cache). Installed 2026-11-28 (npz sha256
    # 7aa3a51a...). The RAM entries enter training only after the drop list is applied and the dedup against this set.
    "ram_test": ("images", "ram_w600_wrist_bones", "/home/prachh/work/mmbu/raw/ram_reference/_reference_only/ram_test",
                 "*/*/*/*.bmp"),
    # FETAL_PLANES_DB official test images (docs/compliance.md section 4, user approval 2026-11-28): the 5,271 images
    # whose 'Train ' value is '0 ' in FETAL_PLANES_DB_data.csv (896 patients; images only, never a label column), read from
    # the approved archive FETAL_PLANES_ZENODO.zip (Zenodo 3904280, bytes / sha256 / md5 of the 2026-10-11 download) into
    # this reference-only folder by `uv run python -m data_engine.fetch_lists.fpdb_test_reference`, hashed, then deleted
    # by hand (`... --confirm-deleted` checks it). The FOCUS four-chamber set and the fetal head biometry set re-annotate
    # FETAL_PLANES_DB images from both partitions under new file names; matching training images are dropped, and both
    # sets enter training only after the dedup against this set. Staged 2026-11-28 by the coordinator: build 755 s,
    # check rows_equal (5,271 images re-hashed; 3,837 with 9 rows, 1,434 with 16 incl. depad), the 5,271 staged files
    # removed and confirmed; npz sha256 202605325e82ddafe183e6152256c9c236d5cc6927a7997965538d91f47fb170. Sampled overlap
    # (counts only): no hit in the sampled caches; nearest distance 0.2991.
    "fpdb_test": ("images", "fetal_planes_db_plane",
                  "/home/prachh/work/mmbu/raw/fetal_planes_db/_reference_only/fpdb_test", "Images/*.png"),
    # CORN-Pro (CORN-4) official test images (docs/compliance.md section 4, user approval 2026-12-01): the 224 images of
    # the release's test folders (subsets_for_CNs_and_LCs_seg/test/images_CNsLCs and subsets_for_SCs_seg/test/images_SCs,
    # CORN_Pro(<subset>)_0449.._0560, 112 per subset; images only, never a mask), read from the approved archive
    # CORN-Pro.zip (Zenodo 14263883; bytes / sha256 / md5 of the 2026-11-30 placement) into this reference-only folder
    # by `uv run python -m data_engine.fetch_lists.corn_pro_test_reference`, hashed, then deleted by hand (`...
    # --confirm-deleted` checks it). The release's training folders hold byte copies of official test images (4 SC
    # images, corn_pro_ccm_cells adapter_args.training_exclude) and re-encoded ones. Measured 2026-12-01
    # (data_engine/decontam/stage_corn_pro_test.py; counts only): the standard rule hits 18 of the 718 cached
    # corn_pro_ccm_cells training records (all CNsLCs: 18 test images have a training copy at long-hash distance 0, and
    # every other record lies at 0.40 or more), so build_shards drops 18 and keeps 700; the 4 excluded byte copies, the
    # positive control, hit at distance 0. No hit in ccm_seg_nerve_plexus (nearest distance >= 0.414) or in a 40-record
    # sample of every other compact cache. Installed 2026-12-01 (npz sha256 dd9bbfb0...). corn_pro_ccm_cells enters
    # training only after the dedup against this set.
    "corn_pro_test": ("images", "corn_pro_ccm_cells",
                      "/home/prachh/work/mmbu/raw/corn_pro/_reference_only/corn_pro_test",
                      "subsets_*/test/images_*/*.png"),
    # SARS-CoV-2 CT-scan dataset official test images (docs/compliance.md section 4, user approval 2026-12-01): the 496
    # files of the authors' test list imdsTest_SARS.mat (github.com/Plamen-Eduardo/xDNN-SARS-CoV-2-CT-Scan @ 54548dec,
    # the preprint's 20% split: 250 COVID and 246 non-COVID slices; images only), copied from the approved Kaggle release
    # (plameneduardo/sarscov2-ctscan-dataset version 2; archive sha256 in raw/sars_cov2_ct/download_log.jsonl) into this
    # reference-only folder by `uv run python -m data_engine.fetch_lists.sars_cov2_ct_test_reference`, hashed, then
    # deleted by hand (`... --confirm-deleted` checks it). The authors split slices, not patients, so the training list
    # holds other slices of the test patients; build_shards drops the sars_cov2_ct near-duplicate groups that match this
    # set, and sars_cov2_ct enters training only after that dedup. Measured 2026-12-01
    # (data_engine/decontam/stage_sars_cov2_ct_test.py; counts only): 4,464 rows (raw, depad and the 7 dihedral rows of
    # raw per image; no image is padded, so depad equals raw). The standard rule hits 127 of the 1,975 sars_cov2_ct
    # training records (84 COVID, 43 non-COVID): 124 match a test image of their own class (long-hash distance 0.06 to
    # 0.275, or the near-exact rule for 6), and 3 COVID records match non-COVID test images by the near-exact rule
    # alone (necessarily other patients, so false positives, dropped all the same); no test image has a training copy
    # below distance 0.025. build_shards therefore drops 108 of the 1,711 near-duplicate groups, i.e. 171 records (122
    # COVID, 49 non-COVID), and keeps 1,804. The positive control, the 9 training-list files that the adapter drops unread
    # as size twins of test images, hits once, at distance 0 (Covid 134, the byte copy of test image Covid 135). No hit in
    # the 10 other cached chest CT entries (25,867 records, nearest distance 0.380) or in a 40-record sample of every
    # compact cache (16,518 records of 414 caches, nearest distance 0.353). Installed 2026-12-01 (npz sha256 9fa9c309...).
    "sars_cov2_ct_test": ("images", "sars_cov2_ct",
                          "/home/prachh/work/mmbu/raw/sars_cov2_ct/_reference_only/sars_cov2_ct_test", "*/*.png"),
    # Tang 2019 official hold-out test tiles (docs/compliance.md section 4, user approval 2026-12-06; user ruling
    # 2026-12-04 'Exclude 2 slides + hash'): the 10,873 JPEG tiles tiles/hold-out/<WSI>/<WSI>_<row>_<col>.jpg_<k>.jpg of
    # the release's 10 Phase III hold-out WSIs in the approved Tiles.zip (Zenodo 1470797; images only, never
    # tiles/hold-out.csv), range-fetched alone into this reference-only folder by `uv run python -m
    # data_engine.fetch_lists.tang2019_test_reference`, hashed, then deleted by hand (`... --confirm-deleted` checks it).
    # Tang 2019 and the 17 UC Davis slides of Wong 2022 share the research groups, the UC Davis ADRC brain bank and the
    # 4G8 stain, so a training image of either entry could copy a Tang hold-out tile. tang2019_amyloid_plaques and
    # wong2022_amyloid_consensus enter training only after the dedup against this set. Staged 2026-12-10
    # (data_engine/decontam/stage_tang2019_test.py; counts only): 97,857 rows (raw, depad and the 7 dihedral rows of raw
    # per tile; no tile needed a de-padding crop; 0 unreadable); all 10,873 tiles re-hashed equal to their rows before
    # they were deleted. The standard rule hits none of the 50,728 cached tang2019_amyloid_plaques records (nearest
    # distance 0.350) or the 8,096 wong2022_amyloid_consensus records (7,658 train, 438 holdout; nearest 0.362), and none
    # in a 40-record sample of every compact cache (18,438 records of 462 caches, nearest 0.332). Installed 2026-12-10
    # (npz sha256 59176792...; stage_tang2019_test check again before the copy: exactly the 10,873 hold-out tile ids of
    # the central directory, every variant). build_shards' record path with this set alone (stage_tang2019_test left)
    # keeps all 50,728 tang2019 training records (28 WSIs) and all 7,658 wong2022 training records (13 WSIs).
    "tang2019_test": ("images", "tang2019_amyloid_plaques",
                      "/home/prachh/work/mmbu/raw/tang2019_plaques/_reference_only/tang2019_test",
                      "tiles/hold-out/*/*.jpg"),
    # Tryp official test frames (docs/compliance.md section 4, user approval 2026-12-06; user ruling 2026-12-04
    # 'Hash test frames'): the 612 JPEG frames Tryp/positive_images/test/images/positive_video_<NNN>_<frame>.jpg of the
    # approved Tryp.zip (figshare 22825787 v1; images only, never the label files or test.json), range-fetched alone
    # into this reference-only folder by `uv run python -m data_engine.fetch_lists.tryp_test_reference`, hashed, then
    # deleted by `uv run python -m data_engine.decontam.stage_tryp_test delete` (exact re-hash first; the receiver's
    # `--confirm-deleted` checks it). Tryp's official partition is by frame, not by video: 85 of its 88 training videos
    # also give frames to the test partition, so a training frame can be a near-copy of a test frame.
    # tryp_trypanosome_dic and tryp_trypanosome_phase enter training only after the dedup against this set. Staged
    # 2026-12-10 (data_engine/decontam/stage_tryp_test.py; counts only): 5,706 rows (raw, depad and the 7 dihedral rows of
    # raw per frame, and 9 overlay-suppressed rows more for the 22 frames with overlay-coloured pixels; no frame needed a
    # de-padding crop; 0 unreadable); all 612 frames re-hashed equal to their rows before they were deleted. Installed
    # 2026-12-10 (npz sha256 1a1cc007...; stage_tryp_test check again before the copy: exactly the 612 received ids,
    # every variant). build_shards' record path with this set alone (stage_tryp_test left; whole-video drops): of the 361
    # tryp_trypanosome_dic training records 347 frames hit and all 26 videos are dropped (0 kept; 34 test frames have a
    # training copy below long-hash distance 0.025); of the 1,377 tryp_trypanosome_phase training records 1,209 hit and 50
    # of 53 videos are dropped (1,374 records; 3 kept, one per remaining video; 81 test frames have a training copy below
    # 0.025; staged overlap, logs/tryp_test_overlap.json). No hit outside the two Tryp caches in a 40-record sample of
    # every compact cache (18,438 records of 462 caches; the 68 hits are all Tryp records); no other registry training
    # entry with a trypanosome label has a cache (ptb_thin_smear_parasites).
    "tryp_test": ("images", "tryp_trypanosome_dic",
                  "/home/prachh/work/mmbu/raw/tryp/_reference_only/tryp_test",
                  "Tryp/positive_images/test/images/*.jpg"),
}
# 'volumes' rendering. The window is one per channel over the brain (non-zero) voxels at the middle of the BraTS
# adapters' per-volume draws (lo ~ U(0, 1), hi ~ U(99, 99.9) percentiles): the long hash tolerates the rest of the draw
# range and the generic per-slice MRI window (checked on BraTS 2021 volumes against the cached BraTS and MSD Task01
# training slices of the same scans). Slices with fewer brain pixels than VOLUME_MIN_BRAIN are not hashed (0.1% of the
# cached BraTS 2021 training slices have fewer; a case is dropped on any one hit, and it has up to 48 slices).
VOLUME_WINDOW = (0.5, 99.45)
VOLUME_MIN_BRAIN = 500
VOLUME_WORKERS = 8
# Rotation / flip variants (hashing.DIHEDRAL, user approval 2026-11-26): every reference image gets the 7 non-identity
# dihedral transforms. 'volumes' sets are our own renders (never padded, never overlaid), so only their raw slice is
# transformed; image sets from benchmark files also transform the de-padded and de-overlaid bases (hashing.DIHEDRAL_BASES).
VOLUME_DIHEDRAL_BASES = ("raw",)

# Per-reference-set match rules (data_engine.decontam.index.RefIndex.match). A set not listed here uses the standard
# rule: near-exact 64-bit hashes (pHash <= P_EXACT and dHash <= D_EXACT) or long-hash normalized Hamming <= LONG_T
# (>= 1 - LONG_T: an intensity-inverted copy). A listed set replaces it with {"long_t": <cutoff>, "near_exact": bool}.
#   msd01_test (user approval 2026-11-26): MSD Task01 imagesTs vs BraTS-family training slices are atlas-registered,
#     skull-stripped brains whose 64-bit hashes and long hashes collide at the standard rule for different scans of
#     different patients (it would drop 1,077 / 1,251 BraTS 2021, 314 / 577 BraTS-MGMT, 346 / 368 MSD Task01 cases and
#     90 / 98 BraTS MSV holdout cases). The 2026-11-01 calibration on TRAINING data only (BraTS 2021 vs MSD Task01
#     training scans of the same patients, data_engine/fetch_lists/brain_tumour_msd01_match.json) puts true copies at
#     long-hash distance <= 0.12 and different scans above it; at 0.12 the long hash alone isolates the ~75 BraTS 2021
#     cases that are MSD test scans (TCGA-LGG and 'Collection 4' cases). Long hash only, both polarities.
#     Recalibrated 2026-11-26 with the dihedral rows (same pseudo-reference method: volume_slices renders of the 262
#     BraTS 2021 training volumes that are MSD Task01 training scans, raw + depad + 7 dihedral rows of the raw slice,
#     1,254,357 rows; candidates = cached BraTS 2021 / MSD Task01 training records): at 0.12 the case-level false
#     positives are unchanged (BraTS 0 / 989 negative cases, MSD 29 / 106, as without the dihedral rows) and all 262
#     positive cases are hit; 0.15 adds 2 BraTS false positives. Cutoff kept at 0.12, dihedral rows included.
#   '*' (every other set; user approval 2026-11-26 of the dihedral variants with a recalibrated cutoff): with ~6x more
#     rows per reference image the standard 0.28 cutoff raises the false-positive rate, so the cutoff is recalibrated
#     on TRAINING images only (40 compact caches across CT, MRI, X-ray, mammography, ultrasound, dermoscopy, endoscopy,
#     fundus, OCT, histology, cytology, microscopy, EM, surgical video; 5,698 benchmark-style copies as pseudo-references
#     vs 5,705 other training images of the same datasets: 1,058,309 hard-negative pairs). False-positive rate (pair
#     level, same dataset) at the old rule without dihedral rows: 5.70e-4 (candidate level 3.94%); with dihedral rows
#     at 0.28: 6.59e-4 (4.10%); at 0.275: 5.26e-4 (3.47%). Long-hash distances between two hashes are always even
#     multiples of 1/1023 (511 bits set in every hash), so 0.275 admits distances <= 280/1023. Recall of non-rotated
#     copies 0.816 (old 0.818), of rotated / flipped copies 0.802 (old 0.0). Near-exact rule unchanged.
# Candidate-side de-padded hash (hashing.candidate_hashes, 2026-11-26): a candidate's de-padded crop is matched with a
# stricter long-hash cutoff (capped below each set's own) and without the near-exact rule. Calibrated 2026-11-26 on the
# same training-only pairs as '*' (5,698 benchmark-style copies, 70% padded to 512; 1,058,309 hard-negative pairs):
# without the de-padded hash, recall on padded copies 0.740 (all copies 0.816), hard-negative FP 5.26e-4 (candidate level
# 3.47%); with it at 0.12: padded 0.839 (all 0.886), FP 5.54e-4 (3.56%). Looser caps add recall slowly but FP fast
# (0.14: 0.851 / 6.04e-4; 0.20: 0.869 / 1.31e-3; 0.275: 0.887 / 3.80e-3).
CANDIDATE_DEPAD_RULE: dict = {"long_t": 0.12, "near_exact": False,
                              "provenance": "calibration 2026-11-26 on training images only"}
SET_MATCH_RULES: dict[str, dict] = {
    "*": {"long_t": 0.275, "near_exact": True,
          "provenance": "user approval 2026-11-26 (dihedral variants); calibration 2026-11-26 on training images only"},
    "msd01_test": {"long_t": 0.12, "near_exact": False,
                   "provenance": "user approval 2026-11-26; calibration 2026-11-01 on training data, re-checked with "
                                 "the dihedral rows 2026-11-26 (progress.md)"},
}


def volume_slices(path: Path, window=VOLUME_WINDOW, min_brain: int = VOLUME_MIN_BRAIN) -> Iterator[tuple[str, Image.Image]]:
    """(key, 8-bit grayscale image) for every axial slice with >= min_brain brain (non-zero) pixels of every channel of
    one NIfTI volume (3D, or 4D with the channels last), rendered as data_engine.adapters.custom.brats2021 renders its
    training slices: reoriented to RAS (nibabel io_orientation), radiological display, square pixels, one window per
    channel over its brain voxels at the percentiles `window`, mapped to 8 bits by brats2021.to_uint8. Keys are
    '<file name>:c<channel>:z<slice>'."""
    import nibabel as nib
    import numpy as np
    from data_engine.adapters.custom.brats2021 import canonical_zooms, display, resize, square_shape, to_uint8
    img = nib.load(str(path))
    ornt = nib.orientations.io_orientation(img.affine)
    data = np.asarray(nib.orientations.apply_orientation(np.asanyarray(img.dataobj), ornt), np.float32)
    if data.ndim == 3:
        data = data[..., None]
    if data.ndim != 4:
        raise ValueError(f"{path.name}: not a 3D or 4D volume (shape {data.shape})")
    zooms = canonical_zooms(img.header.get_zooms()[:3], ornt)
    shape = square_shape((data.shape[1], data.shape[0]), zooms[1], zooms[0])     # display rows run along y
    for c in range(data.shape[3]):
        v = data[..., c]
        brain = v[v != 0]
        if brain.size == 0:
            continue
        lo, hi = (float(np.percentile(brain, q)) for q in window)
        hi = hi if hi > lo else lo + 1.0
        for z in range(v.shape[2]):
            s = np.ascontiguousarray(display(v[:, :, z]))
            if int(np.count_nonzero(s)) < min_brain:
                continue
            yield f"{path.name}:c{c}:z{z}", Image.fromarray(to_uint8(resize(s, shape, nearest=False), lo, hi))


def _hash_volume(job: tuple[str, str]) -> tuple[list[tuple], dict]:
    set_name, path = job
    rows, st = [], Counter()
    try:
        for key, im in volume_slices(Path(path), VOLUME_WINDOW, VOLUME_MIN_BRAIN):
            st["images"] += 1
            rid = _opaque(set_name, key)
            rows += [(set_name, rid, variant, ph, dh, lh)
                     for variant, ph, dh, lh in hash_image(im, reference=True, dihedral_bases=VOLUME_DIHEDRAL_BASES)]
    except Exception:                                    # a volume that cannot be read is counted (and reviewed)
        st["unreadable"] += 1
    return rows, dict(st)


def hash_volumes(set_name: str, files: list[Path], workers: int | None = None) -> tuple[list[tuple], dict]:
    """Hash rows of every rendered slice (volume_slices) of every volume, all reference variants."""
    workers = VOLUME_WORKERS if workers is None else workers
    jobs = [(set_name, str(f)) for f in sorted(files)]
    if workers > 1 and len(jobs) > 1:
        from data_engine.adapters.custom.brats2021 import mp_context       # fork, or forkserver beside other threads
        with ProcessPoolExecutor(workers, mp_context=mp_context()) as ex:
            results = list(ex.map(_hash_volume, jobs, chunksize=1))
    else:
        results = [_hash_volume(j) for j in jobs]
    rows, st = [], Counter()
    for r, s in results:
        rows += r
        st.update(s)
    return rows, {"files": len(files), "images": st["images"], "unreadable": st["unreadable"]}


def build_test_split(set_name: str, scratch_root: Path = SCRATCH, out_dir: Path = OUT_DIR,
                     workers: int | None = None) -> dict:
    return build_test_split_spec(set_name, TEST_SPLIT_SETS[set_name], scratch_root, out_dir, workers=workers)


def build_test_split_spec(set_name: str, spec: tuple, scratch_root: Path = SCRATCH, out_dir: Path = OUT_DIR,
                          workers: int | None = None) -> dict:
    """Build the test-split reference set `set_name` from an explicit TEST_SPLIT_SETS-style spec into
    out_dir/<set_name>.npz. TEST_SPLIT_SETS is neither read nor changed, so a set can be staged in another out_dir and
    registered once its .npz is installed. workers: hashing processes (None: HASH_WORKERS / VOLUME_WORKERS)."""
    kind, *spec = spec
    if kind == "http":
        import urllib.request
        from data_engine.registry.ledger import assert_download_allowed
        ds_id, url = spec
        assert_download_allowed(ds_id, url)
        scratch = scratch_root / f"refhash_{set_name}"
        try:
            scratch.mkdir(parents=True, exist_ok=True)
            archive = scratch / "data.zip"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mmbu-refhash"}), timeout=600) as r, \
                    open(archive, "wb") as f:
                shutil.copyfileobj(r, f)
            rows, stats = hash_files(set_name, [archive], workers=workers)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)   # test images never persist
        src = url
    elif kind == "volumes":
        ds_id, folder, pattern = spec
        root = Path(folder)
        assert_not_quarantined(root)
        files = sorted(root.glob(pattern))
        if not files:
            raise FileNotFoundError(f"{set_name}: no volume matches {root}/{pattern}; receive them first with "
                                    f"`uv run python -m data_engine.download {ds_id} --force-released`")
        rows, stats = hash_volumes(set_name, files, workers=workers)
        src = f"{root}/{pattern} (registry {ds_id}; delete the folder once the .npz is checked)"
    elif kind == "images":
        ds_id, folder, pattern = spec
        root = Path(folder)
        assert_not_quarantined(root)
        files = sorted(p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in IMG_EXT)
        if not files:
            raise FileNotFoundError(f"{set_name}: no image matches {root}/{pattern}; receive the official test images "
                                    f"of registry {ds_id} into that folder first (the set's TEST_SPLIT_SETS comment)")
        rows, stats = hash_files(set_name, files, workers=workers, root=root)
        src = f"{root}/{pattern} (registry {ds_id}; delete the folder once the .npz is checked)"
    elif kind == "local":
        import csv
        raw, sub, trainval, table = (Path(spec[0]), spec[1], spec[2], spec[3])
        keep = {ln.strip() for ln in (raw / trainval).read_text().splitlines() if ln.strip()}
        with open(raw / table, newline="") as f:
            names = sorted(r["Image Index"] for r in csv.DictReader(f) if r["Image Index"] not in keep)
        listfile = f"{table} minus {trainval}"
        files = [raw / sub / n for n in names if (raw / sub / n).is_file()]
        rows, stats = hash_files(set_name, files, workers=workers)
        stats["listed"] = len(names)
        src = f"{raw}: {listfile}"
    else:
        raise ValueError(f"{set_name}: unknown test-split kind {kind!r}")
    RefIndex.from_rows(rows).save(out_dir / f"{set_name}.npz")
    return {"set": set_name, "source": src, "rows": len(rows), **stats}


def _opaque(set_name: str, key: str) -> str:
    return hashlib.sha1(f"{set_name}::{key}".encode()).hexdigest()[:16]


def _open(data: bytes, errors: Counter | None = None) -> Image.Image | None:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except Exception as e:       # non-image payloads are skipped (counted by the caller; errors: by exception class)
        if errors is not None:
            errors[type(e).__name__] += 1
        return None


def _image_payloads(v, depth: int = 0):
    """Image bytes nested anywhere in a cell: {"bytes": ...} structs, raw bytes, or lists of either."""
    if depth > 4 or v is None:
        return
    if isinstance(v, (bytes, bytearray)):
        if bytes(v[:4]).startswith(MAGIC) or bytes(v[:3]) == b"\xff\xd8\xff":
            yield bytes(v)
    elif isinstance(v, dict):
        if isinstance(v.get("bytes"), (bytes, bytearray)):
            yield bytes(v["bytes"])
        else:
            for x in v.values():
                yield from _image_payloads(x, depth + 1)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _image_payloads(x, depth + 1)


def _table_batches(path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if path.suffix.lower() == ".parquet":
        yield from pq.ParquetFile(path).iter_batches(batch_size=128)
        return
    with open(path, "rb") as f:
        try:
            reader = pa.ipc.open_stream(f)
        except pa.ArrowInvalid:
            f.seek(0)
            reader = pa.ipc.open_file(f)
            for i in range(reader.num_record_batches):
                yield reader.get_batch(i)
            return
        yield from reader


def _table_image_bytes(path: Path):
    offset = 0
    for batch in _table_batches(path):
        for col, values in batch.to_pydict().items():
            for i, v in enumerate(values):
                for j, data in enumerate(_image_payloads(v)):
                    yield col, offset + i, j, data
        offset += batch.num_rows


def table_schema(path: Path) -> list[str]:
    """Column names and Arrow types only (never cell contents), to locate image columns."""
    batch = next(iter(_table_batches(path)), None)
    return [] if batch is None else [f"{f.name}: {f.type}" for f in batch.schema]


def iter_images(path: Path, errors: Counter | None = None) -> Iterator[tuple[str, Image.Image | None]]:
    """(key, image) for every image inside one downloaded file; image None when it cannot be decoded (errors, if
    given, counts those by exception class: no content)."""
    suf = path.suffix.lower()
    if suf in IMG_EXT:
        yield path.name, _open(path.read_bytes(), errors)
    elif suf == ".tsv":                                  # VLMEval format: base64 'image' column
        import csv
        csv.field_size_limit(sys.maxsize)
        with open(path, newline="") as f:
            for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
                val = row.get("image") or ""
                if not val or len(val) < 64:             # references to other rows' images carry no pixels
                    continue
                payloads = [val]
                if val.startswith("["):
                    import ast
                    payloads = ast.literal_eval(val)
                for j, b64 in enumerate(payloads):
                    yield f"{path.name}:{row.get('index', i)}:{j}", _open(base64.b64decode(b64), errors)
    elif suf in (".parquet", ".arrow"):
        for col, row_i, j, data in _table_image_bytes(path):
            yield f"{path.name}:{col}:{row_i}:{j}", _open(data, errors)
    elif suf in (".tar",) or path.name.endswith((".tar.gz", ".tgz")):
        import tarfile
        with tarfile.open(path) as t:
            for m in t.getmembers():
                if m.isfile() and Path(m.name).suffix.lower() in IMG_EXT:
                    yield f"{path.name}:{m.name}", _open(t.extractfile(m).read(), errors)
    elif suf == ".zip":
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if Path(name).suffix.lower() in IMG_EXT:
                    yield f"{path.name}:{name}", _open(z.read(name), errors)


HASH_WORKERS = 12                    # worker processes for image hashing (each reference image: up to ~25 variants)
HASH_BATCH = 384
# Pillow refuses to open, and to crop, an image of more than 2 x Image.MAX_IMAGE_PIXELS pixels (its decompression-bomb
# guard, about 179 megapixels by default), and a benchmark item can be one whole tissue image: the 2026-11-26 builds of
# gmai_val and gmai_test each counted one such image unreadable and hashed neither (the 2026-12-01 crop-match run read
# both under its raised limit). hash_files, the whole-image build of every set, therefore decodes and hashes with the
# limit raised to HASH_MAX_PIXELS, the crop-match run's limit, for its run only: raised_pillow_limit restores it
# afterwards, also on an error, and the hashing workers get the same limit (hashing.depad crops every reference image,
# and a worker started by forkserver would import Pillow with its default). over_pillow_limit counts the images above
# the limit in force before the run (the ones it refuses); unreadable_reasons counts unreadable images by exception
# class (no content).
HASH_MAX_PIXELS = 1_000_000_000      # largest image a run decodes (3 GB as RGB); larger ones stay unreadable


@contextlib.contextmanager
def raised_pillow_limit(max_pixels: int) -> Iterator[int | None]:
    """Pillow's decompression-bomb limit raised for the block only, so that images of up to max_pixels pixels open
    (Pillow refuses above 2 x Image.MAX_IMAGE_PIXELS); a higher limit, or none (None), is kept. Restored afterwards,
    also on an error. Yields the limit in force before the block."""
    before = Image.MAX_IMAGE_PIXELS
    try:
        if before is not None:
            Image.MAX_IMAGE_PIXELS = max(before, max_pixels // 2)
        yield before
    finally:
        Image.MAX_IMAGE_PIXELS = before


def _set_pillow_limit(limit: int | None) -> None:
    """Hashing-worker initializer: the run's raised limit (a worker started by forkserver imports Pillow afresh)."""
    Image.MAX_IMAGE_PIXELS = limit


def _hash_ref(job: tuple[str, Image.Image]) -> tuple[str, list[tuple]]:
    rid, im = job
    return rid, hash_image(im, reference=True)


def hash_files(set_name: str, files: list[Path], workers: int | None = None, root: Path | None = None
               ) -> tuple[list[tuple], dict]:
    """Hash rows (all reference variants) of every image inside `files`, in file / member order (deterministic);
    images are decoded here and hashed in a process pool, under Pillow's limit raised to HASH_MAX_PIXELS for this run
    only (comment above). root: an image FILE is keyed (opaque id) by its path below root instead of its name, so equal
    names in two folders are both hashed (by name, the second would be skipped)."""
    workers = HASH_WORKERS if workers is None else workers
    rows, stats = [], {"files": len(files), "images": 0, "unreadable": 0, "over_pillow_limit": 0}
    reasons: Counter = Counter()
    seen = set()

    def jobs(before: int | None):
        for f in sorted(files):
            for key, im in iter_images(f, reasons):
                if root is not None and Path(f).suffix.lower() in IMG_EXT:
                    key = Path(f).relative_to(root).as_posix()
                if im is None:
                    stats["unreadable"] += 1
                    continue
                rid = _opaque(set_name, key)
                if rid in seen:
                    continue
                seen.add(rid)
                stats["images"] += 1
                if before is not None and im.width * im.height > 2 * before:
                    stats["over_pillow_limit"] += 1
                yield rid, im

    def emit(results):
        for rid, hashed in results:
            rows.extend((set_name, rid, variant, ph, dh, lh) for variant, ph, dh, lh in hashed)

    with raised_pillow_limit(HASH_MAX_PIXELS) as before:
        if workers <= 1:
            emit(_hash_ref(j) for j in jobs(before))
        else:
            from data_engine.adapters.custom.brats2021 import mp_context      # fork, or forkserver beside other threads
            with ProcessPoolExecutor(workers, mp_context=mp_context(), initializer=_set_pillow_limit,
                                     initargs=(Image.MAX_IMAGE_PIXELS,)) as ex:
                batch = []
                for job in jobs(before):
                    batch.append(job)
                    if len(batch) >= HASH_BATCH:
                        emit(ex.map(_hash_ref, batch, chunksize=8))
                        batch = []
                if batch:
                    emit(ex.map(_hash_ref, batch, chunksize=8))
    stats["unreadable_reasons"] = dict(sorted(reasons.items()))
    return rows, stats


def build_hf(set_name: str, scratch_root: Path = SCRATCH, out_dir: Path = OUT_DIR, workers: int | None = None) -> dict:
    from huggingface_hub import snapshot_download
    repo, patterns = REFERENCE_SETS[set_name]
    assert_allowed_hf_repo(repo, purpose="reference")
    scratch = scratch_root / f"refhash_{set_name}"
    try:
        local = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=scratch / "data",
                                       cache_dir=scratch / "cache"))
        files = [p for p in local.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXT]
        rows, stats = hash_files(set_name, files, workers=workers)
        if stats["images"] == 0:                     # diagnostics: file types and column schemas only, no content
            stats["file_types"] = sorted({p.suffix.lower() or p.name for p in local.rglob("*") if p.is_file()})
            stats["schemas"] = {p.name: table_schema(p) for p in files if p.suffix.lower() in (".parquet", ".arrow")}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)       # raw benchmark files never persist
    RefIndex.from_rows(rows).save(out_dir / f"{set_name}.npz")
    return {"set": set_name, "repo": repo, "rows": len(rows), **stats}


def dev_revision_dir(set_name: str) -> Path:
    """The side-by-side snapshot folder of a DEV_REVISION_SETS set (dev_access.snapshot_dir(commit))."""
    return DEV_DIR / f"{DEV_SNAPSHOT}@{DEV_REVISION_SETS[set_name][:12]}"


def build_dev(out_dir: Path = OUT_DIR, dev_dir: Path | None = None, workers: int | None = None,
              set_name: str = DEV_SET) -> dict:
    """mmbu_dev from dev_dir: the whole quarantine (default) or one snapshot folder in it (--dev-dir; 2026-12-04: a
    side-by-side snapshot of a newer revision, eval/harness_replica/sanity/dev_access.py fetch <commit>). Image files are
    keyed by name, so a whole-quarantine build over two snapshots would keep the first copy of each name: refused.
    set_name a DEV_REVISION_SETS set (2026-12-05): that revision's snapshot folder only (dev_revision_dir), hashed the
    same way under its own set name into <set_name>.npz."""
    if set_name != DEV_SET:
        if set_name not in DEV_REVISION_SETS:
            raise SystemExit(f"{set_name}: not the dev set or a dev revision set ({sorted(DEV_REVISION_SETS)})")
        want = dev_revision_dir(set_name)
        if dev_dir is not None and Path(dev_dir).resolve() != want.resolve():
            raise SystemExit(f"{set_name}: hashed only from its own snapshot folder {want}")
        dev_dir = want
    dev_dir = DEV_DIR if dev_dir is None else dev_dir
    assert_not_quarantined(dev_dir)                      # allowed for this module; logged to dev_access.log
    dev_dir, quarantine = Path(dev_dir).resolve(), DEV_DIR.resolve()
    if dev_dir != quarantine and quarantine not in dev_dir.parents:
        raise SystemExit("mmbu_dev: the dev directory must be the dev quarantine or a folder inside it")
    if dev_dir == quarantine:
        snaps = [p for p in quarantine.iterdir() if (p / ".cache" / "huggingface").is_dir()]
        if len(snaps) > 1:
            raise SystemExit(f"mmbu_dev: {len(snaps)} dev snapshots in the quarantine; name one with --dev-dir")
    if not dev_dir.is_dir():
        raise SystemExit(f"{set_name}: no snapshot folder {dev_dir} (dev_access.py fetch <commit> first)")
    files = [p for p in dev_dir.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXT]
    rows, stats = hash_files(set_name, files, workers=workers)
    RefIndex.from_rows(rows).save(out_dir / f"{set_name}.npz")
    return {"set": set_name, "rows": len(rows), **stats}


# ---- crop-match mode (local perceptual hashes) ---------------------------------------------------------------------
# A training entry whose records are crops of images that a benchmark may show whole and at another scale cannot be
# decontaminated with whole-image hashes (registry lizard: 256 px patches of 738-2,145 px regions cut at 20x from
# DigestPath tissue images of about 5000 x 5000 px; GMAI-MMBench lists DigestPath items). crop_match_hf fetches a
# REFERENCE_SETS set exactly as build_hf does (guarded, reference purpose, into a scratch folder deleted in a finally),
# reduces every image to local perceptual hashes (data_engine/decontam/crop_match.py features: the pHash construction on
# keypoint windows, with the keypoints' position and size), matches them hash to hash, in this run, against a query file
# of TRAINING-side features (e.g. data_engine/decontam/lizard_crop_check.py query), and returns only the training-side
# result: per query region its best score and the number of images at or above the cutoff, the regions matched, and
# image counts (unreadable ones by exception class). No benchmark hash, opaque id, name, metadata or pixel is kept, and
# nothing is added to OUT_DIR (no new reference set: build_shards' set list is unchanged, so no existing shard needs a
# rebuild). Every image of the set is checked: the item metadata that would say which items come from which source is
# never read.
# The mode runs only when docs/compliance.md section 4 records the user's approval of this very check: the caller quotes
# that line (--approval), and the run refuses before any download unless the quote (>= 40 characters) is in section 4,
# says 'user approval' and names both 'crop-tolerant' and the training entry the query file was built for (its 'entry'),
# so an approval line of another check never unlocks it.
# Every image of the set must be read, or the check is incomplete (lizard_crop_check.apply refuses a result with
# unreadable images; unreadable_reasons counts them by exception class, no content). Pillow refuses to open an image of
# more than 2 x Image.MAX_IMAGE_PIXELS pixels (its decompression-bomb guard, about 179 megapixels by default), and a
# pathology item can be one whole tissue image (DigestPath's average 5000 x 5000 px, larger ones beyond). The run reads
# the files of the allowlisted reference repository with the limit raised to CROP_MATCH_MAX_PIXELS (decoded in the parent
# process; the workers get decoded pixels) and restores it afterwards; over_pillow_limit counts the images that needed it.
COMPLIANCE = Path(__file__).resolve().parents[2] / "docs" / "compliance.md"
CROP_MATCH_WORKERS = 4                   # worker processes (shared node: at most 6 processes in all)
CROP_MATCH_BATCH = 16                    # images in flight per batch (a benchmark image can be ~75 MB decoded)
CROP_MATCH_MAX_PIXELS = HASH_MAX_PIXELS  # largest image the run decodes (the whole-image build's limit, 1 Gpx)
_CQ: dict = {}


def require_section4_approval(quote: str | None, must_mention: tuple[str, ...] = ("crop-tolerant",),
                              path: Path | None = None) -> None:
    """Raise ComplianceError unless `quote` (whitespace-normalised) is in section 4 of docs/compliance.md, records a
    user approval and mentions every word of must_mention (case-insensitive)."""
    import re

    from data_engine.guard import ComplianceError
    text = Path(path or COMPLIANCE).read_text()
    m = re.search(r"^## 4\..*?(?=^## 5\.|\Z)", text, flags=re.M | re.S)
    sec4 = m.group(0) if m else ""
    norm = " ".join(str(quote or "").split())
    if (len(norm) < 40 or "user approval" not in norm or norm not in " ".join(sec4.split())
            or not all(w and w.lower() in norm.lower() for w in must_mention)):
        raise ComplianceError("crop-match mode: quote the docs/compliance.md section 4 line that records the user's "
                              f"approval of this check, naming {list(must_mention)} (--approval); nothing was downloaded")


def _crop_init(query_npz: str) -> None:
    import numpy as np
    from data_engine.decontam.crop_match import Features
    z = np.load(query_npz, allow_pickle=False)
    names, owner = [str(n) for n in z["names"]], z["owner"]
    if not (np.diff(owner) >= 0).all():
        raise ValueError("query owner ids must be sorted")
    starts = np.searchsorted(owner, np.arange(len(names) + 1))
    _CQ.update(names=names, owner=owner, hash=z["hash"], starts=starts,
               feats=[Features(z["xy"][starts[k]:starts[k + 1]], z["sigma"][starts[k]:starts[k + 1]],
                               z["hash"][starts[k]:starts[k + 1]], tuple(int(v) for v in z["sizes"][k]))
                      for k in range(len(names))])


def _crop_one(im: Image.Image):
    """Best match score of every query region against one reference image (local hashes, crop_match.match); None
    when the image cannot be processed (counted as unprocessable and reported, never taken as a clean image)."""
    import numpy as np
    from data_engine.decontam import crop_match
    try:
        rf = crop_match.features(im)
    except Exception:                                    # e.g. an unusual mode or a degenerate size
        return None
    scores = np.zeros(len(_CQ["names"]), np.int32)
    i, j = crop_match.candidate_pairs(_CQ["hash"], rf.hash)
    if len(i):
        own = _CQ["owner"][i]
        for k in np.unique(own):
            m = own == k
            scores[k] = crop_match.match(_CQ["feats"][k], rf, (i[m] - _CQ["starts"][k], j[m])).score
    return scores


def crop_match_hf(set_name: str, query_npz: Path, approval: str | None, scratch_root: Path = SCRATCH,
                  workers: int = CROP_MATCH_WORKERS) -> dict:
    """Crop-tolerant match of a query file of training-side features against every image of a REFERENCE_SETS set
    (section comment above); returns the training-side result only."""
    import datetime as dt
    import json

    import numpy as np
    from data_engine.decontam import crop_match
    require_section4_approval(approval)                  # before anything is read or fetched
    if workers > CROP_MATCH_WORKERS:
        raise ValueError(f"workers {workers} > {CROP_MATCH_WORKERS}")
    z = np.load(query_npz, allow_pickle=False)
    entry = str(z["entry"]) if "entry" in z.files else ""
    if not entry:
        raise ValueError("the query file names no training entry ('entry')")
    require_section4_approval(approval, ("crop-tolerant", entry))     # the approval names this entry's check
    names = [str(n) for n in z["names"]]
    from data_engine.decontam import dmid_esd_crop_check as dmid
    if dmid.is_dmid_query(entry, names):                 # DMID-ESD: the user's record for this version and commit
        probs = dmid.approval_problems()
        if probs:
            from data_engine.guard import ComplianceError
            raise ComplianceError(f"crop-match mode: a DMID-ESD query (entry {entry!r}) needs the user's approval "
                                  f"record {dmid.APPROVAL_RECORD} of check version {dmid.CHECK_VERSION} at this "
                                  f"code's commit ({'; '.join(probs)}); nothing was downloaded")
    used = json.loads(str(z["constants"]))
    now = {k: getattr(crop_match, k) for k in used}
    if used != now:
        raise ValueError(f"query features were computed with other crop_match constants: {used} != {now}")
    query_sha = hashlib.sha256(Path(query_npz).read_bytes()).hexdigest()
    from huggingface_hub import snapshot_download
    repo, patterns = REFERENCE_SETS[set_name]
    assert_allowed_hf_repo(repo, purpose="reference")
    scratch = scratch_root / f"refcrop_{set_name}"
    best = np.zeros(len(names), np.int32)
    matched_images = np.zeros(len(names), np.int64)
    stats = {"files": 0, "images": 0, "unreadable": 0, "unprocessable": 0, "over_pillow_limit": 0}
    reasons: Counter = Counter()
    pillow_limit = Image.MAX_IMAGE_PIXELS
    try:
        if pillow_limit is not None:                     # Pillow refuses above 2 x MAX_IMAGE_PIXELS (section comment)
            Image.MAX_IMAGE_PIXELS = max(pillow_limit, CROP_MATCH_MAX_PIXELS // 2)
        local = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns, local_dir=scratch / "data",
                                       cache_dir=scratch / "cache"))
        files = sorted(p for p in local.rglob("*") if p.is_file() and p.suffix.lower() in DATA_EXT)
        stats["files"] = len(files)

        def images():
            for f in files:
                for _key, im in iter_images(f, reasons):
                    if im is None:
                        stats["unreadable"] += 1
                        continue
                    stats["images"] += 1
                    if pillow_limit is not None and im.width * im.height > 2 * pillow_limit:
                        stats["over_pillow_limit"] += 1
                    yield im

        def take(scores) -> None:
            nonlocal best, matched_images
            for s in scores:
                if s is None:
                    stats["unprocessable"] += 1
                    continue
                best = np.maximum(best, s)
                matched_images += s >= crop_match.MIN_INLIERS

        if workers <= 1:
            _crop_init(str(query_npz))
            take(_crop_one(im) for im in images())
        else:
            from data_engine.adapters.custom.brats2021 import mp_context
            with ProcessPoolExecutor(workers, mp_context=mp_context(), initializer=_crop_init,
                                     initargs=(str(query_npz),)) as ex:
                batch = []
                for im in images():
                    batch.append(im)
                    if len(batch) >= CROP_MATCH_BATCH:
                        take(ex.map(_crop_one, batch, chunksize=2))
                        batch = []
                if batch:
                    take(ex.map(_crop_one, batch, chunksize=2))
    finally:
        Image.MAX_IMAGE_PIXELS = pillow_limit
        shutil.rmtree(scratch, ignore_errors=True)       # raw benchmark files never persist
    return {"set": set_name, "repo": repo, "date": dt.date.today().isoformat(), "entry": entry, "query_sha256": query_sha,
            "cutoff": crop_match.MIN_INLIERS, "constants": now, **stats, "unreadable_reasons": dict(sorted(reasons.items())),
            "best_score": {n: int(s) for n, s in zip(names, best)},
            "images_matched": {n: int(c) for n, c in zip(names, matched_images) if c},
            "matched": [n for n, c in zip(names, matched_images) if c]}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=sorted(REFERENCE_SETS) + sorted(TEST_SPLIT_SETS) + [DEV_SET]
                    + sorted(DEV_REVISION_SETS))
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="where <set>.npz is written (default: the live reference dir)")
    ap.add_argument("--crop-match", metavar="QUERY_NPZ", help="crop-match mode (section comment): training-side query "
                    "features; writes only the training-side result to --result, never a reference set")
    ap.add_argument("--approval", help="crop-match mode: the docs/compliance.md section 4 line recording the user's "
                    "approval of the check, quoted")
    ap.add_argument("--result", help="crop-match mode: result JSON path")
    ap.add_argument("--workers", type=int, default=None,
                    help=f"worker processes (default: {CROP_MATCH_WORKERS} in crop-match mode; HASH_WORKERS "
                         f"({HASH_WORKERS}), or VOLUME_WORKERS ({VOLUME_WORKERS}) for a 'volumes' set, in a build)")
    ap.add_argument("--dev-dir", default=None,
                    help="mmbu_dev only: the snapshot folder inside the dev quarantine to hash (default: the whole "
                         "quarantine, refused while it holds several snapshots)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if a.dev_dir and a.set != "mmbu_dev":
        raise SystemExit("--dev-dir is for --set mmbu_dev only")
    if a.crop_match:
        if a.set not in REFERENCE_SETS or not a.result:
            raise SystemExit("--crop-match needs a REFERENCE_SETS --set and --result")
        import json
        res = crop_match_hf(a.set, Path(a.crop_match), a.approval,
                            workers=CROP_MATCH_WORKERS if a.workers is None else a.workers)
        Path(a.result).write_text(json.dumps(res, indent=1) + "\n")
        print({k: res[k] for k in ("set", "files", "images", "unreadable", "unreadable_reasons", "over_pillow_limit",
                                   "unprocessable", "cutoff", "matched")})
        return 0 if res["images"] else 1
    if a.set == "mmbu_dev":
        res = build_dev(out_dir=out, dev_dir=Path(a.dev_dir) if a.dev_dir else DEV_DIR, workers=a.workers)
    elif a.set in DEV_REVISION_SETS:                     # its own snapshot folder only (dev_revision_dir)
        res = build_dev(out_dir=out, workers=a.workers, set_name=a.set)
    elif a.set in TEST_SPLIT_SETS:
        res = build_test_split(a.set, out_dir=out, workers=a.workers)
    else:
        res = build_hf(a.set, out_dir=out, workers=a.workers)
    print(res)
    if res["images"] == 0:
        print("warning: no images hashed - check the repo layout / allow_patterns")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
