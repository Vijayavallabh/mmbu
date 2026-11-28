# Manual downloads, round 2 (registry batch 5a), 2026-11-28

The server cannot fetch these files itself:
- zenodo.org still answers the server with HTTP 403 (plain request, 2026-11-28 00:30);
- OSF rate-limited the server (HTTP 429);
- two sources need a login, and SegSperm's page blocks automated clients.

Every row below has an approved ledger row (batch-5 checklist "defaults", 2026-11-27; KPIs approved 2026-11-28).
Round 1 (`docs/manual_downloads_2026-11-26.md`) is complete except CORN-Pro.

## How to hand files over
- Keep the original file names and do not unzip.
- **Preferred: scp each file into its folder** in the table, e.g.
  `scp OtoMatch.zip "Image Names and Labels.xlsx" <server>:/home/prachh/work/mmbu/raw/otomatch/_downloads/`.
  All folders exist.
- **Hugging Face repo `jvv7/mmbu-user`: only after it is made private** (Settings, Make private). It is still public,
  with an apache-2.0 README. A public upload would redistribute data. KPIs is readable only by members of its Synapse
  access team, and Open Kidney is shared only after a hand-reviewed registration.
- The server checks byte counts and md5 against the registry before extracting anything. Test and validation members
  are never extracted.

## 1. Download (about 53 GB, 19 GB without HtK)

| # | Dataset (ledger entries) | File(s), exactly | Bytes | md5 | From | Put in `raw/…/_downloads/` |
|---|---|---|---|---|---|---|
| 1 | EBTC bladder tissue (`ebtc_tissue_type`) | `baldder_tissue_classification.zip` (the misspelling is the real name) | 241,162,060 | f507e28908fa73cb01fcfd48e1951675 | https://zenodo.org/records/7741476 | `ebtc` |
| 2 | CE-NBI larynx (`cenbi_histopathology`, `cenbi_lesion_type`, `cenbi_leukoplakia`) | `Larynx_CE-NBI_Dataset.zip` | 1,411,475,854 | 17425958e554782ee2ccbaa066b44258 | https://zenodo.org/records/6674034 | `cenbi` |
| 3 | OtoMatch eardrums (`otomatch_eardrum`) | `OtoMatch.zip` and `Image Names and Labels.xlsx`. Not the 331 loose JPEGs. | 32,538,283 + 19,810 | 03ee92b02c99757b408d08b6ae910daf, dc9b64d9f527bb9c36d511a26eb3ba39 | https://zenodo.org/records/4558155 | `otomatch` |
| 4 | BAGLS glottis (`bagls_glottis`) | `training.zip` only. Never `test.zip`, `raw.zip` or `videos.zip`. | 3,533,810,759 | 600d2d75e7786c0c0c92e247e517b5ae | https://zenodo.org/records/3762320 | `bagls` |
| 5 | CTPelvic1K (`ctpelvic1k_pelvic_bones`) | These 4 only: `CTPelvic1K_dataset6_data.tar.gz`, `CTPelvic1K_dataset6_Anonymized_mask.tar.gz`, `CTPelvic1K_dataset3_mask_mappingback.tar.gz`, `CTPelvic1K_dataset4_mask_mappingback.tar.gz` | 8,811,634,327 + 21,918,797 + 7,877,315 + 6,881,872 | 6b6121e3094cb97bc452db99dd1abf56, 7696eb7c4da91f989d6842d7b422efd9, 348173abc9296d93c6399da2de15847a, 9f2466e4356e1873dddd4d7c2f87b229 | https://zenodo.org/records/4588403 | `ctpelvic1k` |
| 6 | HuBMAP Hacking the Kidney (`hubmap_htk_glomeruli`) | `data.zip` (the only file; the largest, so do it last) | 33,596,097,575 | 7b94d816d4faf84bb562e447be8eb566 | https://zenodo.org/records/7729610 | `hubmap_htk` |
| 7 | SegSperm (`segsperm_parts`) | `SegSperm.zip` | 28,704,325 | not published | https://mostwiedzy.pl/en/open-research-data/segsperm-a-dataset-of-sperm-images-for-blurry-and-small-object-segmentation,21706154024044-0 (browser) | `segsperm` |
| 8 | Open Kidney Ultrasound (`open_kidney_us_anatomy`, `_view`, `_kidney_type`) | Everything behind the OneDrive link in the registration reply e-mail: the image zip and the label spreadsheets | about 130 MB | not published | the e-mail link (private; keep it out of git and chat logs) | `open_kidney_us` |
| 9 | CystoDS cystoscopy (`cystods_class`, `cystods_subclass`, `cystods_morphology`) | The OSF project's "Download as zip" (one archive of all files) | about 1.63 GB | per-file sha256 from the OSF listing | https://osf.io/xvdhy/ | `cystods` |
| 11 | RUS-CHN hand small joints (`rus_chn_joint`, nine `rus_chn_grade_*`; approved by the user 2026-11-28, provenance caveat accepted) | **Nothing for you (done by the server 2026-11-28).** The dataset's git repository is public: `arthrosis.zip` was fetched anonymously (git-lfs object, commit af6fbdf0), checked, reviewed and extracted. | 148,381,355 | sha256 def74fd0d5c7d0c807e5f1aa637f58604ed7fc51e3db342271f0e1ee260e6253 (= the LFS oid) | https://git.aistudio.baidu.com/181096/SnGEHZ4Q.git | `rus_chn` |
| 12 | BTCV-Cervix (`btcv_cervix_organs`; user-approved exception, `docs/compliance.md` section 5) | `CervixRawData.zip` only (Synapse syn3546986, version 2), from the "Cervix" folder (syn3378972). First join the challenge with the Join button on https://www.synapse.org/#!Synapse:syn3193805/wiki/217753 (Synapse team 3324903, open join; the folder lets only that team download). If joining shows any data-use terms, send them before downloading. Never `Cervix.zip` (the page's "Cervixx.zip", syn3797657, 25.1 GB) or `CervixRegData.zip` (syn3794538, 22.9 GB). | 2,187,801,904 | 4ef26f4bc567dbb3041e955d18cd36a5 | https://www.synapse.org/#!Synapse:syn3193805/files/ (folder Cervix) | `btcv_cervix` |
| 10 | KPIs 2024 glomeruli (`kpis2024_glomeruli`, `kpis2024_mouse_model`); Synapse access already granted (2026-11-27) | `Training_Data_Task1_patch_level.zip` (Synapse syn60280711, folder "KPIs24 Training Data" / Task1_patch_level). Never the Task2_WSI_level folder (120 GB), validation or testing. | 3,369,510,383 | d194c63d546c4537373d9f9d90b69a3c | Synapse | `kpis2024` |

## 2. One click, no download (done)
- **RAM-W600** (`ram_w600_wrist_bones`, `ram_w600_erosion_score`): gate accepted by the user on 2026-11-28. The server
  then downloaded the allow-listed training files: 3,751 files, 2.14 GB, revision 98af1c15.
- **RAM-H1200** (`TokyoTechMagicYang/RAM-H1200-v1`, batch-5 rank 68): gate accepted by the user on 2026-11-28. The server
  registers it and fetches internal-site training images only.

## 3. Waiting or conditional
- **CORN-Pro** (`corn_pro_ccm_cells`): once Zenodo grants the access request for record 14263883, download all of its
  files into `corn_pro`. If the grant shows any terms, send them first.
- **RUS-CHN** and **BTCV-Cervix**: approved on 2026-11-28 and moved to section 1 (rows 11 and 12). RUS-CHN needed no
  download from you after all (row 11).

## 4. Next
Batch 5b (ranks 26-101 marked "approve", about ten more Zenodo records) is registered first: each needs a ledger row
before any download. A round-3 list follows.
