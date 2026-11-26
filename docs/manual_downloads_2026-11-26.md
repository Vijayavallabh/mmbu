# Manual downloads (registry batch 4 and blocked entries), 2026-11-26

These files need a login, a form or a browser, so a team member downloads them by hand. Every row below has an approved
ledger row (user: "defaults" on the batch 4 checklist, 2026-11-26). Everything else is fetched by the server itself
(last section). Zenodo and Google Drive work from the server again (checked 2026-11-26 17:30), so the earlier "Zenodo
session from another network" is no longer needed.

**How to hand files over**
- Keep the original file names and do not unzip. Put each file in the folder in the "Put in" column on the server (all
  folders exist already), e.g. `scp "A. Segmentation.zip" <server>:/home/prachh/work/mmbu/raw/idrid/_downloads/`.
- The server checks sizes and checksums and extracts with the test-split exclusion rules. Test images that sit inside an
  archive are never extracted.
- For very large files (CATARACTS videos, CholecT50), send the download link instead (IEEE DataPort and CAMMA links are
  signed and work from any network for a while). The server then fetches the file directly.
- Use your real identity wherever an account or form asks for it. State the company affiliation and the
  non-commercial research use. Stop and report back if any page asks for payment or adds terms that are not described
  here.

## 1. Submit today (the replies take time; the data round closes about Dec 1)

| # | Dataset (ledger entries) | Where | What to do | Put in |
|---|---|---|---|---|
| F1 | Chaoyang colon histology (`chaoyang_colon`) | https://bupt-ai-cz.github.io/HSA-NRL/ (section "Download Chaoyang Dataset"); licence: https://github.com/bupt-ai-cz/HSA-NRL#license | Read and agree to the licence, then submit the form (full name, e-mail, company, country). Download what the link gives (one archive, about 1-3 GB). | `/home/prachh/work/mmbu/raw/chaoyang/_downloads/` |
| F2 | CholecT50 (`cholect50_verb`, `cholect50_target`) | Request form: https://forms.gle/GbMj8TwNoNpMUJuv9 (README: https://github.com/CAMMA-public/cholect50) | Fill in the form truthfully: non-commercial research, company affiliation, the model is released under a non-commercial licence, data use is disclosed. The link arrives by e-mail (about 45 GB): forward it rather than downloading. | `/home/prachh/work/mmbu/raw/cholect50/_downloads/` |
| F3 | CORN-Pro corneal confocal cells (`corn_pro_ccm_cells`) | https://zenodo.org/records/14263883 ("Request access", needs a Zenodo account) | In the request message give your name, the company affiliation and the purpose: non-commercial research, training a vision-language model for the Stanford MMBU challenge, weights released under a non-commercial licence. Download only if the grant accepts that use (checklist item 3b). | `/home/prachh/work/mmbu/raw/corn_pro/_downloads/` |

## 2. Log in and download (one sitting)

| # | Dataset (ledger entries) | Where | Files | Size | Put in |
|---|---|---|---|---|---|
| D1 | IDRiD (`idrid_dr_grading`, `idrid_dme_grading`, `idrid_segmentation`) | https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid (free IEEE account) | `A. Segmentation.zip`, `B. Disease Grading.zip` | 557 MB + 203 MB | `/home/prachh/work/mmbu/raw/idrid/_downloads/` |
| D2 | SegPC-2021 (`segpc2021_plasma_cells`) | https://ieee-dataport.org/open-access/segpc-2021-segmentation-multiple-myeloma-plasma-cells-microscopic-images | `TCIA_SegPC_dataset.zip` | 4.49 GB | `/home/prachh/work/mmbu/raw/segpc2021/_downloads/` |
| D3 | CATARACTS (`cataracts_tool`, `cataracts_step`) | https://ieee-dataport.org/open-access/cataracts | Now: `ground_truth.zip` only. Later: `Videos`, when the server has room; send the link then. Never `CATARACTS2018_images` (691 GB). | 18.55 MB now; 117.8 GB later | `/home/prachh/work/mmbu/raw/cataracts/_downloads/` |
| D4 | EDD2020 (`edd2020`) | https://ieee-dataport.org/competitions/endoscopy-disease-detection-and-segmentation-edd2020 (needs competition-participant approval on DataPort) | "EndoCV2020 disease detection dataset (multi-center)" and `class_list.txt` | 57 MB | `/home/prachh/work/mmbu/raw/edd2020/_downloads/` |
| D5 | EMIDEC (`emidec_structures`) | Account: https://emidec.com/login, then https://emidec.com/dataset | The training archive ("EMIDEC dataset") only. Never the "test set" download. | small | `/home/prachh/work/mmbu/raw/emidec/_downloads/` |
| D6 | BRACS (`bracs_roi_subtype`, `bracs_roi_lesion_type`) | Register: https://www.bracs.icar.cnr.it/registration/ (real name, company affiliation is fine), then Data Collection, Download (FTP) | Only `Region of Interest Set/latest_version/train` (keep its folder structure) and the summary `.xlsx`. Skip the WSI set, `val`, `test` and `previous_versions`. | few GB | `/home/prachh/work/mmbu/raw/bracs_roi/_downloads/` |
| D7 | DeepFluoro hip (`deepfluoro_hip_anatomy`) | https://doi.org/10.7281/T1/IFSXNV (JHU Dataverse refuses the server). Direct file: https://archive.data.jhu.edu/api/access/datafile/:persistentId?persistentId=doi:10.7281/T1/IFSXNV/DYGPDX | `ipcai_2020_ds_2x.zip`. Also check that the "Terms" tab says CC BY-NC 4.0, and tell me if it says anything else. | 659,376,757 bytes | `/home/prachh/work/mmbu/raw/deepfluoro_hip/_downloads/` |
| D8 | LLD-MMRI official split lists (`lld_mmri_lesion_type`, `lld_mmri_phase`) | OneDrive folder of the original release: https://connecthkuhk-my.sharepoint.com/:f:/g/personal/loumeng_connect_hku_hk/Ev1W6Br6uLNFnqaZxyfe7jcBh_V_DLapq4qKv-HyZ0qGnA?e=sblTlk | Only the label text files that list the training, validation and test cases (e.g. `labels.txt`, `labels_val_inaccessible.txt`, `labels_test_inaccessible.txt`, under `classification_dataset/labels/`). No images: the server takes those from Hugging Face. | a few KB | `/home/prachh/work/mmbu/raw/lld_mmri/_downloads/labels/` |

## 3. Fetched by the server (no action needed)

- Zenodo: ARCADE (syntax, stenosis), DRAC 2022 (three tasks), HC18, FedBCa, CCM-Seg, LYSTO, ULS23 (three entries),
  wound-collagen SHG (evaluation only).
- figshare: FUMPE, HVSMR-2.0, MS3SEG, UMD uterine myoma. Mendeley: CADICA, Bowen colposcopy.
- Google Drive: MoNuSeg training set, SARAS-MESAD real. Kaggle: ImageTBAD, ImageCHD.
- TCIA: Vestibular-Schwannoma-SEG (training patients only), C-NMC 2019 (training folds), Duke breast 2D SEG package
  (inspection only).
- Other open hosts: CAMELYON16 and the CZII cryo-ET portal (S3), BBBC030, NLM malaria cells, LLD-MMRI images
  (Hugging Face), and two new entries still to be registered: HPA public images and Red Lesion Endoscopy.
