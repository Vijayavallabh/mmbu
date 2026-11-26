# Volumetric slicing: what MMBU did vs what our pipeline does (2026-11-26)

**Question.** For CT, MRI, PET and other volumetric sources, how did the MMBU benchmark turn volumes into the 2D images it asks about (plane, which slices, windowing / intensity normalisation, crop / pad / resize)? Does the paper say the public dev set and the private set use the same policy? How does our data engine slice the volumetric datasets we train on, and which changes does the evidence support?

**Short answer.**
- The MMBU paper reports only that every source format, DICOM and NIfTI included, was converted to PNG. It does **not report** the plane, the slice choice, the windowing, or any crop / pad / resize for volumes.
- It also does **not report** whether the public and private sets share a preparation policy. It says only that the two subsets differ in source composition.
- Part of MMBU is a GMAI-MMBench image subset with identical images. GMAI-MMBench states that it follows the SA-Med2D-20M protocol: per-image self-min-max normalisation, slices along all three axes, and slices with extreme aspect ratios discarded.
- The radiology examples in the MMBU figures are consistent with that protocol and with naive array-to-PNG conversion:
  - wide, min-max-like CT intensity mapping;
  - CT slices rotated by 90 degrees;
  - one sagittal skull-stripped brain MRI;
  - two Figshare-like brain MRIs that are the transpose of the orientation we render.
- Our pipeline renders about 77% of CT+MRI samples as axial slices in radiological display. CT always gets a clinical window, never a min-max mapping, and no slice is ever rotated or transposed.
- Our decontamination hashes have no rotation / transpose variants. That is the most consequential gap (section 5, C1).

**Access and compliance notes.**
- I did not open `/home/prachh/work/mmbu/dev_quarantine/` or any MMBU dev data, and did not read `logs/dev_design_stats.json`. I did not parse any `umap_points.js` file.
- The quarantined UMAP-derived counts (compliance section 3) played no part.
- Nothing was uploaded to, imported into or shared through Paperclip.
- The only dev-derived facts used are the aggregate storage statistics already written into `data_engine/harness_view.py` (compliance section 2, use (a)).

---

## 0. Sources and provenance

| Id | Source | Identifier | How read |
|---|---|---|---|
| S1 | D'Cunha, Lozano, Sun et al., "MMBU: A Massive Multi-modal Biomedical Understanding Benchmark to Probe the Perception Capabilities of Vision-Language Models" | arXiv 2606.06696; ECCV 2026 proceedings DOI 10.1007/978-3-032-37556-8_32 (from the Paperclip search record; meta.json has `doi: null`) | Paperclip `/papers/arx_2606.06696` (title verified in meta.json; meta.json has no author list, so the authors were checked against content.lines L1-L3). The Paperclip **content.lines is the v1 text** (L12: "Evaluating 15 open-weight and 2 frontier VLMs"; no hard-set section), while the meta.json abstract is v2. |
| S1-v2 | Same paper, arXiv **v2** | arxiv.org/html/2606.06696v2 | Local HTML copy saved 2026-10-25 (session scratchpad `https___arxiv_org_html_2606_06696v2.html`). Cited below by section, with the line number of a tag-stripped text dump ("v2-html Lnnn"). Figures: `open_vqa_task_examples_4x4.png` (= v2 Fig. 8) and `fig2-annotation.png` (Fig. 2). Fig. 2 is pixel-identical in v1 and v2 (mean absolute difference 0.0). |
| S2 | MMBU Challenge brief, official public copy (PDF created 2026-11-06) | `scratchpad/brief_1126/new.txt` (text of `brief.pdf`) | local text |
| S3 | Chen, Ye, Wang et al., "GMAI-MMBench: A Comprehensive Multimodal Evaluation Benchmark Towards General Medical AI" | arXiv 2408.03361; DOI 10.52202/079017-2992 | Paperclip `/papers/arx_2408.03361`. Only the paper's text was read. GMAI-MMBench data is denylisted and was not touched. |
| S4 | Ye, Cheng, Chen, Deng et al., "SA-Med2D-20M Dataset: Segment Anything in 2D Medical Imaging with 20 Million masks" | arXiv 2311.11969 | Paperclip `/papers/arx_2311.11969` (title and authors verified in meta.json) |
| S5 | Dataset papers for our largest / most likely-MMBU volumetric sources | see section 3 | Paperclip (section 3) |
| S6 | Our code and registry: `data_engine/adapters/generic.py`, `data_engine/adapters/custom/*.py`, `data_engine/registry/datasets/*.yaml`, `data_engine/harness_view.py`, `data_engine/decontam/*.py`, `docs/training_data_inventory.csv` (column `samples`) | repo working tree 2026-11-26 | local |

Paperclip limits were not reached; no quota errors.

---

## 1. What MMBU and the challenge documents say

### F1. Volumes are converted to PNG; no slicing method is given (reported)
- **Source.** S1 §3.2 "Metadata Collection and Standardization", Paperclip L40 + L43. The v2 wording is identical (§3.2, v2-html L290).
- **Excerpt.** "we developed a standardized pipeline to harmonize all datasets into a common format. This pipeline handles dataset downloading, integrates annotators to verify and correct extracted metadata, and implements image processing across multiple formats—standardizing all of them to PNG (e.g., TIFF, JPEG, DICOM, NIfTI, SVS, NDPI, MRXS, OME-TIFF)."
- **Authors report.** Format conversion to PNG, DICOM and NIfTI included.
- **Not reported:** slicing plane, which slices, windowing / intensity normalisation, crop, pad, resize or resampling.
- **Search.** I scanned the v1 text in Paperclip for axial, coronal, sagittal, slice, 2D, 3D, volum, window, resampl, resiz, 512, pad, crop, normaliz, Hounsfield, intensity, middle and largest. The only hits are unrelated (figure legends, bootstrap resampling, answer normalisation). The same terms give no relevant hit in the v2 HTML text.

### F2. Inclusion criteria mention preprocessing quality only (reported)
- **Source.** S1 §3.1, Paperclip L37-L38. The v2 wording is the same (v2-html L284-L285).
- **Excerpts.**
  - "(ii) high-quality images, defined as images that are not blurry, where the subject is clearly visible, and without preprocessing artifacts".
  - Third round: experts "removed datasets with missing annotations, corrupted files, unclear licensing, or preprocessing or formatting errors."
- **Authors report.** A quality screen at the dataset level. It is not a slicing rule.

### F3. MMBU contains GMAI-MMBench images with the image identity shared (reported)
- **Source.**
  - S1 v1 Fig. 26 caption, Paperclip L157-L158.
  - S1-v2 §11.8 "Matched-Image Comparison with GMAI-MMBench", v2-html L1798-L1799.
- **Excerpts.**
  - v1 L158: "The accuracy of MMBU images from GMAI-MMBench with newly written full context is compared against GMAI-MMBench questions for the same subset of images."
  - v2 §11.8: "Because image identity is shared, this comparison examines the effect of question formulation and associated evaluation choices rather than isolating image-domain generalization."
- **Authors report.** Some MMBU images are GMAI-MMBench images.
- **Not reported:** the size of that subset, and which modalities it covers.

### F4. GMAI-MMBench prepared 3D data with the SA-Med2D-20M protocol and merged left/right labels (reported)
- **Source.** S3 §3 "Dataset collection and standardization", Paperclip L35.
- **Excerpts.**
  - "For images, we adhere to the SA-Med2D-20M [258] protocol, transforming all 2D/3D medical images into 2D RGB images for further evaluation."
  - "(3) merging labels with left and right distinctions, such as combining "left kidney" and "right kidney" into "kidney", since our goal is to evaluate the abilities of understanding and reasoning rather than directional judgment."
- **Authors report.** The volume-to-2D method for GMAI images is SA-Med2D-20M's.
- **Overlap.** Three MMBU co-authors (Jin Ye, Zhongying Deng, Junjun He; S1 L3) are authors of both GMAI-MMBench and SA-Med2D-20M. Sources: GMAI-MMBench as cited in S1 ref. 2, Paperclip L95; S4 meta.json.

### F5. The SA-Med2D-20M protocol (reported)
- **Source.** S4 §4.2 "Image normalization", Paperclip L55-L57; Fig. 6 caption L52.
- **Excerpts.**
  - L55: "An original image is first normalized into [0, 1] with the Self-Min-Max normalization (see Equation (1)), and then taken the ceiling value after multiplying the values by 255."
  - L56: Eq. 1, x' = ceil((x - x_min) / x_max x 255). As printed; presumably x_max - x_min is meant.
  - L57: "where x_min and x_max are the min value and max value in the image. In the second step, we split all 3D images along three axes and discard images with extreme aspect ratios. Specifically, slice images with the shortest edge less than half the length of the longest edge were discarded ... After that, all processed images are saved in "PNG" format."
- **Authors report.**
  - Normalisation comes **before** splitting, so the min and max are the volume's. Clinical windows are not used.
  - Slices are taken along all three array axes; those with a short-to-long edge ratio below 0.5 are dropped.
- **Not reported:**
  - display orientation or any reorientation (file names use array axes, "x_0100", L69);
  - through-plane resampling;
  - which slices are kept beyond the aspect rule.
- **Mask stage (L58).** Small masks are removed. No threshold is given in the passage read.

### F6. Radiology examples in the MMBU figures (inferred from figures; weak to moderate)
These are the only radiology pixels the paper shows. I measured grey levels on crops of the published figure PNGs. Thumbnails may have been rescaled for layout (some look stretched), so only orientation and relative grey levels are read from them.

| Figure item | What it shows | Inference |
|---|---|---|
| v2 Fig. 8, row 2, FG-classification-from-segmentation ("spiral CT ... lungs", answer "pulmonary embolism") | Axial, anterior up, full field of view including the table, no crop. Grey levels (0-255): air outside the body 1, lung parenchyma 23-30, subcutaneous fat about 95, paraspinal muscle about 108, contrast-filled aorta / pulmonary trunk 144-148. | Assuming typical HU (lung parenchyma about -850, fat about -100, muscle about +50), the mapping is linear at about 0.09 grey levels per HU, i.e. about -1150 to +1650 HU, a width of about 2,800 HU. That is **neither a soft-tissue window (W 350-400) nor a lung window (W 1500)**; it matches a volume min-max mapping. A W400/L40 window would put fat at about 38 and lung at 0. |
| Fig. 2 (v1 = v2), Radiology / Classification thumbnail | Axial chest CT. Air **inside** the circular reconstruction field is dark grey, while the corners **outside** it are black. The CT table is on the viewer's right. | Air (-1000 HU) above black means the black level sits below air, at the out-of-field fill value. That is the signature of min-max scaling over stored values, as in F5, not of a clinical window, which would clip both to black. The slice is **rotated 90 degrees** (posterior on the right). |
| Fig. 2, Radiology / Segmentation thumbnail | Axial chest CT with a lung-window-like look (soft tissue light grey, lungs black with vessels). Table and spine on the viewer's left. | Clinical-looking window, but **rotated 90 degrees** (posterior on the left). |
| Fig. 2, Neurology / Detection thumbnail | **Sagittal** skull-stripped contrast brain MRI (cerebellum lower right, anterior left) with a tumour box. | Non-axial reformat of a skull-stripped (BraTS-like) volume used for a detection item. |
| v2 Fig. 8, row 1, FG-classification-from-segmentation (structural MRI, answer "Glioma"; `docs/mmbu_source_coverage.csv` attributes it to the Figshare Cheng set, medium confidence) | Parasagittal T1 contrast slice, 512-like square with no margin. The orbit is top right, the cerebrum fills the left: **anterior up, superior to the left**. | This is the **transpose** of the standard sagittal display (anterior left, superior up) that our Figshare renders show (contact sheet of 24 cached `figshare_brain_tumor_cheng` images, 2026-11-26). A naive HDF5 read of the MATLAB v7.3 files yields exactly this: our adapter transposes back to MATLAB orientation (`figshare_brain_tumor_cheng.py` docstring L8-L10). |
| Fig. 2, Neurology / Segmentation thumbnail (Figshare-like axial T1 contrast with a sellar lesion) | Orbits on the viewer's left. | Also consistent with a transpose of anterior-up axial display. |
| v2 Fig. 8, rows 2-3, box-grounded and detection (axial skull-stripped contrast MRI) | Anterior up, brain centred on black. In-brain grey-level percentiles: median 112-113, 99th 177-203, maximum about 250. | Matches our BraTS-family display orientation. The top 1% is not saturated, so the mapping is consistent with min-max or a percentile above 99.9. Our windows put the 99-99.9th percentile at 255. Weak: two images. |

- **Authors report.** Nothing about these properties.
- **What the project should take from it.**
  - MMBU radiology is **not** prepared under one display convention: rotated, transposed and sagittal images occur.
  - CT intensity mapping is mixed: two of three CT examples look min-max-like, one looks like a lung window.
  - All examples keep the full field of view with no body crop.
  - This is example-level evidence, not a policy. It is enough to justify **robustness** changes (augmentation and decontamination variants), not a wholesale switch.

### F7. Public vs private preparation (partly reported; same policy not reported)
- **Source.**
  - S1-v2 §3.4 "Full-context subset and MMBU hard set" (v2-html L300-L302);
  - S1-v2 §9.1 (v2-html L1500);
  - S2 lines 127-131.
- **Excerpts.**
  - v2 §3.4: "The public and private subsets cover the same task families and largely overlapping imaging modalities. The private subset additionally includes sources with licensing restrictions. ... Because the subsets differ in source composition, their score difference should not be interpreted as an isolated measure of difficulty."
  - v2 §9.1: "Public and private samples occupy many of the same regions in the displayed projection. This qualitative overlap illustrates shared visual coverage but does not establish that the two splits have identical distributions or difficulty."
  - S2 L127-L131: "the MMBU public and private held-out sets contains open-ended VQA only. Second, all non-commercially licensable datasets are held in the private set".
- **Authors report.** Both sets were drawn from one ~25k full-context pool: 3,162 public + 9,303 private = 12,465 hard-set items (v2 §3.4). They share task families and mostly share modalities. Source composition differs, and NC-licensed sources are private-only.
- **Not reported:** whether image preparation (slicing, windowing, orientation) is identical across the two sets.
  - Drawing both from one pool suggests one pipeline. But every per-dataset choice (F6) would then differ by source, and the private-only NC sources are exactly where our dev-set view is blind.
  - Our NC-licensed volumetric sources include ACDC (`acdc_*`, `mmbu_source_risk: nc_hidden_only`). If MMBU uses such sources, we will never see their MMBU rendering.

### F8. The challenge brief is silent on image preparation (reported by omission)
- **S2.** The "Benchmark Information" section (L109-L131) describes tasks, judging and the public/private configuration. There is no statement on slicing, windowing or image size.
- **Submission Guide.** The user-supplied repo copy, L87: "The original image is passed to your processor, which handles resizing". That concerns inference-time handling of the stored image, not how volumes became images.

---

## 2. What our pipeline does (code, 2026-11-26)

### Shared machinery
- **Generic `nifti_seg`** (`data_engine/adapters/generic.py`; constants L279-L280, `_display` L290, `_to_uint8` L296-L306, `_square_pixels` L309, adapter L320 onward):
  - Volumes are reoriented to RAS (`nib.as_closest_canonical`). Axial by default; `axes` may add sagittal or coronal.
  - Slices are shown in radiological convention (anterior / superior up, patient right on the viewer's left; sagittal anterior left).
  - Candidates are slices with at least `min_area` (default 30) labelled voxels. Up to `max_slices` (default 12) are kept, evenly spaced, first and last included.
  - CT: one window per slice from `ct_windows`; the default is four soft-tissue windows, (40,400), (50,350), (60,300), (40,350).
  - MRI: per-slice percentile window, lo ~ U(0,1)%, hi ~ U(99,99.9)% of non-minimum pixels.
  - Pixels are resampled to square at native in-plane resolution. No crop, no pad, no fixed size.
- **Custom adapters** follow the same conventions with dataset-specific windows and slice rules (below). Most use a per-**volume** MRI percentile window (e.g. `brats2021.yaml` L75: `mri_percentiles: {lo: [0.0, 1.0], hi: [99.0, 99.9]}`).
- **`harness_view`** (`data_engine/harness_view.py` L29-L44). Defaults come from the aggregate dev design statistics: "every stored image has its longest side <= 512 px, 85% are JPEG ... quality 75". The steps:
  1. storage resize to at most 512 px on the longest side;
  2. JPEG (mostly q75) at storage geometry;
  3. `pad_to_512` for 70%;
  4. factor-28 pre-resize for 50%.
- **No orientation or slice-axis randomisation exists anywhere in `data_engine`.**
  - `MMBU_PLAN.md` L253 plans "for MRI/CT, randomized intensity normalization, orientation and slice axis".
  - `feature_list.json` feat-013 (status done) lists "MRI/CT intensity and orientation randomization".
  - feat-013's evidence shows only the CT window / MRI percentile randomisation.
  - The only rotation code (`prostate_aec.py` L112, `ORIENTATIONS`) belongs to a hash sweep, not augmentation.
- **Decontamination.**
  - `data_engine/decontam/hashing.py` L9-L20: reference variants are only `("raw", "depad", "nooverlay", "depad_nooverlay")`.
  - `build_reference_hashes.volume_slices` (L103-L107) renders the MSD Task01 test reference as axial radiological-display slices with a percentile window.
  - Neither covers rotation, transpose, flip, non-axial planes or min-max intensity.

### Per-dataset policy for the volumetric sources in the training inventory
Samples are from `docs/training_data_inventory.csv`. CT has 95,132 samples and MRI 67,913, i.e. **38.3% of all 426,203 samples**. Policies come from each registry entry's `adapter_args` and the adapter docstring.

| Entry (samples) | Plane | Slice selection | Intensity | Other |
|---|---|---|---|---|
| totalsegmentator_ct (31,716) | axial (dataset resampled to 1.5 mm isotropic) | labelled slices; evenly spaced base slices, 6-24 per case, plus coverage slices for small or rare structures | per slice, from region window sets: default soft tissue; chest lung windows half of the time; head brain windows; `bone_prob` 0.1 bone windows | radiological display, square pixels |
| totalsegmentator_mri (29,520) | acquisition plane (axis with the largest spacing; near-isotropic slabs along the axis with fewest voxels) | up to 12, evenly spaced over labelled slices | per-volume percentile (0-1 / 99-99.9) | sagittal slices drop left/right labels |
| pediatric_ct_seg (14,138) | axial | up to 16 per case; 2 edge slices skipped | soft tissue; chest lung windows with `region_window_prob` 0.5 | non-axial series skipped |
| amos22_ct (8,143), amos22_mri (5,566) | axial | 12 / 20 evenly spaced labelled slices | CT soft-tissue windows per slice; MRI per-volume percentile | lateral speck cleanup |
| flare22 (5,617), msd_task03/06/07/08/09/10, chaos_ct, word | axial | generic: 12-20 evenly spaced labelled slices | soft tissue (MSD06 lung windows; MSD03/08 liver windows) | |
| ribfrac_fracture(_type) (710 / 3,795) | axial | per instance: largest cross-section plus evenly spaced (3) | bone windows (400,1200) to (500,2000) | type mode also emits square crops around an instance |
| spine_mets_ct_* (3,179 / 2,383) | axial | lesion / vertebra windows of slices | bone windows | |
| kits23_* (3,159 / 2,070) | axial (stored already in display orientation) | per class at the centres of equal parts; tumour slices at least a fraction of the largest section | (40,400) / (50,350) | |
| nsclc_radiomics_* (2,939 / 862), lung_pet_ct_dx (2,829), lidc_idri_* (1,982) | axial | per structure / nodule | NSCLC (-300,1700) and (40,600); Lung-PET-CT-Dx lung window with probability 0.35, else mediastinal; LIDC lung window, mediastinal for solid nodules | |
| figshare_brain_tumor_cheng (3,105) | **released 2D slices**, mixed axial / coronal / sagittal (seen in our cache; the paper does not name planes, D3) | all usable slices | README per-slice min-max | MATLAB orientation (standard display); see F6 |
| brats2021 (2,070), msd_task01 (2,070), brats2021_mgmt (172) | axial | tumour slices, 12 evenly spaced (MGMT: 4 centres) | per-volume percentile over brain voxels | the same slices in 4 sequences |
| prostatex_* / picai_* / promise12 / msd_task05 (about 13k) | axial (acquired plane, oblique kept) | lesion / gland slices, 6-12 | per-volume percentile | |
| acdc_* (3,312) | short axis | 3 per frame / 6 per case | percentile | NC licence (private-only if an MMBU source) |
| msd_task04_hippocampus (1,380) | **all three axes** | labelled slices | percentile | dataset crops upsampled |
| spider_lumbar_spine_mri (708) | sagittal | 5 near mid-sagittal | percentile | cropped to the acquired field of view |
| deeplesion_lesion (460) | released key slices (axial) | the key slice | the slice's own DICOM window (FAQ Q3) | |

**Totals.**
- Axial in radiological display: 125,020 of 163,045 CT+MRI samples (77%).
- The rest: acquisition-plane TotalSegmentator MRI 29,520, short-axis ACDC 3,312, Figshare mixed planes 3,105, MSD04 three-axis 1,380, SPIDER sagittal 708.
- **Rotated / transposed: 0.**
- **CT min-max or full-range mapping: 0.** The widest CT windows are NSCLC's W1700 and the bone windows' W1200-2000.
- **Non-axial brain-tumour MRI:** only the Figshare slices as released. The BraTS family, UCSF-PDGM and UPENN-GBM are axial only.

---

## 3. Dataset papers for the largest and most likely-MMBU volumetric sources

**Method.** A sub-agent did the Paperclip lookups. I spot-checked SLAKE L28-L29, MSD PMC9287542 L145, DeepLesion arXiv 1711.10535 L29-L30 and Cheng PMC4598126 L21/L24 myself; all match.

**Not indexed in Paperclip** (searched by DOI, title and PMC; only citing papers came up):
- Menze 2015 BRATS (10.1109/TMI.2014.2377694);
- Armato 2011 LIDC-IDRI (10.1118/1.3528204);
- Jordan 2022 Pediatric-CT-SEG (10.1002/mp.15485);
- Yan 2018 DeepLesion, J Med Imaging (10.1117/1.JMI.5.3.036501). The same authors' arXiv dataset papers stand in for it.

**General pattern.** No dataset paper prescribes a 2D display window or display orientation. Only DeepLesion and Figshare (Cheng) were released as 2D images. The rest ship volumes (NIfTI or DICOM), so any 2D policy is the benchmark builder's choice. That is why F5-F6 carry the weight.

**D1. TotalSegmentator CT.** Ours: v3.0.0 (`totalsegmentator_ct`, 31,716 samples). The paper describes v1.
- **Source.** "TotalSegmentator: robust segmentation of 104 anatomical structures in CT images", 10.1148/ryai.230024 (arXiv 2208.05868), Paperclip `/papers/arx_2208.05868`.
- **Excerpts.** L23: "All images were resampled to 1.5 mm isotropic resolution." L13: the annotated dataset is released on Zenodo.
- **Authors report.** 3D volumes at 1.5 mm isotropic. No 2D release.
- **Not reported:** plane, window, orientation.
- **Project.** No change from this source. Its isotropy makes coronal / sagittal reformats feasible at true aspect (C5).

**D2. TotalSegmentator MRI.** Ours: `totalsegmentator_mri`, 29,520 samples.
- **Source.** "TotalSegmentator MRI: Robust Sequence-independent Segmentation of Multiple Anatomic Structures in MRI", 10.1148/radiol.241613 (arXiv 2405.19492), `/papers/arx_2405.19492`.
- **Excerpt.** L50: "trained on MRI+CT images with 1.5 mm isotropic resolution (baseline resolution of the training dataset)". The release is volumes on Zenodo (L57).
- **Not reported:** release plane, window, orientation.
- **Project.** No change. Our acquisition-plane rule already yields mixed planes.

**D3. Figshare brain tumour (Cheng).** Ours: figshare v8 (`figshare_brain_tumor_cheng`, 3,105 samples). Likely MMBU source per `docs/mmbu_source_coverage.csv`.
- **Sources.**
  - "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition", 10.1371/journal.pone.0140381, `/papers/PMC4598126`. The DOI is corrected from the brief's hint.
  - "Retrieval of Brain Tumors by Adaptive Spatial Pooling and Fisher Vector Representation", 10.1371/journal.pone.0157112, `/papers/PMC4894628`.
- **Excerpts.**
  - PMC4598126 L21: "only a certain number of slices of brain CE-MRI with a large slice gap, not 3D volume, are acquired ... in-plane resolution of 512×512 with pixel size 0.49×0.49 mm2. The slice thickness is 6 mm".
  - PMC4894628 L26: "Representative slices that have large lesion sizes are selected".
  - PMC4598126 L24 (the authors' own feature preprocessing): "intensity values at the 1st and 99th percentiles were computed and used to scale intensity value to [0, 1] through the min-max method."
- **Authors report.** Released as 2D 512×512 slices, chosen for large lesions.
- **Not reported:** plane and orientation. Our cached renders show axial, coronal and sagittal slices in standard display.
- **Project.** Slice choice is fixed by the release, so no change there. MMBU's two Figshare-like figure items are transposed relative to our renders (F6), which supports C1 (decontamination) and C4 (orientation augmentation).

**D4. BraTS 2021.** Ours: `brats2021`, `brats2021_mgmt`; also `msd_task01_braintumour`.
- **Source.** "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification", arXiv 2107.02314, `/papers/arx_2107.02314`.
- **Excerpt.** L25: "co-registration to the same anatomical template (SRI24), resampling to a uniform isotropic resolution (1mm^3), and finally skull-stripping."
- **Authors report.** 1 mm isotropic, skull-stripped NIfTI volumes in SRI24 space.
- **Not reported:** 2D plane, window, display orientation.
- **Project.** Isotropic data make sagittal and coronal slices true-aspect. MMBU shows a sagittal skull-stripped detection item (F6). This supports C5 for the BraTS family.

**D5. DeepLesion.** Ours: `deeplesion_lesion`, 460 samples (box release); MMBU context-only source. The JMI 2018 paper is not indexed.
- **Sources.**
  - "Deep Lesion Graphs in the Wild ..." arXiv 1711.10535, `/papers/arx_1711.10535`;
  - 3DCE, arXiv 1806.09648, `/papers/arx_1806.09648`.
- **Excerpts.**
  - 1711.10535 L29: "we obtain 32,120 axial CT slices (mostly 512 \times 512) ... There are 1–3 lesions in each image".
  - L30: "The 12-bit CT intensity range is rescaled to floating-point numbers in [0, 255] using a single windowing covering the intensity ranges in lungs, soft tissues, and bones."
  - 1806.09648 L26 (method): "single windowing (-1024–3071 HU)".
- **Authors report.** Axial key slices are released. Their own methods use one very wide window.
- **Project.** Keep our release-documented per-slice DICOM windows (FAQ Q3). The authors' wide window is further precedent for C2's full-range CT mode.

**D6. FUMPE.** Not registered. Candidate for the MMBU PE example (`docs/mmbu_source_coverage.csv`).
- **Source.** "A new dataset of computed-tomography angiography images for computer-aided detection of pulmonary embolism", 10.1038/sdata.2018.180, `/papers/PMC6122162`.
- **Excerpts.** L35: "Each patient archive includes all slices of the corresponding 3D CTA image (stored in the DICOM file format)". L28: "coronal and sagittal reconstructions (in addition to the original axial view)".
- **Authors report.** DICOM volumes, native axial.
- **Not reported:** window.
- **Project.** If it is MMBU's PE source, the wide mapping in F6 was MMBU's choice, not the release's. Registration is outside this note's scope.
- **CAD-PE** (arXiv 2003.13440, `/papers/arx_2003.13440`): full CTPA scans, annotation "in each axial slice" (L34). No official window; L64 is one participant's [-200, 500] HU clip.

**D7. Medical Segmentation Decathlon.** Ours: `msd_task01`-`10`.
- **Sources.** "The Medical Segmentation Decathlon", 10.1038/s41467-022-30695-9, `/papers/PMC9287542`; Simpson et al., arXiv 1902.09063, `/papers/arx_1902.09063`.
- **Excerpts.**
  - PMC9287542 L145: "All images were transposed (without resampling) to the most approximate right-anterior-superior coordinate frame ... (using fslreorient2std) and converted to the NIFTI radiological standard. ... non-quantitative modalities (e.g., MRI) were robust min-max scaled to the same range."
  - 1902.09063 L24: hippocampus "170 sagittal slices".
- **Authors report.** Volumes in an RAS-like array frame. No 2D release, no window.
- **Project.**
  - Turning an RAS array slice into a radiologically displayed image needs a transpose plus flips: our `generic._display` does `slice2d.T[::-1, ::-1]` (L290-L293).
  - A converter that writes `data[:, :, z]` directly produces a 90-degree-rotated image, which is what the two rotated CT thumbnails in F6 look like.
  - This explains how naive NIfTI-to-PNG builders end up with rotated slices. It supports C1 and C4.

**D8. CHAOS.** Ours: `chaos_ct`, `chaos_mri`; SLAKE source.
- **Source.** "CHAOS Challenge -- Combined (CT-MR) Healthy Abdominal Organ Segmentation", 10.1016/j.media.2020.101950 (arXiv 2001.06535), `/papers/arx_2001.06535`.
- **Excerpts.**
  - L75: data "distributed as DICOM files to present the data in its original form".
  - L65 (Table 2): counts "axial slices"; CT 512×512, MR 256×256.
- **Not reported:** window.
- **Project.** No change.

**D9. AMOS 2022.** Ours: `amos22_ct`, `amos22_mri`.
- **Source.** "AMOS: A Large-Scale Abdominal Multi-Organ Benchmark for Versatile Medical Image Segmentation", arXiv 2206.08023, `/papers/arx_2206.08023`.
- **Excerpts.**
  - L35: "distributed in multiple formats (e.g., DICOM, NIFTI)".
  - L105: "labeling was performed slice-by-slice in the sagittal plane".
  - L118 (baseline preprocessing): "clip the HU values ... to the [-991, 362] range".
- **Authors report.** Volumes. Annotation was done in the sagittal plane.
- **Not reported:** an official 2D release or display window.
- **Project.** No change. Slice spacing of up to 5-6 mm (L42) makes AMOS a poor C5 candidate.

**D10. RibFrac.** Ours: `ribfrac_fracture(_type)`.
- **Source.** "Deep-learning-assisted detection and segmentation of rib fractures from CT scans: Development and validation of FracNet", 10.1016/j.ebiom.2020.103106, `/papers/PMC7670192`.
- **Excerpts.**
  - L43: VOIs delineated "on axial CT images".
  - L60 (model preprocessing): "clipped to the bone window (level=450, width=1100)".
- **Project.** This matches our bone windows. No change.

**D11. SLAKE.** Not a training source. It is the benchmark MMBU compares against, and its images come from MSD and CHAOS.
- **Source.** "SLAKE: A Semantically-Labeled Knowledge-Enhanced Dataset for Medical Visual Question Answering", arXiv 2102.09542, `/papers/arx_2102.09542`.
- **Excerpts.**
  - L28: "From [7] and [9], we randomly choose 463 single-slice images from 3D volume cases."
  - L29: "All CTs and MRIs are axial single-slice."
- **Authors report.** Random axial slices.
- **Not reported:** window.
- **Project.** Another benchmark builder chose slices at random rather than label-driven. That matters little for us: MMBU's grounded and detection items must contain the labelled structure. No change.

**D12. Not indexed:** Pediatric-CT-SEG and LIDC-IDRI. Our adapters follow the TCIA DICOM geometry (axial series, ImageOrientationPatient). No paper evidence either way.

---

## 4. Comparison

| Dimension | MMBU: reported | MMBU: inferred (strength) | Ours | Gap? |
|---|---|---|---|---|
| Format | PNG from DICOM / NIfTI (F1) | stored at most 512 px, mostly JPEG q75 (aggregate dev statistics; `harness_view.py` L29-L31) | storage resize + JPEG + pad in `harness_view` | no |
| Plane | not reported | mostly axial; some sagittal (F6; the GMAI subset uses all three axes, F4-F5) (moderate) | 77% axial; non-axial only in MSK, cardiac, hippocampus and Figshare | partial: no reformats of brain-tumour or abdominal volumes |
| Slice choice | not reported | GMAI subset: every slice passing the aspect rule, with masks (F5) (moderate) | label-driven, at most K evenly spaced (or largest section) | no change proposed (label-driven sampling suits grounded and detection tasks; MMBU items are labelled by construction) |
| Display orientation | not reported | mixed: radiological, rotated 90 degrees, transposed (F6) (moderate) | always radiological | **yes** |
| CT intensity | not reported | mixed: volume min-max (GMAI subset, F5; two of three CT figure items) and clinical-looking windows (moderate) | clinical windows only | **yes** |
| MRI intensity | not reported | min-max (GMAI subset, F5); figure MRIs consistent with it (weak) | per-volume percentile 0-1 / 99-99.9 | small |
| Crop / pad | not reported | full field of view, no body crop (F6) | full field of view; `pad_to_512` at view time | no |
| Public vs private policy | same task families, overlapping modalities, different sources (F7) | n/a | n/a | unknown; see open questions |
| Laterality | not reported for MMBU; GMAI merged left/right (F4) | rotated / transposed slices make on-screen side unreliable for some items | left/right labels kept, radiological display | relevant to C4 |

---

## 5. Proposed pipeline changes

Each proposal is framed as robustness to a documented variation, not as copying any dev item. Before C2-C5, run the cheap sensitivity check in C0 to decide whether they are worth the rerender.

**C0. Gate: measure sensitivity on our own held-out items (no dev access).**
- **Method.** Re-render MSV radiology items (from our holdout) in three ways: (a) volume min-max intensity, (b) the 7 non-identity dihedral orientations, (c) sagittal / coronal reformats where the source is isotropic. Score the current checkpoint on them against the standard renders.
- **Evidence.** F5-F6 show these variants occur in MMBU.
- **Expected effect.** It shows whether the model is brittle to them. If a variant costs less than about 1 point, the matching training change can wait.

**C1. Decontamination: add orientation variants on the reference side, and test intensity robustness (compliance section 4; needs user approval before implementation).**
- **Evidence.**
  - F6: two Figshare-like MMBU images are transposes of our renders, and two CT thumbnails are rotated 90 degrees.
  - `hashing.py` L20 has no rotation, transpose or flip variant.
  - DCT hashes are not rotation-invariant.
  - Figshare has no official train/test split (`figshare_brain_tumor_cheng.yaml` L29: "no separate test set is defined"), so dedup is the only mechanism that removes dev copies. The organizers endorsed excluding public-dev copies where no official split exists (`docs/office_hours_log.md` row 2026-10-19 to 11-17; relayed, not independently verified).
- **Change.**
  - Hash all 8 dihedral orientations of each reference image (raw and depad), and recalibrate the long-hash cutoff on training-only pairs as was done for `msd01_test`.
  - Separately, measure the long-hash distance between the same training slice rendered with a clinical window and with volume min-max (any CT volume still on disk, or one re-fetched MSD case). If it exceeds the 0.24 positive bound, also hash a min-max rendering of each CT / MRI candidate slice.
- **Expected effect.** Rotated or transposed copies of our training slices in the dev reference set get caught. Today they would pass, which leaves an undetected example overlap for Figshare and other volumetric sources.
- **Cost.** About 8x more reference rows and some extra false positives. Hits stay counts only (compliance section 4).

**C2. CT: add a volume min-max intensity mode.**
- **Evidence.**
  - F4-F5: the GMAI subset, whose image identity is shared with MMBU, uses SA-Med2D self-min-max.
  - F6: the PE example maps about -1150..+1650 HU; the Radiology / Classification thumbnail shows grey air inside the field of view.
  - Ours: no CT render resembles this (section 2).
- **Change.**
  - For a per-case share of CT slices (start at about 20%), map (x - min) / (max - min) over the **volume's** stored voxel values, including the out-of-field fill, then multiply by 255.
  - Keep the dataset's clinical windows for the rest.
  - Implement once in `generic._to_uint8` / `CT_WINDOWS` handling, and in the custom adapters that draw their own windows: TotalSegmentator CT, pediatric, AMOS, KiTS, RibFrac, LIDC, NSCLC, Lung-PET-CT-Dx, spine-mets, HCC-TACE, Prostate-AEC.
  - New renders must go through dedup again.
- **Expected effect.** Coverage of a low-contrast CT appearance now absent from about 95k CT samples. It should help items from the GMAI subset and any MMBU source converted the same way. The magnitude is unknown; C0 measures it.

**C3. MRI: allow the window to reach the volume extremes (weaker evidence; optional).**
- **Evidence.** F5 (the SA-Med2D min-max protocol) and F6 (figure MRIs not saturated at the 99th percentile; two images).
- **Change.** For about 20% of volumes use lo = min and hi = max, i.e. widen `mri_percentiles` hi to include 100. Keep the current draw for the rest.
- **Expected effect.** Slightly darker, lower-contrast MRI renders are covered. Low risk.

**C4. Orientation augmentation for volumetric and Figshare slices.**
- **Evidence.** F6 (rotated CT, transposed Figshare-like MRI). It also fulfils the unimplemented `MMBU_PLAN.md` L253 / feat-013 item.
- **Change.**
  - Apply one of the 7 non-identity dihedral transforms to about 20% of CT / MRI slices. Transform image, mask and boxes together; boxes stay in the stored frame.
  - Restrict it to records whose labels, options and metadata carry no laterality (no left/right natives). GMAI's left/right merge (F4) shows benchmark builders treat side as unreliable.
  - Figshare slices should be included, since both Figshare-like MMBU examples are transposed.
- **Expected effect.** Robustness to non-radiological display without teaching wrong laterality.
- **Risk.** Fewer anatomy-position cues on some items. Keep about 80% canonical.

**C5. Non-axial reformats for isotropic volumes.**
- **Evidence.** F5 ("split all 3D images along three axes") and F6 (sagittal BraTS-like detection item).
- **Change.**
  - Add sagittal and coronal slices for about 15-20% of renders from near-isotropic sources: the BraTS family (1 mm isotropic), UCSF-PDGM, UPENN-GBM, TotalSegmentator CT (1.5 mm isotropic), and others with through-plane spacing at most 1.5 mm.
  - Use the existing `_display` conventions and keep the SA-Med2D aspect rule (short edge at least half the long edge).
  - Drop left/right labels on sagittal slices, as `totalsegmentator_mri` already does.
- **Expected effect.** Coverage of non-axial brain and abdominal views. Today these come only from Figshare and the MSK / cardiac sets.

**No change (evidence does not support one).**
- Label-driven slice selection.
- Full field of view (no body crop).
- The storage resize / pad policy, which already follows aggregate dev statistics.
- DeepLesion's own DICOM windows.
- Figshare's README min-max.
- Axial radiological display as the majority rendering.

---

## 6. Open questions

1. **How large is the GMAI-MMBench subset of MMBU, and which modalities does it cover?** Not reported (F3). It sets how much weight the SA-Med2D protocol deserves for MMBU radiology as a whole.
2. **Do the public dev and private sets share one preparation policy?** Not reported (F7). A methodological question at office hours ("how were 3D volumes converted to 2D: plane, window, orientation?") would settle it. Asking is an outward-facing action, so the user decides; answers go to `docs/office_hours_log.md`.
3. **Is an aggregate radiology statistic on the quarantined dev set within compliance section 2 use (a)?** Examples would be the share of CT items with air above black, or with rotated anatomy. Use (a) lists examples such as size histogram and JPEG quality. A per-modality split needs item metadata, so this needs an explicit user decision. I did not compute it.
4. **How does MMBU handle laterality?** GMAI merged left/right (F4). MMBU is not reported. This decides how strictly C4 must exclude lateral labels.
5. **Did MMBU resample through-plane when it reformatted?** SA-Med2D does not say, so anisotropic reformats could appear squashed. Not reported; C5 keeps square pixels.
6. **How robust is the long hash to intensity remapping?** Window vs min-max, unmeasured (C1). If it is weak, the same blind spot applies to every CT reference set, not only dev.
