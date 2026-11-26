"""GMAI-VL-5.5M audit (audit sample only; user approval 2026-11-26; no training use).

  uv run python tools/gmai_vl_audit.py download    # guard + ledger gated: 3 annotation JSONLs + images_chunk_001.zip
  uv run python tools/gmai_vl_audit.py compose     # rows per subset, path structure, inferred source / task / modality
  uv run python tools/gmai_vl_audit.py formats     # answer formats, answer lengths, explicit class labels
  uv run python tools/gmai_vl_audit.py coverage    # inferred sources vs registry, ledger, inventory, MMBU source list
  uv run python tools/gmai_vl_audit.py splits      # official test/val evidence (path tokens, official case lists)
  uv run python tools/gmai_vl_audit.py labels      # GMAI class names vs our registry labels on matched images
  uv run python tools/gmai_vl_audit.py hashes [--workers 16]   # chunk-001 images vs each reference hash set
  uv run python tools/gmai_vl_audit.py all         # every analysis step (not download)

Scope: the ledger row gmai_vl_5_5m_audit (registry entry data_engine/registry/datasets/gmai_vl_5_5m_audit.yaml) covers
only the four files listed in APPROVED_FILES; the download step refuses anything else. Outputs are JSON summaries (no
images, no per-item benchmark data) under /home/prachh/work/mmbu/tmp/gmai_vl_audit/. Reference-hash results are
counts per reference set only and never drive weighting or prioritization (docs/compliance.md section 4); reference
sets are read only through data_engine.decontam. Results and method: docs/gmai_vl_audit_2026-11-26.md.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")             # shared node: cap per-process BLAS/OpenMP threads

import argparse
import csv
import json
import re
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DS_ID = "gmai_vl_5_5m_audit"
HF_REPO = "General-Medical-AI/GMAI-VL-5.5M"
RAW = Path("/home/prachh/work/mmbu/raw/gmai_vl_audit")
ANN = RAW / "_downloads"
OUT = Path("/home/prachh/work/mmbu/tmp/gmai_vl_audit")
COMPACT = Path("/home/prachh/work/mmbu/compact")
REF_HASHES = Path("/home/prachh/work/mmbu/reference_hashes")
TS_META = Path("/home/prachh/work/mmbu/raw/totalsegmentator_ct/_downloads/meta_v3.0.0.csv")
MIN_FREE_GB = 300
APPROVED_FILES = (
    "GMAI-VL-5.5M-OpenSource/annotations/GMAI-MM-Caption-1.7M.jsonl",
    "GMAI-VL-5.5M-OpenSource/annotations/GMAI-MM-Instrunct-0.9M.jsonl",
    "GMAI-VL-5.5M-OpenSource/annotations/GMAI-MM-Percept-1.3M.jsonl",
    "GMAI-VL-5.5M-OpenSource/zips/images_chunk_001.zip",
)
SUBSETS = {"caption": "GMAI-MM-Caption-1.7M.jsonl", "instruct": "GMAI-MM-Instrunct-0.9M.jsonl",
           "percept": "GMAI-MM-Percept-1.3M.jsonl"}

TASKS = {"cls": "2D classification", "det": "2D detection", "semantic_seg": "2D segmentation -> region/box QA",
         "3d_seg_images": "3D segmentation slice -> box grounding",
         "3d_seg_images_grounding": "3D slice -> multi-structure grounding"}
MODALITIES = {"mr_unknown": "MRI", "MR": "MRI", "ct": "CT", "ct_2d": "CT", "CT": "CT", "PET": "PET", "x_ray": "X-ray",
              "ultrasound": "ultrasound", "fundus_photography": "fundus photography", "oct": "OCT",
              "dermoscopy": "dermoscopy", "histopathology": "pathology/cytology", "pathology": "pathology/cytology",
              "microscopy_images": "microscopy", "microscopy": "microscopy", "endoscopy": "endoscopy",
              "colposcopy": "colposcopy", "infrared_reflectance_imaging": "infrared reflectance"}

# Inferred source per GMAI dataset folder (images/<2d|image-text>/<task>/<modality>/<folder>/...).
# canonical name | our registry ids holding the same data | dataset-card 'restricted' entry this folder corresponds to
# | our excluded-dataset entry (configs/denylist.yaml) | unique substring of docs/mmbu_source_coverage.csv source_name
# Inference is from folder and file names only (documented per row in docs/gmai_vl_audit_2026-11-26.md).
S = lambda name, reg=(), card="", excl="", mmbu="": {"source": name, "registry": tuple(reg), "card_restricted": card,  # noqa: E731
                                                     "excluded": excl, "mmbu": mmbu}
PANNUKE = tuple(f"pannuke_{t}" for t in ("adrenal_gland", "bile_duct", "bladder", "breast", "cervix", "colon", "esophagus",
                                         "headneck", "kidney", "liver", "lung", "ovarian", "pancreatic", "prostate", "skin",
                                         "stomach", "testis", "thyroid", "uterus"))
SOURCE_MAP = {
    "acrima": S("ACRIMA", excl="ACRIMA"),
    "adam": S("iChallenge-AMD (ADAM)"), "ichallenge_adam_task2": S("iChallenge-AMD (ADAM)"),
    "AMOS_MR": S("AMOS22 (MRI)", ["amos22_mri"]),
    "AOD_14800": S("Augmented Ocular Diseases (AOD, Kaggle)"),
    "AutoPET": S("autoPET FDG-PET/CT", ["autopet_fdg_lesions", "autopet_fdg_diagnosis"]),
    "Bacteria_detection": S("Bacteria detection (darkfield, Kaggle)"),
    "bbbc041": S("BBBC041 (P. vivax blood smears)"),
    "bcss": S("BCSS", ["bcss"]),
    "BEH_634": S("BEH glaucoma fundus (Kaggle)"),
    "BiDR_2838": S("BiDR fundus (Roboflow export)"),
    "BioMediTech": S("BioMediTech RPE", ["biomeditech_rpe"]),
    "blood_cell_images_dataset": S("Blood Cell Images (Kaggle, Mooney)", ["blood_cell_images_mooney"]),
    "bloodcell": S("BCCD (Roboflow export)", ["bccd"]),
    "Bone_Marrow_Cytomorphology": S("Bone Marrow Cytomorphology (MLL)", ["bone_marrow_cytomorphology_mll"],
                                    mmbu="Bone-Marrow-Cytomorphology_MLL"),
    **{f"breakhis_{m}": S("BreakHis", ["breakhis"], mmbu="BreakHis") for m in ("40x", "100x", "200x", "400x")},
    "Breast_Cancer_cell_seg": S("UCSB breast cancer cell segmentation"),
    "C_NMC_2019": S("C-NMC 2019", ["c_nmc_2019"]), "leukemia": S("C-NMC 2019", ["c_nmc_2019"]),
    "cell_images_malaria": S("NLM malaria thin-smear cell images", ["nlm_malaria_thin_cell_images"]),
    "chase": S("CHASE_DB1"),
    "chest_ct_scan": S("Chest CT-scan images (Kaggle)"),
    "Chest_Image_Pneum": S("SIIM-ACR pneumothorax (Kaggle masks)", card="Pneumothorax Masks X-Ray / SIIM-ACR Pneumothorax Segmentation"),
    "chest_x_ray": S("Kermany pediatric CXR", ["kermany2018_cxr"]),
    "coronahack": S("CoronaHack CXR (Kermany CXR + COVID)", ["kermany2018_cxr"]),
    "chest_x_ray_pa": S("Chest X-ray COVID-19 & pneumonia (Kaggle)"),
    "ChestX-Det": S("ChestX-Det", ["chestx_det", "nih_chestxray14"], mmbu="ChestX-Det (Deepwise"),
    "ChestX-Det_det": S("ChestX-Det", ["chestx_det", "nih_chestxray14"], mmbu="ChestX-Det (Deepwise"),
    "COVID-19-CT-CXR_det": S("COVID-19-CT-CXR (PMC figures)"), "covid_19_ct_cxr": S("COVID-19-CT-CXR (PMC figures)"),
    "covid19_radio_data": S("COVID-19 Radiography Database (Kaggle)"),
    "covid_19_image_dataset": S("COVID-19 Image Dataset (Kaggle)"),
    "covid_ct_covid_ct": S("COVID-CT (UCSD-AI4H)"),
    "covidgr": S("COVIDGR"),
    "covidxcxr_2": S("COVIDx CXR-2", card="COVIDx_CXR-4 (related version)"),
    "cranium": S("Brain CT hemorrhage ('cranium')"), "Cranium": S("Brain CT hemorrhage ('cranium')"),
    "crc100k": S("NCT-CRC-HE-100K", ["nct_crc_he_100k"], mmbu="NCT-CRC-HE-100K"),
    "CT_diagnosis_of_COVID-19": S("CT diagnosis of COVID-19 (unknown)"),
    "cvc_clinicdb": S("CVC-ClinicDB", ["cvc_clinicdb"], mmbu="CVC-ClinicDB"),
    "DDTI": S("DDTI thyroid ultrasound"),
    "deepdr_task1": S("DeepDRiD", ["deepdrid_dr_grading"], mmbu="[inferred] diabetic-retinopathy grading"),
    "deepdr_task2": S("DeepDRiD", ["deepdrid_overall_quality"]),
    "deepdr_task3": S("DeepDRiD", ["deepdrid_uwf_dr_grading"], mmbu="[inferred] diabetic-retinopathy grading"),
    "derm7pt": S("Derm7pt"),
    "diabetic": S("EyePACS (Kaggle DR 2015)", mmbu="EyePACS (Kaggle"), "eyepacs": S("EyePACS (Kaggle DR 2015)", mmbu="EyePACS (Kaggle"),
    "drac2022": S("DRAC 2022 (UW-OCTA)", mmbu="OCT-angiography lesion box"),
    "drac2022_taska1": S("DRAC 2022 (UW-OCTA)", mmbu="OCT-angiography lesion box"),
    "drimdb": S("DRIMDB"),
    "EndoCV2020-Sub_Challenge2_task2": S("EDD2020", mmbu="EDD2020"), "EndoCV2020_EDD_det": S("EDD2020", mmbu="EDD2020"),
    "EndoCV2020_EDD_seg": S("EDD2020", mmbu="EDD2020"),
    "EndoCV2020_EAD_det": S("EAD2020", ["ead2020_artefacts"]),
    "EndoVIs15_IST": S("EndoVis 2015 instrument segmentation", card="EndoVis15 (probable)"),
    "Eye_OCT_Rabbani_2015": S("Rabbani 2015 OCT (Isfahan; unconfirmed)"),
    "fizpatrick17k": S("Fitzpatrick17k", excl="Fitzpatrick17k"),
    "fusc2021": S("FUSeg 2021 foot ulcers"),
    "glas": S("GlaS"),
    "glaucoma_detection": S("Glaucoma detection (Kaggle)"),
    "hrf": S("HRF", excl="HRF"), "hrf_quality_cls": S("HRF", excl="HRF"),
    "hushem": S("HuSHeM sperm heads"),
    "IDRID": S("IDRiD", ["idrid_segmentation"]),
    "intel_moblileodt_cervical_cancer_screening": S("Intel & MobileODT cervical screening (Kaggle competition)"),
    "isbi2016_part3": S("ISIC 2016", ["isic2016_task1_3"]),
    "isic2016_task2b_streaks": S("ISIC 2016", ["isic2016_task2b"]),
    "isic2018": S("ISIC 2018 Task 3 (HAM10000)", ["isic2018_task3"], mmbu="HAM10000"),
    "isic2018_task2": S("ISIC 2018 Task 2", ["isic2018_task1_2"]),
    "isic2019": S("ISIC 2019", ["isic2019"], mmbu="BCN_20000"),
    "isic2020": S("ISIC 2020", ["isic2020_diagnosis", "isic2020_malignancy"]),
    "jsiec": S("JSIEC", excl="JSIEC"),
    "kidney_boundary_detection": S("EndoVis 2017 kidney boundary detection", card="EndoVis 2017 - KBD"),
    "Knee_Osteoarthritis_Dataset": S("Knee osteoarthritis KL grades (OAI-derived, Kaggle)"),
    "kvasir_seg_aliyun": S("Kvasir-SEG", ["kvasir_seg", "hyperkvasir"], card="Kvasir-SEG", mmbu="Kvasir-SEG (polyp"),
    "lc25000": S("LC25000", ["lc25000_colon", "lc25000_lung"]),
    "lysto": S("LYSTO"),
    "m2caiSeg": S("m2caiSeg", ["m2caiseg"]),
    "malignant_lymphoma_classification": S("Malignant lymphoma (IICBU 2008)"),
    **{f"mhsma_{p}": S("MHSMA sperm morphology") for p in ("acrosome", "head", "tail", "vacuole")},
    "MIAS": S("mini-MIAS", excl="MIAS", mmbu="MIAS / mini-MIAS"),
    "monkeypox": S("Mpox Skin Lesion Dataset (MSLD)", mmbu="Mpox Skin Lesion"),
    "OCT2017": S("Kermany OCT", ["kermany2018_oct"]),
    "Retina-OCT-C8": S("Retinal OCT C8 (Kaggle composite incl. Kermany OCT)", ["kermany2018_oct"]),
    "OLIVES_fundus_photography": S("OLIVES", ["olives_nir_diagnosis"], mmbu="OLIVES (Ophthalmic"),
    "Osteosarcoma_Tumor_Assessment": S("Osteosarcoma tumor assessment", ["osteosarcoma_tumor_assessment"]),
    "PAD-UFES-20": S("PAD-UFES-20", ["pad_ufes_20"]),
    "palm19": S("PALM 2019 (iChallenge-PM)"),
    "pannuke": S("PanNuke", PANNUKE, mmbu="PanNuke"),
    "PARAGUAY_757": S("Paraguay DR fundus", ["paraguay_dr_fundus"], mmbu="[inferred] diabetic-retinopathy grading"),
    "pulmonary_chest_x_ray_montgomery": S("NLM Montgomery TB CXR", card="MontgomerySet"),
    "RadImageNet": S("RadImageNet", excl="RadImageNet"),
    "ravir": S("RAVIR"),
    "rimonedl": S("RIM-ONE DL"),
    "Robotic_instument_seg": S("EndoVis 2017 robotic instrument segmentation",
                               ["endovis2017_ris_binary", "endovis2017_ris_parts", "endovis2017_ris_types"], card="EndoVis 2017 - RIS"),
    "rose": S("ROSE (OCTA vessels)"),
    "RUS_CHN": S("RUS-CHN hand radiograph joints"),
    "SARAS-MESAD": S("SARAS-MESAD surgeon action detection"),
    "SARS-COV-2": S("SARS-CoV-2 CT-scan dataset (Soares)"),
    "segpc2021": S("SegPC 2021"),
    "siim_covid19": S("SIIM-FISABIO-RSNA COVID-19 (Kaggle competition)"),
    "SLN-Breast": S("SLN-Breast (TCIA)"),
    "sz_cxr": S("NLM Shenzhen TB CXR (ChinaSet)", card="ChinaSet"),
    "TotalSegmentator_v2": S("TotalSegmentator", ["totalsegmentator_ct"]),
    "yangxi": S("'yangxi' eye-axis fundus set (unknown)"),
}

SPLIT_TOKENS = {"test": {"test", "testing", "imagests", "ts", "prelim"}, "val": {"val", "valid", "validation", "imagesva"}}
GENERIC_DIRS = {"images", "image", "train", "training", "val", "valid", "validation", "test", "testing", "imgs", "raw_img",
                "uncompresses_data", "data"}
REF_RE = re.compile(r"<ref>(.*?)</ref>", re.S)
BOX_RE = re.compile(r"<box>\s*\[(.*?)\]\s*</box>", re.S)
OPT_RE = re.compile(r"(?:^|[\s(])([A-F])[).:]\s")
CJK_RE = re.compile(r"[一-鿿]")
NUM_RE = re.compile(r"^\s*-?\d+(\.\d+)?\s*\.?\s*$")


# ------------------------------------------------------------------------------------------------------------ helpers
def parse_image_path(path: str) -> dict | None:
    """images/<root>/<task>/<modality>/<folder>/<rest...> -> fields (None if the path does not follow the layout)."""
    parts = path.strip("/").split("/")
    if parts and parts[0] == "images":
        parts = parts[1:]
    if len(parts) < 5:
        return None
    root, task, modality, folder = parts[:4]
    return {"root": root, "task": task, "modality_dir": modality, "folder": folder, "rest": parts[4:],
            "task_label": TASKS.get(task, task), "modality": MODALITIES.get(modality, modality)}


def source_of(folder: str) -> dict:
    return SOURCE_MAP.get(folder) or S(folder)


def split_evidence(path: str) -> str:
    """'test' / 'val' / '' from path tokens (directory and file-name words)."""
    toks = {t for t in re.split(r"[/_\-. ()]+", path.lower()) if t}
    if toks & SPLIT_TOKENS["test"] - {"ts"} or "imagests" in toks:
        return "test"
    if toks & SPLIT_TOKENS["val"]:
        return "val"
    return ""


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(s).lower()).split())


def pairs(row: dict) -> list[tuple[str, str]]:
    conv = row.get("conversations") or []
    out = []
    for i in range(0, len(conv) - 1, 2):
        if conv[i].get("from") == "human" and conv[i + 1].get("from") == "gpt":
            out.append((conv[i].get("value", ""), conv[i + 1].get("value", "")))
    return out


def answer_format(subset: str, question: str, answer: str) -> str:
    q, a = question.replace("<image>", " "), answer.strip()
    if "<box>" in a:
        return "box_output"
    if "<box>" in q and "<ref>" in a and len(a.split()) <= 25:
        return "region_label"
    letters = set(OPT_RE.findall(" " + q))
    if len(letters) >= 2 and len(a) <= 200 and re.match(r"^\(?([A-F])\)?([).:]|\s|$)", a):
        return "multiple_choice"
    if len(letters) >= 2 and len(a.split()) <= 12:
        return "multiple_choice"
    low = a.lower()
    if re.match(r"^(yes|no)\b", low) and len(a.split()) <= 25:
        return "yes_no"
    if NUM_RE.match(a):
        return "count_number"
    n = len(CJK_RE.findall(a)) // 2 if CJK_RE.search(a) else len(a.split())
    if n <= 12:
        return "short_answer"
    return "caption" if subset == "caption" else "open_ended"


def explicit_labels(row: dict) -> list[tuple[str, str]]:
    out = [("label_field", str(row["label"]))] if row.get("label") else []
    for _, a in pairs(row):
        out += [("ref", m.strip()) for m in REF_RE.findall(a)]
    return out


def boxes_in(text: str) -> list[list[float]]:
    """All boxes of '<box>[[x1,y1,x2,y2],...]</box>' or '<box>[x1,y1,x2,y2]</box>' (GMAI frame: 0..1000)."""
    out = []
    for body in BOX_RE.findall(text):
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", body)]
        out += [nums[i:i + 4] for i in range(0, len(nums) - 3, 4)]
    return out


def ref_box_pairs(text: str) -> list[tuple[str, list[float]]]:
    """(class, box) for every '<ref>c</ref><box>...</box>' in an answer."""
    out = []
    for m in re.finditer(r"<ref>(.*?)</ref>\s*(<box>.*?</box>)", text, re.S):
        out += [(m.group(1).strip(), b) for b in boxes_in(m.group(2))]
    return out


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def class_dir(rest: list[str]) -> str | None:
    """Class directory encoded in the path, if any: the deepest non-generic directory above the file."""
    dirs = [d for d in rest[:-1] if d.lower() not in GENERIC_DIRS]
    return dirs[-1] if dirs else None


def iter_rows(subsets=SUBSETS):
    for s in subsets:
        with open(ANN / SUBSETS[s]) as f:
            for line in f:
                yield s, json.loads(line)


def first_image(row: dict) -> str:
    img = row.get("image")
    return img[0] if isinstance(img, list) else img


def chunk_files() -> set[str]:
    """Image paths (GMAI form 'images/...') present in the extracted images_chunk_001.zip."""
    out = set()
    for top in ("2d", "image-text"):
        base = RAW / top
        if base.exists():
            out |= {"images/" + p.relative_to(RAW).as_posix() for p in base.rglob("*") if p.is_file()}
    return out


def pct(n, d) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def dump(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False))
    print(f"-> {p}")
    return p


# ----------------------------------------------------------------------------------------------------------- download
def approved_scope(entry: dict) -> list[str]:
    """Repo paths of the entry's download refs; refuses anything outside the approved audit sample."""
    paths = []
    for ref in entry["source"].get("download", []):
        m = re.match(r"https://huggingface\.co/datasets/([^/]+/[^/]+)/resolve/[0-9a-f]{40}/(.+)$", str(ref.get("ref", "")))
        if not m or m.group(1) != HF_REPO or m.group(2) not in APPROVED_FILES:
            raise SystemExit(f"{DS_ID}: download ref outside the approved audit scope: {ref.get('ref')}")
        paths.append(m.group(2))
    if sorted(paths) != sorted(APPROVED_FILES):
        raise SystemExit(f"{DS_ID}: download refs {sorted(paths)} != approved audit files")
    return paths


def cmd_download(a) -> int:
    from data_engine.download import download_dataset
    from data_engine.guard import assert_allowed_hf_repo
    from data_engine.registry.ledger import assert_download_allowed, load_entries, load_ledger
    entries, ledger = load_entries(), load_ledger()
    entry = entries[DS_ID]
    assert_allowed_hf_repo(HF_REPO, purpose="audit")
    approved_scope(entry)
    size_gb = sum(float(r.get("size_gb") or 0) for r in entry["source"]["download"])
    free = shutil.disk_usage("/home").free / 1e9
    if free - 2 * size_gb < MIN_FREE_GB:              # archive + its extraction coexist briefly
        raise SystemExit(f"/home has {free:.0f} GB free; the audit needs {2 * size_gb:.0f} GB and {MIN_FREE_GB} GB must stay free")
    for ref in entry["source"]["download"]:
        assert_download_allowed(DS_ID, ref["ref"], ledger, entries)
    log = download_dataset(DS_ID, ledger=ledger, entries=entries, dry_run=a.dry_run)
    print(json.dumps({k: log.get(k) for k in ("dataset_id", "group", "human_actions", "skipped", "flags", "deferred")}
                     | {"files": log.get("files")}, indent=1, default=str))
    return 0


# ------------------------------------------------------------------------------------------------------------ compose
def cmd_compose(a) -> dict:
    rows, imgs = Counter(), defaultdict(set)
    by_folder = defaultdict(Counter)
    by_mod_rows, by_mod_imgs = defaultdict(Counter), defaultdict(set)
    by_task_rows, by_task_imgs = defaultdict(Counter), defaultdict(set)
    by_src_rows, by_src_imgs = defaultdict(Counter), defaultdict(set)
    bad_paths, depth, cjk, multi_img, examples = Counter(), Counter(), Counter(), Counter(), {}
    for s, r in iter_rows():
        img = first_image(r)
        rows[s] += 1
        imgs[s].add(img)
        if isinstance(r.get("image"), list) and len(r["image"]) > 1:
            multi_img[s] += 1
        if any(CJK_RE.search(t.get("value", "")) for t in r.get("conversations") or []):
            cjk[s] += 1
        p = parse_image_path(img)
        if p is None:
            bad_paths[s] += 1
            continue
        depth[len(p["rest"])] += 1
        src = source_of(p["folder"])["source"]
        by_folder[(p["task"], p["modality_dir"], p["folder"])][s] += 1
        by_mod_rows[p["modality"]][s] += 1
        by_mod_imgs[p["modality"]].add(img)
        by_task_rows[p["task_label"]][s] += 1
        by_task_imgs[p["task_label"]].add(img)
        by_src_rows[src][s] += 1
        by_src_imgs[src].add(img)
        examples.setdefault(p["folder"], img)
    chunk = chunk_files()
    all_imgs = set().union(*imgs.values())
    res = {
        "rows": dict(rows), "rows_total": sum(rows.values()),
        "distinct_images": {s: len(v) for s, v in imgs.items()}, "distinct_images_total": len(all_imgs),
        "rows_with_chinese_text": {s: [n, pct(n, rows[s])] for s, n in cjk.items()},
        "rows_with_multiple_images": dict(multi_img), "unparsed_paths": dict(bad_paths),
        "path_depth_below_folder": dict(sorted(depth.items())),
        "folders": len({k[2] for k in by_folder}), "folder_task_modality_keys": len(by_folder),
        "distinct_inferred_sources": len(by_src_rows),
        "chunk001": {"files": len(chunk), "annotated_images_in_chunk": len(all_imgs & chunk),
                     "chunk_files_without_annotation": len(chunk - all_imgs)},
        "by_modality": {m: {"rows": dict(c), "images": len(by_mod_imgs[m])} for m, c in
                        sorted(by_mod_rows.items(), key=lambda kv: -len(by_mod_imgs[kv[0]]))},
        "by_task": {t: {"rows": dict(c), "images": len(by_task_imgs[t])} for t, c in by_task_rows.items()},
        "by_source": {k: {"rows": dict(c), "rows_total": sum(c.values()), "images": len(by_src_imgs[k]),
                          "images_in_chunk001": len(by_src_imgs[k] & chunk)}
                      for k, c in sorted(by_src_rows.items(), key=lambda kv: -len(by_src_imgs[kv[0]]))},
        "by_folder": [{"task": t, "modality_dir": m, "folder": f, "source": source_of(f)["source"], "rows": dict(c),
                       "example": examples.get(f)} for (t, m, f), c in sorted(by_folder.items(), key=lambda kv: kv[0][2].lower())],
        "unmapped_folders": sorted({k[2] for k in by_folder} - set(SOURCE_MAP)),
    }
    dump("composition", res)
    return res


# ------------------------------------------------------------------------------------------------------------ formats
def cmd_formats(a) -> dict:
    fmt_pairs, fmt_rows = defaultdict(Counter), defaultdict(Counter)
    lens, lens_by_fmt = defaultdict(list), defaultdict(list)
    explicit, label_field, ref_rows = Counter(), Counter(), Counter()
    rows = Counter()
    examples = defaultdict(list)
    for s, r in iter_rows():
        rows[s] += 1
        ps = pairs(r)
        fmts = [answer_format(s, q, ans) for q, ans in ps]
        for (q, ans), f in zip(ps, fmts):
            fmt_pairs[s][f] += 1
            if not CJK_RE.search(ans):
                n = len(ans.split())
                lens[s].append(n)
                lens_by_fmt[(s, f)].append(n)
            if len(examples[(s, f)]) < 3 and rows[s] % 997 == 0:
                examples[(s, f)].append({"q": q[:220], "a": ans[:220]})
        if fmts:
            fmt_rows[s][Counter(fmts).most_common(1)[0][0]] += 1
        labs = explicit_labels(r)
        if labs:
            explicit[s] += 1
        if r.get("label"):
            label_field[s] += 1
        if any(k == "ref" for k, _ in labs):
            ref_rows[s] += 1

    def stats(v):
        if not v:
            return {}
        v = sorted(v)
        return {"n": len(v), "median": statistics.median(v), "p10": v[len(v) // 10], "p90": v[(9 * len(v)) // 10],
                "mean": round(sum(v) / len(v), 1)}
    res = {
        "qa_pairs_by_format": {s: dict(c.most_common()) for s, c in fmt_pairs.items()},
        "qa_pairs_by_format_pct": {s: {f: pct(n, sum(c.values())) for f, n in c.most_common()} for s, c in fmt_pairs.items()},
        "rows_by_main_format": {s: dict(c.most_common()) for s, c in fmt_rows.items()},
        "answer_words": {s: stats(v) for s, v in lens.items()},
        "answer_words_by_format": {f"{s}/{f}": stats(v) for (s, f), v in sorted(lens_by_fmt.items())},
        "rows_with_explicit_label": {s: [n, pct(n, rows[s])] for s, n in explicit.items()},
        "rows_with_label_field": {s: [n, pct(n, rows[s])] for s, n in label_field.items()},
        "rows_with_ref_tag": {s: [n, pct(n, rows[s])] for s, n in ref_rows.items()},
        "examples": {f"{s}/{f}": v for (s, f), v in examples.items()},
    }
    dump("formats", res)
    return res


# ----------------------------------------------------------------------------------------------------------- coverage
def cmd_coverage(a) -> dict:
    from data_engine.guard import ComplianceError, assert_dataset_not_excluded
    from data_engine.registry.ledger import load_entries, load_ledger
    comp_path = OUT / "composition.json"
    comp = json.loads(comp_path.read_text()) if comp_path.exists() else cmd_compose(a)
    entries, ledger = load_entries(), load_ledger()
    with open(REPO / "docs" / "training_data_inventory.csv") as f:
        trained = {r["dataset_id"] for r in csv.DictReader(f)}
    with open(REPO / "docs" / "mmbu_source_coverage.csv") as f:
        cov = list(csv.DictReader(f))
    folders_by_src = defaultdict(list)
    for fo in comp["by_folder"]:
        folders_by_src[fo["source"]].append(fo["folder"])
    out = {}
    for src, info in comp["by_source"].items():
        folders = sorted(set(folders_by_src[src]))
        metas = [source_of(f) for f in folders] or [S(src)]
        meta = {"registry": tuple(dict.fromkeys(r for m in metas for r in m["registry"])),
                "card_restricted": "; ".join(sorted({m["card_restricted"] for m in metas} - {""})),
                "excluded": "; ".join(sorted({m["excluded"] for m in metas} - {""})),
                "mmbu": next((m["mmbu"] for m in metas if m["mmbu"]), "")}
        reg = [r for r in meta["registry"] if r in entries]
        guard_hits = []
        for name in {src, *folders}:
            try:
                assert_dataset_not_excluded(name)
            except ComplianceError as e:
                guard_hits.append(str(e).split(";")[0])
        mmbu_rows = [c for c in cov if meta["mmbu"] and meta["mmbu"] in c["source_name"]]
        out[src] = {
            "folders": folders, "rows": info["rows"], "rows_total": info["rows_total"], "images": info["images"],
            "images_in_chunk001": info["images_in_chunk001"],
            "registry_ids": reg, "trained_ids": [r for r in reg if r in trained],
            "ledger": {r: f"{ledger[r]['tier']}/{ledger[r]['status']}" for r in reg if r in ledger},
            "card_restricted_entry": meta["card_restricted"], "excluded_by_our_denylist": meta["excluded"],
            "guard_excluded_match": sorted(set(guard_hits)),
            "mmbu_likely_source": [{"source_name": c["source_name"][:90], "our_status": c["our_status"]} for c in mmbu_rows],
        }
    status = Counter()
    for v in out.values():
        if v["excluded_by_our_denylist"]:
            status["excluded_by_denylist"] += 1
        elif v["trained_ids"]:
            status["already_trained"] += 1
        elif v["registry_ids"]:
            status["registered_not_trained"] += 1
        else:
            status["not_registered"] += 1
    new_mmbu = {k: v for k, v in out.items() if not v["trained_ids"] and v["mmbu_likely_source"]}
    res = {"sources": out, "status_counts": dict(status),
           "not_trained_rows": sum(v["rows_total"] for v in out.values() if not v["trained_ids"] and not v["excluded_by_our_denylist"]),
           "not_trained_images": sum(v["images"] for v in out.values() if not v["trained_ids"] and not v["excluded_by_our_denylist"]),
           "excluded_rows": sum(v["rows_total"] for v in out.values() if v["excluded_by_our_denylist"]),
           "excluded_images": sum(v["images"] for v in out.values() if v["excluded_by_our_denylist"]),
           "card_restricted_present": {k: {"entry": v["card_restricted_entry"], "rows": v["rows_total"], "images": v["images"],
                                           "images_in_chunk001": v["images_in_chunk001"]}
                                       for k, v in out.items() if v["card_restricted_entry"]},
           "untrained_mmbu_likely_sources": {k: {"rows": v["rows_total"], "images": v["images"],
                                                 "mmbu": v["mmbu_likely_source"]} for k, v in new_mmbu.items()}}
    dump("coverage", res)
    return res


# ------------------------------------------------------------------------------------------------------------- splits
def _ts_test_ids() -> set[str]:
    import yaml
    ids = set()
    if TS_META.exists():
        with open(TS_META, encoding="utf-8-sig") as f:
            ids |= {r["image_id"] for r in csv.DictReader(f, delimiter=";") if r.get("split") == "test"}
    e = yaml.safe_load((REPO / "data_engine/registry/datasets/totalsegmentator_ct.yaml").read_text())
    ids |= set(e.get("adapter_args", {}).get("v2_test_ids") or [])
    return ids


def _compact_case_splits(ds: str, pat: str) -> dict[str, set[str]]:
    out = defaultdict(set)
    p = COMPACT / ds / "records.jsonl"
    if p.exists():
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                m = re.search(pat, r.get("relpath", ""))
                if m:
                    out[m.group(1)].add(r.get("official_split", ""))
    return out


def cmd_splits(a) -> dict:
    tok_rows, tok_imgs = defaultdict(Counter), defaultdict(set)
    ts_cases, amos_cases = defaultdict(set), defaultdict(set)
    examples = {}
    for s, r in iter_rows():
        img = first_image(r)
        p = parse_image_path(img)
        if p is None:
            continue
        ev = split_evidence("/".join(p["rest"]))
        if ev:
            key = f"{p['folder']}|{ev}"
            tok_rows[key][s] += 1
            tok_imgs[key].add(img)
            examples.setdefault(key, img)
        name = p["rest"][-1]
        if p["folder"] == "TotalSegmentator_v2":
            m = re.match(r"(s\d{4})_", name)
            if m:
                ts_cases[m.group(1)].add(img)
        if p["folder"] == "AMOS_MR":
            m = re.match(r"(amos_\d{4})_", name)
            if m:
                amos_cases[m.group(1)].add(img)
    ts_test = _ts_test_ids()
    amos_split = _compact_case_splits("amos22_mri", r"(amos_\d{4})")
    amos_by = Counter()
    amos_imgs = Counter()
    for c, im in amos_cases.items():
        k = "+".join(sorted(amos_split.get(c, {"not_in_our_cache"})))
        amos_by[k] += 1
        amos_imgs[k] += len(im)
    res = {
        "path_token_evidence": {k: {"rows": dict(v), "images": len(tok_imgs[k]), "example": examples[k]}
                                for k, v in sorted(tok_rows.items())},
        "totalsegmentator": {"gmai_cases": len(ts_cases), "official_test_cases": len(set(ts_cases) & ts_test),
                             "images_of_official_test_cases": sum(len(ts_cases[c]) for c in set(ts_cases) & ts_test),
                             "test_id_source": f"{TS_META.name} split=='test' + totalsegmentator_ct.yaml v2_test_ids ({len(ts_test)} ids)"},
        "amos_mri": {"gmai_cases": len(amos_cases), "cases_by_our_official_split": dict(amos_by),
                     "images_by_our_official_split": dict(amos_imgs)},
    }
    dump("splits", res)
    return res


# ------------------------------------------------------------------------------------------------------------- labels
# Judgement tables written after inspecting the crosstabs (docs/gmai_vl_audit_2026-11-26.md section 4). Keys are GMAI
# class strings (normalized with norm()); values are our native label(s) of the registry entry the folder maps to.
#   EQUIV   same class in other words, or a coarser class that contains ours (e.g. 'malignant' for ductal carcinoma)
#   RENAMED a different, overlapping class name (meaning changed, e.g. 'seborrheic keratosis' for BKL)
#   WRONG   a contradictory or impossible class name (counted as wrong whatever our label is)
# Strings resolved by none of these and by none of our own label forms are 'unresolved'.
_LEVELS = {"level 0 diabetic retinopathy": "No apparent retinopathy", "level 4 diabetic retinopathy": "PDR"}
_CXR = {"lung consolidation": "Consolidation", "pulmonary consolidation": "Consolidation", "rib fracture": "Fracture",
        "lung nodule": "Nodule", "diffuse pulmonary nodule": "Diffuse Nodule", "pulmonary mass": "Mass",
        "lung calcification": "Calcification", "pulmonary calcification": "Calcification"}
_ISIC_ATTR = {"pigment network skin lesion": "pigment_network", "globules skin lesion": "globules",
              "milia like cyst skin lesion": "milia_like_cyst", "negative network skin lesion": "negative_network",
              "streaks skin lesion": "streaks"}
EQUIV: dict[str, dict[str, str | list[str]]] = {
    "Bone_Marrow_Cytomorphology": {"faggott cell": "FGC"},
    **{f"breakhis_{m}": {"malignant": ["DC", "LC", "MC", "PC"], "benign": ["A", "F", "PT", "TA"]}
       for m in ("40x", "100x", "200x", "400x")},
    "deepdr_task1": {**_LEVELS, "level 1 diabetic retinopathy": "Mild – NPDR",
                     "level 2 diabetic retinopathy": "Moderate – NPDR", "level 3 diabetic retinopathy": "Severe – NPDR"},
    "deepdr_task3": {**_LEVELS, "level 1 diabetic retinopathy": "mild NPDR", "level 2 diabetic retinopathy": "moderate NPDR",
                     "level 3 diabetic retinopathy": "severe NPDR"},
    "deepdr_task2": {"image with good quality": "Quality is good enough for the diagnosis of retinal diseases",
                     "image with bad quality": "Quality is not good enough for the diagnosis of retinal diseases"},
    "PARAGUAY_757": {"mild or early nonproliferative diabetic retinopathy": "Mild (or early) NPDR",
                     "proliferative diabetic retinopathy": ["PDR", "Advanced PDR"]},
    "cell_images_malaria": {"infected with malaria": "Parasitized", "malaria infection": "Parasitized"},
    "C_NMC_2019": {"acute lymphoblastic leukemia": "all"},
    "ChestX-Det": _CXR, "ChestX-Det_det": _CXR,
    "EndoCV2020_EAD_det": {"instrument artifacts": "instrument", "blood artifacts": "blood", "low contrast": "contrast"},
    "isic2018_task2": _ISIC_ATTR, "isic2016_task2b_streaks": _ISIC_ATTR,
}
RENAMED: dict[str, dict[str, str]] = {
    "isic2018": {"seborrheic keratosis": "BKL"},        # BKL = benign keratosis-like lesions (SK, solar lentigo, LPLK)
}
WRONG: dict[str, set[str]] = {
    "isic2020": {"benign melanoma"},                    # contradictory name given to benign / nevus / keratosis images
    "C_NMC_2019": {"hematologic malignancies"},         # C-NMC 'hem' = normal B-lymphoid precursors (healthy cells)
    "leukemia": {"hematologic malignancies"},
}
# Class token encoded in the source path (when not the deepest non-generic directory), and whether it is one of our
# registry natives (so internal consistency can be scored with our label forms on every row, matched or not).
CLASS_TOKEN = {
    "Bone_Marrow_Cytomorphology": lambda rest: rest[-1].split("_")[0],                     # EBO_14859.png -> EBO
    "C_NMC_2019": lambda rest: Path(rest[-1]).stem.rsplit("_", 1)[-1],                     # UID_52_28_10_all -> all
    **{f"breakhis_{m}": (lambda rest: rest[-1].split("_")[2].split("-")[0]) for m in ("40x", "100x", "200x", "400x")},
    "RadImageNet": lambda rest: "/".join(rest[-3:-1]) if len(rest) >= 3 else None,
    "RUS_CHN": lambda rest: rest[-3] if len(rest) >= 3 else None,                          # joint dir (the next is a grade)
    "PARAGUAY_757": lambda rest: re.sub(r"^\d+\.\s*", "", rest[-2]) if len(rest) >= 2 else None,
}
_DR5 = ["No apparent retinopathy", "Mild – NPDR", "Moderate – NPDR", "Severe – NPDR", "PDR"]
PATIENT_LEVEL = {"deepdr_task1": {n: i for i, n in enumerate(_DR5)}}   # DeepDRiD patient_DR_Level = max image grade
NOT_A_CLASS_DIR = {"PAD-UFES-20", "deepdr_task1", "deepdr_task2", "deepdr_task3", "derm7pt", "isbi2016_part3", "leukemia"}


def _sing(s: str) -> str:
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in s.split())


def _label_forms(entry: dict) -> dict[str, set[str]]:
    out = {}
    for lab in entry.get("labels") or []:
        forms = {norm(lab["native"]), norm(lab.get("target", ""))}
        forms |= {norm(x) for x in (lab.get("renderings") or []) + (lab.get("synonyms") or [])}
        forms |= {_sing(f) for f in forms}
        out[lab["native"]] = {f for f in forms if f}
    return out


def classify_label(gmai: str, truth: list[str], forms: dict[str, set[str]], folder: str = "") -> str:
    """agree / agree_equiv / renamed / other_class / unresolved for one GMAI class string vs our true native label(s)."""
    g = norm(gmai)
    gs = {g, _sing(g)}
    if g in WRONG.get(folder, set()):
        return "other_class"
    if any(gs & forms.get(t, {norm(t)}) for t in truth):
        return "agree"
    eq = EQUIV.get(folder, {})
    if g in eq:
        tgt = eq[g] if isinstance(eq[g], list) else [eq[g]]
        return "agree_equiv" if set(tgt) & set(truth) else "other_class"
    rn = RENAMED.get(folder, {})
    if g in rn:
        return "renamed" if rn[g] in truth else "other_class"
    if any(gs & fs for n, fs in forms.items() if n not in truth):
        return "other_class"
    return "unresolved"


def _compact_index(ids) -> dict[str, list[dict]]:
    idx = defaultdict(list)
    for ds in ids:
        p = COMPACT / ds / "records.jsonl"
        if not p.exists():
            continue
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                rel = r.get("relpath", "")
                if "#" in rel:                      # volume slices: not matchable by file name
                    continue
                idx[Path(rel).stem.lower()].append(r)
    return idx


def distinctive(stem: str) -> bool:
    """File stems unlikely to repeat across folders of one dataset (ISIC_0026319, EBO_14859; not '115' or '48_l1')."""
    return len(stem) >= 10 or (len(stem) >= 8 and any(c.isalpha() for c in stem))


def _match(idx: dict, rest: list[str]) -> dict | None:
    """Our compact record for a GMAI image path, or None. A non-distinctive stem must also carry every non-generic GMAI
    directory (e.g. a class folder '1. No DR signs' or a patient folder '48') in our relpath."""
    stem = Path(rest[-1]).stem.lower()
    cands = idx.get(stem) or []
    dirs = [d.lower() for d in rest[:-1] if d.lower() not in GENERIC_DIRS]
    if dirs and (not distinctive(stem) or len({c["relpath"] for c in cands}) > 1):
        cands = [c for c in cands if set(dirs) <= {x.lower() for x in Path(c["relpath"]).parts[:-1]}]
    rels = {c["relpath"] for c in cands}
    if len(rels) != 1:
        return None
    if len(cands) == 1:
        return cands[0]
    merged = dict(cands[0])                     # several records of one image (e.g. ISIC 2018 task 1 and task 2)
    for k in ("labels", "box_labels", "mask_labels"):
        merged[k] = sorted({x for c in cands for x in (c.get(k) or [])})
    merged["boxes"] = [b for c in cands for b in (c.get("boxes") or [])]
    merged["box_labels"] = [x for c in cands for x in (c.get("box_labels") or [])]
    return merged


def cmd_labels(a) -> dict:
    import yaml
    entries = {}
    for p in (REPO / "data_engine/registry/datasets").glob("*.yaml"):
        e = yaml.safe_load(p.read_text())
        entries[e["id"]] = e
    folder_forms = {}
    for f, m in SOURCE_MAP.items():
        reg = [x for x in m["registry"] if x in entries]
        if reg:
            folder_forms[f] = _label_forms(entries[reg[0]])
    internal = defaultdict(lambda: defaultdict(Counter))
    internal_v = defaultdict(Counter)
    internal_ex = defaultdict(list)
    folders = {f for f, m in SOURCE_MAP.items() if any((COMPACT / r / "records.jsonl").exists() for r in m["registry"])}
    idx_cache: dict[str, dict] = {}
    ext, ext_cross, ext_examples = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    region, region_cross, region_box = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    lat, lat_cls = defaultdict(Counter), defaultdict(Counter)
    box_sanity = Counter()
    patient_check = defaultdict(Counter)
    seen_ext = set()
    for s, r in iter_rows(("percept",)):
        img = first_image(r)
        p = parse_image_path(img)
        if p is None:
            continue
        f = p["folder"]
        if r.get("label") and f not in NOT_A_CLASS_DIR:
            cd = CLASS_TOKEN[f](p["rest"]) if f in CLASS_TOKEN else class_dir(p["rest"])
            if cd:
                internal[f][cd][str(r["label"])] += 1
                forms = folder_forms.get(f)
                if forms and cd in forms:           # path token is one of our natives: score it
                    v = classify_label(r["label"], [cd], forms, f)
                    internal_v[f][v] += 1
                    if v in ("other_class", "unresolved") and len(internal_ex[f]) < 6:
                        internal_ex[f].append({"image": img, "path_class": cd, "gmai_label": r["label"]})
        if p["task"] in ("3d_seg_images", "3d_seg_images_grounding"):
            view = next((v for v in ("axial", "coronal", "sagittal") if f"_{v}_" in p["rest"][-1]), "")
            for _, ans in pairs(r):
                for cls, b in ref_box_pairs(ans):
                    ok = len(b) == 4 and 0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000
                    box_sanity["valid" if ok else "invalid"] += 1
                    side = "left" if re.search(r"\bleft\b", cls) else "right" if re.search(r"\bright\b", cls) else ""
                    if ok and side and view in ("axial", "coronal"):
                        cx = (b[0] + b[2]) / 2           # radiological convention: patient left on the image right
                        v = "consistent" if (cx > 500) == (side == "left") else "swapped"
                        lat[f"{f}|{view}"][v] += 1
                        lat_cls[(f, cls)][v] += 1
        if f not in folders:
            continue
        reg = [x for x in SOURCE_MAP[f]["registry"] if x in entries]
        key = ",".join(reg)
        if key not in idx_cache:
            idx_cache[key] = _compact_index(reg)
        rec = _match(idx_cache[key], p["rest"])
        if rec is None:
            ext[f]["no_match"] += 1
            continue
        forms = _label_forms(entries[rec["dataset_id"]])
        if r.get("label"):
            if (f, img) in seen_ext:                # one verdict per image (several Q&A rows share an image)
                continue
            seen_ext.add((f, img))
            truth = rec.get("labels") or []
            v = classify_label(r["label"], truth, forms, f)
            ext[f][v] += 1
            if f in PATIENT_LEVEL and v == "other_class":        # does GMAI carry the patient-level maximum instead?
                order = PATIENT_LEVEL[f]
                grades = [order[l] for x in idx_cache[key].values() for c in x if c.get("group") == rec.get("group")
                          for l in (c.get("labels") or []) if l in order]
                g = norm(r["label"])
                lvl = int(g.split()[1]) if g.startswith("level ") and g.split()[1].isdigit() else None
                patient_check[f]["equals_patient_max" if grades and lvl == max(grades) else "differs_from_patient_max"] += 1
            ext_cross[f][(" | ".join(truth), str(r["label"]), v)] += 1
            if v in ("other_class", "unresolved", "renamed") and len(ext_examples[f]) < 8:
                ext_examples[f].append({"image": img, "ours": truth, "gmai": r["label"], "verdict": v,
                                        "official_split": rec.get("official_split")})
            continue
        ours = set(rec.get("labels") or []) | set(rec.get("box_labels") or []) | set(rec.get("mask_labels") or [])
        w, h = (r.get("width") or 0), (r.get("height") or 0)
        for q, ans in pairs(r):
            items = ref_box_pairs(ans)
            if not items and "<box>" in q:
                qb = boxes_in(q)
                items = [(c.strip(), qb[0]) for c in REF_RE.findall(ans)] if qb else []
            for cls, b in items:
                v = classify_label(cls, sorted(ours), forms, f)
                region[f][f"set:{v}"] += 1
                region_cross[f][(cls, v)] += 1
                if rec.get("boxes") and set(rec.get("box_labels") or []) == ours and w and h and len(b) == 4:
                    sx, sy = rec["size"][0] / w, rec["size"][1] / h
                    gb = [b[0] / 1000 * w * sx, b[1] / 1000 * h * sy, b[2] / 1000 * w * sx, b[3] / 1000 * h * sy]
                    best, lab = max(((iou(gb, [x, y, x + bw, y + bh]), bl) for (x, y, bw, bh), bl
                                     in zip(rec["boxes"], rec["box_labels"])), default=(0.0, None))
                    if best >= 0.5:
                        bv = classify_label(cls, [lab], forms, f)
                        region[f][f"box:{bv}"] += 1
                        region_box[f][(cls, lab, bv)] += 1
                    else:
                        region[f]["box:no_box_iou>=0.5"] += 1

    def purity(tab):
        tot = sum(sum(c.values()) for c in tab.values())
        return pct(sum(c.most_common(1)[0][1] for c in tab.values()), tot)

    def summary(c):
        n = sum(v for k, v in c.items() if k != "no_match")
        return {"scored": n, "agree_pct": pct(c["agree"] + c["agree_equiv"], n), "renamed_pct": pct(c["renamed"], n),
                "wrong_pct": pct(c["other_class"], n), "unresolved_pct": pct(c["unresolved"], n)}
    res = {
        "internal_consistency": {f: {"rows": sum(sum(c.values()) for c in tab.values()), "class_tokens": len(tab),
                                     "majority_purity_pct": purity(tab), "scored_with_our_labels": dict(internal_v.get(f, {})),
                                     "scored_summary": summary(internal_v[f]) if f in internal_v else {},
                                     "impure_tokens": {d: dict(c.most_common(6)) for d, c in sorted(tab.items()) if len(c) > 1},
                                     "crosstab": {d: dict(c.most_common(4)) for d, c in sorted(tab.items())[:40]},
                                     "examples": internal_ex.get(f, [])}
                                 for f, tab in sorted(internal.items())},
        "external_classification": {f: {"verdicts": dict(c), **summary(c),
                                        "crosstab": {f"{k[0]} => {k[1]} [{k[2]}]": n for k, n in ext_cross[f].most_common(40)},
                                        "examples": ext_examples[f]} for f, c in sorted(ext.items())},
        "external_region": {f: {"verdicts": dict(c),
                                "class_set_summary": summary(Counter({k[4:]: v for k, v in c.items() if k.startswith("set:")})),
                                "best_box_summary": summary(Counter({k[4:]: v for k, v in c.items()
                                                                     if k.startswith("box:") and "no_box" not in k})),
                                "class_set_crosstab": {f"{k[0]} [{k[1]}]": n for k, n in region_cross[f].most_common(30)},
                                "best_box_crosstab": {f"{k[0]} => ours {k[1]} [{k[2]}]": n for k, n in region_box[f].most_common(30)}}
                            for f, c in sorted(region.items())},
        "laterality_3d": {k: dict(v) | {"swapped_pct": pct(v["swapped"], sum(v.values()))} for k, v in sorted(lat.items())},
        "laterality_3d_most_swapped_classes": [
            {"folder": f, "class": c, **dict(v), "swapped_pct": pct(v["swapped"], sum(v.values()))}
            for (f, c), v in sorted(lat_cls.items(), key=lambda kv: -kv[1]["swapped"])[:20]],
        "box_sanity_3d": dict(box_sanity),
        "patient_level_check_of_wrong_grades": {f: dict(c) for f, c in patient_check.items()},
    }
    tot, itot = Counter(), Counter()
    for c in ext.values():
        tot.update(c)
    for c in internal_v.values():
        itot.update(c)
    res["external_classification_total"] = dict(tot) | summary(tot)
    res["internal_scored_total"] = dict(itot) | summary(itot)
    dump("labels", res)
    return res


# ------------------------------------------------------------------------------------------------------------- hashes
def _hash_path(path: str):
    from PIL import Image
    from data_engine.decontam.hashing import hash_image
    try:
        with Image.open(path) as im:
            return hash_image(im, reference=False)[0]
    except Exception:                                  # unreadable: reported as a count
        return None


def cmd_hashes(a) -> dict:
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    import data_engine.decontam.index as dx
    files = sorted(p for top in ("2d", "image-text") if (RAW / top).exists() for p in (RAW / top).rglob("*") if p.is_file())
    with ProcessPoolExecutor(a.workers) as ex:
        hs = list(ex.map(_hash_path, [str(p) for p in files], chunksize=256))
    ok = [i for i, h in enumerate(hs) if h is not None]
    ph = np.array([hs[i][1] for i in ok], dtype=np.uint64)
    dh = np.array([hs[i][2] for i in ok], dtype=np.uint64)
    lh = np.stack([hs[i][3] for i in ok]) if ok else np.zeros((0, 128), np.uint8)
    dx.BLOCK = 1024                                    # smaller distance blocks: same result, less memory
    per_set, any_hit = {}, set()
    for ref in sorted(REF_HASHES.glob("*.npz")):
        idx = dx.RefIndex.load([ref])
        hit = {ok[j] for j, m in enumerate(idx.match(ph, dh, lh)) if m}
        per_set[ref.stem] = {"chunk_images_hit": len(hit), "reference_images": int(len(set(idx.ref_id.tolist())))}
        any_hit |= hit
    res = {"chunk001_images": len(files), "hashed": len(ok), "unreadable": len(files) - len(ok),
           "hits_per_reference_set": per_set, "images_hitting_any_set": len(any_hit),
           "note": "counts only (docs/compliance.md section 4); never used for weighting or prioritization"}
    dump("hashes", res)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--dry-run", action="store_true")
    for name in ("compose", "formats", "coverage", "splits", "labels", "all"):
        sub.add_parser(name)
    h = sub.add_parser("hashes")
    h.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "all":
        a.workers = 16
        for fn in (cmd_compose, cmd_formats, cmd_coverage, cmd_splits, cmd_labels, cmd_hashes):
            fn(a)
        return 0
    {"download": cmd_download, "compose": cmd_compose, "formats": cmd_formats, "coverage": cmd_coverage,
     "splits": cmd_splits, "labels": cmd_labels, "hashes": cmd_hashes}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
