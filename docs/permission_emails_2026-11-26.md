# Permission e-mails: drafts for the team to send (2026-11-26)

Drafted by the assistant for registry batch 4 checklist item 7 (user: defaults = drafts 1-6). **Sent by the user on 2026-11-28: drafts 1-6 (CellCognition, Kvasir-Capsule, SUN, GynSurg, M&Ms via its download form, HaN-Seg). Replies are pasted into the session as they arrive.**
A team member reviews, fills in the bracketed fields, and sends them from their own address. Replies that arrive after about Dec 1
miss the current data round, but still count for later rounds.

The same facts appear in every draft, and all of them must stay true:
- the team has a for-profit affiliation;
- the use is non-commercial research for the Stanford MMBU challenge;
- the data are never redistributed;
- the challenge needs the trained weights on a public Hugging Face repository, released under a non-commercial licence,
  with the dataset cited.

When a reply arrives, record it in the dataset's YAML `license.permission`, then regenerate the ledger and re-approve.

---

## 1. CellCognition demo data (Daniel Gerlich, IMBA Vienna)
**To:** Daniel Gerlich (check the current address on the IMBA group page) · **Entries:** `cellcognition_golgi`,
`cellcognition_h2b`, `cellcognition_pcna`, `cellcognition_tubulin`

Subject: Permission to train a research model on the CellCognition demo data

Dear Dr Gerlich,

I am [NAME], [ROLE] at [COMPANY], a company team entering the Stanford MMBU biomedical vision-language challenge (deadline
31 Dec 2026). We would like to use the CellCognition demo data from Held et al., Nature Methods 2010, including the
PCNA classifier set `PCNA_10x_MD1_MO_exp090_shift.zip` and the H2B, Golgi and tubulin sets. We could not find a licence
for these files, so we are asking for permission first.

We would:
1. train a model on the images and your class labels;
2. generate question-answer items from them for internal training only;
3. publish the resulting model weights on Hugging Face under a non-commercial licence, as the challenge requires, citing
   your paper.

The images and labels themselves would never be redistributed.

Is this acceptable to you? A short yes or no is enough.

Kind regards,
[NAME], [COMPANY], [EMAIL]

---

## 2. Kvasir-Capsule (Simula)
**To:** paalh@simula.no, steven@simula.no, michael@simula.no · **Entry:** `kvasir_capsule`

Subject: Kvasir-Capsule: permission for use in the MMBU challenge

Dear Dr Halvorsen, Dr Hicks and Dr Riegler,

I am [NAME] from [COMPANY]. We are a company team in the Stanford MMBU biomedical vision-language challenge. The
Kvasir-Capsule README asks for prior written permission for use in competitions and for commercial purposes, so we are
asking before using it.

We would:
- train a research model on the labelled frames and boxes (non-commercial research);
- publish the model weights on Hugging Face under a non-commercial licence, as the challenge requires;
- cite Smedsrud et al., Sci Data 2021.

The data would not be redistributed or used commercially.

May we use Kvasir-Capsule this way?

Kind regards,
[NAME], [COMPANY], [EMAIL]

---

## 3. SUN Colonoscopy Video Database (Mori Lab, Nagoya University)
**To:** hitoh@mori.m.is.nagoya-u.ac.jp · **Entries:** `sun_colonoscopy_pathology`, `_shape`, `_polyp`, `_location` ·
*Send from a university address if any team member has one.*

Subject: Access request: SUN Colonoscopy Video Database (research use)

Dear SUN database team,

I would like to request access to the SUN Colonoscopy Video Database for non-commercial research. I have read the terms
of use, and I agree to them, including the prohibition on distributing the database in whole or in part.

Our team ([COMPANY]; we have a for-profit affiliation) is entering the Stanford MMBU biomedical vision-language
challenge.

One specific question: the challenge requires the trained model weights to be published on Hugging Face. Would releasing
weights trained on the SUN images and labels, under a non-commercial licence and with the database cited, be permitted?
If not, we will not use the data for that model.

Kind regards,
[NAME], [AFFILIATION], [EMAIL]

---

## 4. GynSurg (Klaus Schoeffmann, cc Heinrich Husslein)
**To:** ks@itec.aau.at · **Cc:** heinrich.husslein@meduniwien.ac.at · **Entries:** `gynsurg_instruments`,
`gynsurg_anatomy`, `gynsurg_actions`

Subject: GynSurg licence: CC BY-NC or CC BY-NC-ND?

Dear Prof. Schoeffmann,

We would like to use GynSurg (arXiv:2506.11356), in particular the instrument segmentation subset, in the Stanford MMBU
biomedical vision-language challenge. The paper states CC BY-NC-ND, while the dataset page shows a CC BY-NC notice, so we
are writing to clarify. Two questions:

1. Which licence applies: CC BY-NC or CC BY-NC-ND?
2. May we train a non-commercial research model on the data and publish its weights on Hugging Face under a
   non-commercial licence, as the challenge requires? We would cite the paper and never redistribute the data.

Our team is [COMPANY], which has a for-profit affiliation; the use is non-commercial research.

Kind regards,
[NAME], [COMPANY], [EMAIL]

---

## 5. M&Ms (text for the download form at https://www.ub.edu/mnms/)
**Entries:** `mnms_structures`, `mnms_pathology` · *Paste into the form's purpose or description field. Clause 1 of the
data use agreement says non-academic research use is evaluated case by case.*

> Purpose: non-commercial research. Our team ([COMPANY], a company, so this is non-academic research use under clause 1)
> will train a vision-language model for the Stanford MMBU biomedical challenge. The trained weights will be published on
> Hugging Face under a non-commercial licence, as the challenge requires and as clauses 2 and 6 allow. The data will not
> be redistributed, and the M&Ms challenge and paper will be cited. We ask for your approval under clause 1.

---

## 6. HaN-Seg (Gašper Podobnik)
**To:** gasper.podobnik@fe.uni-lj.si · **Entry:** `hanseg_ct`

Subject: HaN-Seg: permission to train and release a non-commercial model

Dear Dr Podobnik,

We would like to use the HaN-Seg CT organ-at-risk masks (Zenodo 7442914) in the Stanford MMBU biomedical
vision-language challenge. The dataset is CC BY-NC-ND 4.0, so we are asking for explicit permission for the following:
- train a model on the CT images and masks;
- publish the trained weights on Hugging Face under a non-commercial licence, as the challenge requires;
- cite the HaN-Seg paper.

No images, masks or modified versions of the data would be shared.

Our team is [COMPANY] (for-profit affiliation); the use is non-commercial research.

Would this be acceptable?

Kind regards,
[NAME], [COMPANY], [EMAIL]
