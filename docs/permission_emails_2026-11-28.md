# Permission e-mails, 2026-11-28

Drafted by the assistant on the user's request. **Sent: all six drafts (1 BTCV-Cervix; 2 BUSI; 3 LC25000; 4 Herlev; 5 EndoVis 2018 RSS and 2017 KBD; 6 5K+ fractured-limb CT), by the user on 2026-11-28. The user pastes replies into the session as they arrive.** The user sends each one from their own
account, after filling in the bracketed fields. Use your real name and affiliation, including the company.

## 1. BTCV-Cervix: confirming research use (courtesy check). SENT by the user on 2026-11-28

Context: the user ruled on 2026-11-28 to use the data as an exception to the tier-C "unclear terms" rule
(`docs/compliance.md` section 5). This note asks the organizers to confirm the use; we proceed meanwhile. If they object,
the entry is removed before the next training build.

Addresses are from the challenge's Organizers wiki page (Synapse syn3193805, wiki 217760). The page dates from 2015, so
some addresses may be stale.
- To: masicranialvault@gmail.com (the challenge contact on the "How to Participate" page), bennett.landman@vanderbilt.edu
- Cc: t.langerak@erasmusmc.nl (Erasmus MC, where the cervix scans come from)

Subject: Research use of the BTCV cervix training data (MICCAI 2015 Multi-Atlas Labeling challenge)

> Dear Dr Landman, Dr Langerak and the challenge team,
>
> I am [name], [role] at [affiliation, including the company]. We are building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge. We would like to use the cervix part of the "Multi-Atlas Labeling
> Beyond the Cranial Vault" challenge data (Synapse syn3193805, folder syn3378972), which we accessed after joining the
> challenge on Synapse.
>
> What we would do:
> - use only the 30 training subjects in CervixRawData.zip (RawData/Training: the CT images and the bladder, uterus,
>   rectum and small-bowel labels), never the 20 testing subjects or the registration data;
> - train the model on 2D renderings of these scans and their labels;
> - release the model weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the data
>   themselves;
> - cite the challenge and the data contributors, and list the dataset in our public data disclosure.
>
> The challenge page says the training data are available "under the conditions of the data sponsors", but we could not
> find those conditions. Could you confirm that this use is consistent with them, or tell us what they are? If the data
> sponsors would prefer that we not use the data this way, we will remove it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

## 2. BUSI breast ultrasound: licence confirmation

Why: the strongest MMBU evidence of any blocked dataset. It is the likely source of the paper's mask-grounded
breast-ultrasound example, and a GMAI-MMBench source (60 cases). No licence is stated: the article's CC BY covers the
article only (ledger `busi`).
- To: w.aldhabyani@grad.fci-cu.edu.eg (corresponding author)
- Cc: a.fahmy@fci-cu.edu.eg (the corresponding address is a 2019 graduate account)

Subject: Permission to use the BUSI breast ultrasound dataset for training a research model

> Dear Dr Al-Dhabyani and Prof. Fahmy,
>
> I am [name], [role] at [affiliation, including the company]. We are building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge and would like to train it on your Dataset of Breast Ultrasound
> Images (BUSI, Data in Brief 2020).
>
> The data page asks for citation but states no licence, so we would like to confirm that this use is acceptable:
> - training the model on the images and the benign / malignant / normal labels and lesion masks;
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing your article and listing the dataset in our public data disclosure.
>
> If you would prefer that we not use the data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

## 3. LC25000 lung and colon histopathology: licence confirmation

Why: a GMAI-MMBench (150 cases) and OmniMedVQA (1,796 images) source. The repository states no licence (ledger
`lc25000_lung`, `lc25000_colon`).
- To: andrew@usf.edu

Subject: Permission to use LC25000 for training a research model

> Dear Dr Borkowski,
>
> I am [name], [role] at [affiliation, including the company]. We are building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge and would like to train it on the LC25000 lung and colon
> histopathology image set (arXiv 1912.12142).
>
> The repository says the data can be downloaded but names no licence, so we would like to confirm that this use is
> acceptable:
> - training the model on the images and their five class labels;
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing your paper and listing the dataset in our public data disclosure.
>
> If you would prefer that we not use the data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

## 4. Herlev / DTU Pap smear database: licence confirmation

Why: a GMAI-MMBench source (166 cases). The download page asks only for citation. Its 7-class dysplasia scheme is not
yet in training.
- To: g.dounias@aegean.gr (MDE-Lab, University of the Aegean)

Subject: Permission to use the Herlev Pap smear database for training a research model

> Dear Prof. Dounias,
>
> I am [name], [role] at [affiliation, including the company]. We are building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge and would like to train it on the Herlev Pap smear database
> (smear2005) from the MDE-Lab downloads page.
>
> The page asks for citation but states no licence, so we would like to confirm that this use is acceptable:
> - training the model on the cell images and their seven diagnostic classes;
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   images themselves;
> - citing the database and its related studies, and listing it in our public data disclosure.
>
> If you would prefer that we not use the data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

## 5. EndoVis 2018 Robotic Scene Segmentation and EndoVis 2017 Kidney Boundary Detection: written permission

Why: the largest fixable GMAI-MMBench share (EndoVis 2018 RSS 370 cases, 2017 KBD 16 plus 44, 2017 RIS 74). The
challenge rules limit use to the challenge, but say the data will afterwards be "made publicly available for
non-commercial use". The KBD boundary labels are already public under CC BY-NC-SA 4.0 (KiBo-Net repository), so only
the frames are missing.
- To: the organizers, through the "Email organizers" link on the challenge site
  (https://endovissub2018-roboticscenesegmentation.grand-challenge.org/), attention Max Allan and Mahdi Azizian
  (Intuitive Surgical).
- For KBD, the same text can go to G. Hattab and S. Speidel (NCT Dresden), authors of the KBD paper. No verified
  addresses were found, so use the addresses on their institutional pages.

Subject: Permission to use EndoVis 2018 RSS and 2017 KBD training data for a research model

> Dear Dr Allan, Dr Azizian and the EndoVis organizers,
>
> I am [name], [role] at [affiliation, including the company]. We are building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge. We would like to train it on the training data of the EndoVis
> 2018 Robotic Scene Segmentation challenge and the EndoVis 2017 Kidney Boundary Detection challenge.
>
> The challenge rules limit use to the challenge itself, so we are asking for written permission for:
> - training the model on the official training frames and labels only (never the test data);
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   frames themselves;
> - citing the challenges and their papers, and listing the data in our public data disclosure.
>
> If the 2017 Robotic Instrument Segmentation training data could be included under the same terms, that would help
> too, but it is optional. If you would prefer that we not use the data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]

**Reply status (2026-12-01):** the user confirmed that the organizers' reply of 2026-11-28 covers EndoVis 2017 Robotic Instrument Segmentation (RIS) as well as 2018 RSS and 2017 KBD (it was requested here as an optional addition). The reply text is archived here when the user forwards it. The registry's license.permission text of the RIS entries is left unchanged, because it is inside terms_hash.

## 6. 5K+ CT Images on Fractured Limbs: access and permission

Why: a GMAI-MMBench orthopedics source (60 cases), and orthopedics is a near-zero domain on public dev. The complete
24-case set "can be provided upon request" for "research and educational purposes", with a password from the author.
No licence is stated.
- To: santosh.kc@ieee.org (the address in the repository README; a search result also gives santosh.kc@usd.edu)

Subject: Request for the 5K+ CT Images on Fractured Limbs dataset (research use)

> Dear Prof. Santosh,
>
> I am [name], [role] at [affiliation, including the company]. We are building a research vision-language model for
> the Stanford MMBU biomedical benchmark challenge. We would like to request the complete "5K+ CT Images on Fractured
> Limbs" dataset (Ruikar, Santosh et al., J Med Syst 2021), which your repository says can be provided on request.
>
> We would use it for:
> - training the model on the CT slices and their fracture annotations;
> - releasing the trained weights under CC BY-NC-SA 4.0, for non-commercial use, without ever redistributing the
>   data themselves;
> - citing your paper and listing the dataset in our public data disclosure.
>
> Could you share the access details and confirm that this use is acceptable? If you would prefer that we not use the
> data this way, we will not use it.
>
> Thank you very much,
> [name]
> [affiliation, e-mail]
