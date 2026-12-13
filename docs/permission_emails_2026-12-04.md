# MRI access requests, 2026-12-04 (drafts for the user)

Drafted by the assistant on the user's request (2026-12-04, "1) draft them"): the three cheapest MRI requests, as a hedge
because the private set holds every non-commercially licensed source and many MRI sets are NC (decision D8 notes in
`docs/strategy_update_2026-12-04.md`). Send each from your own account after filling the bracketed fields, with your
real name and affiliation including the company, then paste replies into the session. Rules kept from round 5: each
draft states the for-profit affiliation, non-commercial research for the Stanford MMBU challenge, no redistribution of
the data, and the public CC BY-NC-SA 4.0 release of the weights with the data cited; no draft asks whether a dataset
is used in MMBU; no recipient is an MMBU author. Nothing is downloaded before the dataset's ledger row is stamped
(registration rows follow once you send). Sources read 2026-12-04: the three challenge pages and both agreements.

## 1. M&Ms-2 (Universitat de Barcelona): extend our M&Ms clause-1 approval

How: the M&Ms-2 download page (https://www.ub.edu/mnms-2/ -> Download) is a contact form (name, e-mail, message, and a
box accepting https://www.ub.edu/mnms-2/documents/data_use_agreement.pdf). That agreement is the same "M&Ms Dataset
Research Use Agreement" we accepted for M&Ms: clause 1 says non-academic research use must be described to the
organizers and approved. Paste the message below into the form; if you still have the 2026-11-28 e-mail thread in which
they approved M&Ms, you can also send it as a reply there. The form releases training, validation and test data
together: we use only the 160 training studies (never the 40 validation or 160 test studies).

Message:

> Dear M&Ms-2 organizers,
>
> I am [name], [role] at [affiliation, including the company]. On 28 November 2026 you kindly approved, under clause 1
> of the M&Ms Research Use Agreement, our non-academic research use of the M&Ms dataset. We would like to ask for the
> same approval for the M&Ms-2 data.
>
> Intended use (non-commercial research):
> - we build a research vision-language model for the Stanford MMBU biomedical benchmark challenge;
> - we would use only the 160 training studies (short- and long-axis cine MRI with the LV, myocardium and RV labels and
>   the pathology categories), never the validation or test studies;
> - the model is trained on 2D renderings of these images and labels; the data are never redistributed, published or
>   shared, and stay on our own servers;
> - in line with clause 2, the challenge requires the trained model weights to be released on a public Hugging Face
>   repository, under the non-commercial licence CC BY-NC-SA 4.0, citing the M&Ms-2 challenge article and listing the
>   dataset in our public data disclosure, without implying any endorsement by the organizers.
>
> Could you confirm that this use is approved? Thank you very much for making these data available.
>
> Best regards,
> [name]
> [affiliation, e-mail]

**2026-12-13:** the user gave the coordinator a download link for the M&Ms-2 data. The coordinator keeps it privately;
no link is recorded in this repository. The link is not the organizers' clause-1 approval of our non-academic use, so
`mnms2_pathology` and `mnms2_structures` stay BLOCKED until that written approval is logged in their
`license.permission`. Nothing is downloaded before then.

## 2. ATLAS 2023 liver MRI (University Hospital of Dijon / Université de Bourgogne): site registration

No e-mail is needed: the licence is clear. The page states CC BY-NC-SA 4.0 ("remix, adapt, and build upon the ATLAS
dataset non-commercially, as long as they credit the ATLAS dataset and license their new creations under identical
terms"); our model licence CC BY-NC-SA 4.0 meets "identical terms". Ledger tier B.

Steps:
1. Sign up at https://atlas-challenge.u-bourgogne.fr ("Log in / Sign up") with your real name and affiliation. If the
   form asks for a purpose, use: "Non-commercial research: training a research vision-language model for the Stanford
   MMBU biomedical challenge; the data are not redistributed; the model weights are released under CC BY-NC-SA 4.0,
   crediting the ATLAS dataset (Quinton et al., Data 2023, 8(5), 79)."
2. "Get the Dataset": download only the training set (60 patients, 2012-2020: images, liver and tumour labels in NIfTI,
   and patient_info_train.json). Do not download the 30-patient test set.
3. Wait for the stamp before handing the files over: I register the entry now (pending row); after your stamp, copy the
   training archive to the server (for example into /home/prachh/work/mmbu/incoming/atlas2023/), or to the HF repo only
   once it is private.

## 3. MyoPS 2020 (Fudan University, ZMIC lab): explicit permission needed

Read before sending: the MyoPS "Data Access Agreement for Participants"
(https://zmiclab.github.io/zxh/0/myops20/files/DataAccessAgreementforParticipants_MyoPS.pdf) does not cover our use as
written. Its purpose clause says the data "are downloaded for this sole purpose [the MyoPS 2020 challenge analysis] and
cannot be used in another context"; it needs the signature of a permanent faculty member who takes responsibility; and
it commits recipients to delete the data within 36 months after September 2020. So signing the form alone is not
enough: we need a written exception from the organizers. Odds are low; send only if you can provide the faculty
signature they ask for, or ask them whether they accept the request without it.

- To: myops2020@aliyun.com
- Cc: myops2020@gmail.com

Subject: Permission request: research use of the MyoPS 2020 training data

> Dear MyoPS organizers,
>
> I am [name], [role] at [affiliation, including the company]. We build a research vision-language model for the
> Stanford MMBU biomedical benchmark challenge, and we would like to ask for your permission to use the MyoPS 2020
> training data for it. We have read the Data Access Agreement for Participants and understand that it limits use to the
> MyoPS challenge, so we are asking for an explicit exception rather than simply signing it.
>
> Intended use (non-commercial research):
> - only the challenge's training cases (the LGE, bSSFP cine and T2 images with the left- and right-ventricular blood
>   pool, myocardium, edema and infarction labels), never the test cases;
> - training on 2D renderings of these images and labels; the data are never shared with any third party and are
>   deleted after the challenge (by [date]);
> - the challenge requires the trained model weights to be released on a public Hugging Face repository; they would be
>   released under the non-commercial licence CC BY-NC-SA 4.0, citing your two papers (Zhuang, TPAMI 2019; Qiu et al.,
>   Medical Image Analysis 2023) and listing the dataset in our public data disclosure.
>
> If this is acceptable, we would be glad to sign an adapted agreement; please let us know whether a signature from a
> permanent faculty member is still required in our case. If you prefer that we not use the data this way, we fully
> understand.
>
> Thank you very much for your time,
> [name]
> [affiliation, e-mail]

**2026-12-13:** the user sent this request (draft 3) on 2026-12-13. `myops2020_cardiac` stays BLOCKED until the
organizers' written exception is logged (quoted in its `license.permission`; the row then turns pending and needs the
user's stamp). Nothing is requested or downloaded before then.
