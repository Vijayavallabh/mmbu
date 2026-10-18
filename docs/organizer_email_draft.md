# Draft: clarification email to the MMBU organizers

**To:** rdcunha@stanford.edu
**Cc (optional):** lozanoe@stanford.edu
**Subject:** MMBU Challenge: rule clarifications from team [TEAM NAME] (Tracks 3 and 2)

---

Hi Ryan,

We are team [TEAM NAME], registered for Track 3 (Domain Adaptation & Efficient Inference) and Track 2 (Medical Domain Adaptation). Before we commit compute, we want to be sure our approach is fully within the rules. Could you clarify the questions below? Where a decision blocks our planning, we have noted the date we need it by. A short written yes/no is enough for most of them.

**1. Training data (needed by Oct 20)**
- We plan to train on the official train/val splits of public biomedical datasets (Zenodo, Kaggle, HF, TCIA, etc.). Some may overlap MMBU's source datasets, including non-commercially-licensed ones.
- We would never touch official test splits. We would deduplicate against the public dev set, GMAI-MMBench and Micro-Bench by perceptual hash, and disclose every source.
- Is this permitted under Rule 6?
- Would you be willing to run a hash check of our training-image manifest against the hidden set? We would only want a pass/fail or an aggregate count, never item-level information.

**2. Track 2 base model (needed by Oct 30)**
- Is a vendor pretrained checkpoint (e.g. `Qwen/Qwen3.5-9B-Base`) acceptable as the declared base? Can the declared base be changed later?
- How will Acc_base be measured? Specifically: the base repo's own chat template, `enable_thinking`, stop tokens, `max_new_tokens`, and whether format failures score 0.
- Our adapted repo will ship small packaging fixes: an explicit eos list in `generation_config.json`, `padding_side: left`, and a non-thinking default template. Will you apply the same settings to the base so the comparison is symmetric? Or is that asymmetry acceptable?
- Does the earlier draft rule that the base "must not have been previously adapted for medical applications by a different entity" still apply?
- Is a 27.36B-parameter dense model treated as ">27B active"?

**3. Parameter counting (needed by Oct 30)**
- How is P computed? Is it the Hugging Face safetensors total, with tied input/output embeddings counted once and unused multi-token-prediction heads excluded? Is the Track 3 limit a strict 4.0×10⁹?
- A few small normalization tensors in the Qwen3.5 architecture (`A_log`) are stored in FP32 by the base model. Is that acceptable under the BF16/FP16 rule?

**4. Evaluation harness (as early as possible)**
- Prompts and output format:
  - Could you share the Pass-1 and Pass-2 prompts and the JSON schema(s)?
  - Will the dev-card `<answer>` tag format be accepted, or only JSON?
- Inference settings:
  - Which inference engine and version will you use (HF transformers or vLLM)?
  - What `max_new_tokens` and temperature will you use?
  - Is thinking mode enabled or disabled?
- Files from our repo:
  - Does the harness honor our repo's `chat_template`, `generation_config.json`, `preprocessor_config.json` and tokenizer `padding_side`?
- Image handling:
  - Is any resizing or padding applied (e.g. pad-to-512)?
  - Is "pixel coordinates of the image as shown" the original image file's frame?
- Hardware:
  - What GPU type and memory will you use, and what is the maximum BF16 checkpoint size?
  - Is multi-GPU evaluation allowed, and is there a runtime limit?
  - Will you run BF16 or FP16?

**5. Public dev set** (under Rule 6, may we:)
- use it for perceptual-hash decontamination?
- judge-score it for unverified reporting?
- use it to check that our own held-out validation set ranks models consistently?
- use it for checkpoint selection?
- run public baseline models on it?
- align our metadata output vocabulary (not per-image labels) to values visible in the dev set or the paper?
- use the leaderboard's published private-set breakdowns (by task/modality/domain) to weight our own validation data?

**6. Scoring details**
- For object detection, is there a policy or cap on the number of boxes when an image has several instances?
- For segmentation-grounded rows, is a multi-label answer judged by set equivalence or single-concept grounding?
- For the metadata pass, how are synonyms, parent/child terms, multi-valued ground truth, and "none" handled?

**7. Licensing**
Is it acceptable to train on CC-BY-NC / NC-SA data and release the model ungated on Hugging Face, given the challenge has cash prizes and our team is affiliated with a company? We would release under a non-commercial license.

**8. Logistics**
- What is the exact submission deadline and time zone?
- How do we designate the frozen model (repo + commit SHA)?
- When will α be announced?
- By when must the model repo be public?

**9. RadImageNet**
We have requested permission from RadImageNet LLC. If they grant written permission, may we train on RadImageNet with disclosure? Should we exclude its test split or specific image IDs?

**11. Benchmarking subset**
On Discord you mentioned that participants will receive a subset of MMBU for benchmarking. Is that the existing public dev set (`mmbu/mmbu-public`) or a new release? Which uses are permitted (decontamination hashing, aggregate statistics, judge-scored reporting, checkpoint selection)? We will keep it out of training either way.

**12. Paperclip and training data**
Paperclip's Terms of Service prohibit using its Output to train AI models. If we use Paperclip (the sponsored Pro plan) only to *discover* datasets and then download them from their original sources under their own licences, is that acceptable for the challenge? Is there a challenge-specific waiver or clarification from GXL?

**13. Paperclip Data Curation access**
Our accounts show the Data Curation feature disabled (per-account flag) even with the challenge code redeemed. Can it be enabled for our team's accounts once the Dataset Builder is live?

**14. FYI**
We noticed that `eval/cls_eval.sh`, `det_eval.sh` and `seg_eval.sh` in the public `dcunhrya/MMBU-vlm-eval` repo appear to contain a hardcoded Hugging Face token. You may want to revoke it. We have not used it.

Thank you. We are happy to discuss any of these at office hours.

Best regards,
[Name], on behalf of team [TEAM NAME]
