# **MMBU Challenge — Submission Guide**

## **Overview**

Final submissions close **December 31, 2026 at 11:59:59 PM PST**. Each team submits one frozen model per track as a public Hugging Face repo pinned to a commit SHA (high scoring participants will be asked to submit a code repository so you may link it in the original form if you are ready to). High scoring participants will be contacted for further review after all submissions have been scored.

## **Step 1: Team & Track Confirmation (Dec 10th, 11:59:59 PM PST)**

Every team must re-confirm its roster and tracks, even if nothing changed. Teams that miss this form are not evaluated.

* Team ID (from registration) and team name  
* Point of contact (POC): name and email. **Only the POC's Google account can submit the final form.**  
* All members: name, email, affiliation  
* Roster changes since registration (added/removed members). Changes need organizer approval.  
* Track(s) you will enter. You may switch tracks from your registration. Multiple tracks require approval and a separately trained, distinct checkpoint per track. **Again, we highly recommend just focusing and submitting to one track**  
* Planned base model per track (Track 2, and Track 3 if adapted). You may change the base declared at registration; Track 2 bases must be instruct models.  
* Approximate total and active parameters, and architecture family  
* Will your model need `trust_remote_code`? If yes, a short reason (e.g. custom architecture or custom processor).  
* Is your model over 27B active parameters (API evaluation)?

## **Step 2: Final Submission (Dec 31st, 11:59:59 PM PST)**

Submit **one response per track**, signed in with the POC's Google account. You may edit until the deadline; the latest response per (team, track) counts. The form closes automatically at the deadline and late edits are not accepted.

1. **Identity:** team ID, track, confirmation that the roster matches Step 1  
2. **Model:** HF repo ID, **full 40-character commit SHA**, license, total parameters, active parameters, MoE details (experts, experts per token) if applicable  
3. **Code repository (Optional):** link to the code used to train and run your model (public, or with access granted to the organizers)  
4. **Inference:** confirm `mmbu_eval.yaml` and `MMBU_EVAL.md` exist at that SHA (more information on each file is provided below); runner (vLLM or transformers, with version); whether custom model or processor code is needed (must match Step 1\)  
5. **Models over 27B active:** HF weights link (still required), API endpoint, zero-retention confirmation. API keys should be included in the form.   
6. **Training data disclosure:** major pretraining, continued-pretraining, fine-tuning, synthetic and distillation sources (including teacher models); how the public dev set was used (checkpoint or data selection only)

**Model requirements**

* **Model type:** one end-to-end autoregressive VLM; custom architectures are allowed. No ensembles, cascades, auxiliary models, retrieval, OCR, tool calls, looping, or learned pre/post-processing. Multiple vision encoders are fine if counted. The model may not crop and re-inspect parts of the image during generation.  
* **Hosting:** public, ungated Hugging Face repo. Required for all Track 3 models and all models ≤ 27B active; models \> 27B active are evaluated by API but must still provide HF weights.  
* **Weight format:** `.safetensors` only. Repos containing `.bin`, `.pt`, `.pth`, `.ckpt` or `.pkl` weight files are rejected.  
* **Precision:** BF16 or FP16. Quantized checkpoints (AWQ, GPTQ, etc.) are not accepted.

## **Required repo files**

Two files must sit at the root of your repo at the submitted SHA: `mmbu_eval.yaml` (read by the harness) and `MMBU_EVAL.md` (read by organizers when debugging).

**`mmbu_eval.yaml`** — only these keys are accepted; anything else fails validation.

```
team_name: T042
track: 3                      # 1 | 2 | 3
dtype: bfloat16               # bfloat16 | float16
runner: vllm                  # vllm | transformers
transformers_version: null    # e.g. "4.57.1"; used with runner: transformers
max_model_len: 16384
trust_remote_code: false      # true if your repo ships custom model or processor code
model_impl: auto              # auto | transformers (vLLM runner only)
chat_template: tokenizer      # tokenizer | file:<path>.jinja | organizer_default
enable_thinking: true         # if your template supports a toggle
max_new_tokens: 4096          # maximum 4096, thinking included
mm_processor_kwargs: {}       # passed to your processor, e.g. max_pixels
limit_mm_per_prompt: {image: 1}
tensor_parallel_size: 1
```

**`MMBU_EVAL.md`** should include:

* Architecture summary and relation to the base model  
* Runner and versions you tested with (eval image tag, or transformers version)  
* What any custom processor or chat template does (e.g. adds the original image size)  
* Known issues and workarounds  
* Expected GPU memory and seconds per question  
* Three dev-set examples with your model's exact expected outputs (used as a load sanity check)

Teams cannot set sampling parameters, system prompts, the task prompt text, retries, or the number of generations. Your chat template or processor may add the original image size to the prompt.

## **Inference settings**

Every model runs with greedy decoding, one generation per example per pass, and at most 4,096 new tokens.

| Setting | Value |
| ----- | ----- |
| Runner | vLLM (pinned version in the official image) by default; an HF transformers runner with your `transformers_version` if you request it or vLLM can't run your architecture |
| Decoding | temperature 0, fixed seed, n \= 1 |
| Precision | BF16 or FP16 |
| Max new tokens | 4,096, thinking included |
| Runtime | Average ≤ 10 s per question on organizer hardware (no stronger than H200) |
| Passes | Pass 1 (task) and Pass 2 (metadata) are separate requests with no shared context |
| Thinking | Allowed. `<think>…</think>` is removed before parsing |
| Chat template | Yours if provided (tokenizer or `.jinja` file), otherwise the organizer default |
| Images | The original image is passed to your processor, which handles resizing (your processor config is used). The original image size is not in the prompt; your processor or template may add it |

**Output parsing** is identical for every team and included in the eval image:

* `<think>` blocks and code fences are removed before extraction.  
* If a reply contains more than one JSON object, the **last** one is scored (Pass 1 answer; Pass 2 `predicted_metadata`).  
* There is no fallback to the raw reply. Missing, refused, malformed or unparsable output scores 0 for that example in that pass only.  
* Pass 2 keys may use spaces or underscores (`body part` or `body_part`).  
* A metadata field answered `unknown` scores 0\.  
* Detection answers must be `[x, y, width, height]` in original-image pixel coordinates; IoU ≥ 0.5 is computed in code.  
* Only the answer (Pass 1\) and metadata values (Pass 2\) go to the judge; rationales are not scored.

## **Evaluation environment**

The evaluation runs offline and all components (tokenizer, processor, chat template, custom code, etc.) must be present in the repo.

**Custom code (`trust_remote_code`)**

* Default is off. If vLLM supports your architecture natively, your repo's Python files are never executed.  
* Custom model or processor code in your repo is allowed: set `trust_remote_code: true` and declare it in Step 1\. MMBU organizers will review it before evaluation.  
* Custom code must not change decoding, sample multiple times, loop, call tools, crop and re-inspect the image, load additional models or data, or alter the task prompt (adding the original image size is allowed). Violations are disqualifying.

