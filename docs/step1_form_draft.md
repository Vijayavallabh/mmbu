# Step-1 team & track confirmation: draft answers (due 2026-12-10, 23:59:59 PST)

Drafted by the assistant from the Submission Guide (repo root) and our checkpoints; the point of contact (POC) submits
the form with their own Google account. Fields marked **USER** need the user's input; numbers marked *provisional*
are updated after the final models are chosen.

| Form field | Draft answer |
|---|---|
| Team ID and team name | **USER** (from registration) |
| Point of contact (name, email; only the POC's Google account can submit the final form) | **USER** |
| All members: name, email, affiliation | **USER** |
| Roster changes since registration | **USER** (none known to us) |
| Track(s) | Track 3 (Efficient) and Track 2 (Medical domain adaptation), with a separately trained checkpoint for each; we ask for approval to enter both (user decision 2026-11-26) |
| Planned base model, Track 3 | `Qwen/Qwen3.5-0.8B` (adapted: full fine-tuning + distillation from our own Track-2 model; vocabulary rows unused by the model removed). Confirmed 2026-12-01 by the pre-registered size check: `Qwen/Qwen3.5-2B` fine-tuned the same way scored 0.3138 dev base against 0.3010 for the 0.8B, and with the track's size multipliers (x1.077 vs x1.185) 0.338 < 0.357 |
| Planned base model, Track 2 (must be instruct) | `Qwen/Qwen3.5-9B` (instruct) |
| Approximate total and active parameters, Track 3 | ~0.85B total = active (852,985,920 before vocabulary trimming; *provisional* ~0.7B after trimming), dense, vision encoder included |
| Approximate total and active parameters, Track 2 | ~9.41B total = active (9,409,813,744), dense, vision encoder included |
| Architecture family | Qwen3.5 vision-language model (`Qwen3_5ForConditionalGeneration`: hybrid Gated DeltaNet / attention decoder + ViT), natively supported by vLLM |
| Will the model need `trust_remote_code`? | **No** (decided 2026-11-26). The size-line test did not meet its gate (a clear detection gain). On the v7 0.8B under the official protocol, adding the original image size to the prompt moved detection accuracy from 0.616 to 0.622 (+0.6 points, 95% CI -0.5 to +1.7; 1,551 MSV detection items). On v6r it moved -0.4 points. So we ship the base's processor unchanged and no custom code. |
| Over 27B active parameters (API evaluation)? | No (both models) |
