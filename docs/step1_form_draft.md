# Step-1 team & track confirmation: draft answers (due 2026-12-10, 23:59:59 PST)

**Status: submitted by the user (the POC) on 2026-12-10.** Team name: **Mithrl**. The form had a team name and no
separate team ID, and it did not ask for HF repo names (user, 2026-12-10). The remaining answers are as drafted below,
unless the user records a deviation. `mmbu_eval.yaml` team_name = Mithrl in both packages.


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
| Planned base model, Track 3 | `Qwen/Qwen3.5-0.8B` (adapted: full fine-tuning on our disclosed training data; vocabulary rows unused by the model removed). Confirmed 2026-12-05 by the pre-registered size rule (strategy update row A3): `Qwen/Qwen3.5-2B` fine-tuned the same way (two data-order replicates) against five 0.8B replicates, S ratio 2B/0.8B 0.962 on the October dev copy and 0.953 on the organizers' 2026-11-10 dev revision (0.932 comparing weight soups), below the 0.985 bar; Track-3 size multipliers x1.204 (0.8B, trimmed) vs x1.090 (2B) |
| Planned base model, Track 2 (must be instruct) | `Qwen/Qwen3.5-9B` (instruct) |
| Approximate total and active parameters, Track 3 | ~0.73B total = active (729,738,304 after vocabulary trimming; 852,985,920 before), dense, vision encoder included; the final count may be lower after further vocabulary trimming |
| Approximate total and active parameters, Track 2 | ~9.41B total = active (9,409,813,744), dense, vision encoder included |
| Architecture family | Qwen3.5 vision-language model (`Qwen3_5ForConditionalGeneration`: hybrid Gated DeltaNet / attention decoder + ViT), natively supported by vLLM |
| Will the model need `trust_remote_code`? | **No** (decided 2026-11-26). The size-line test did not meet its gate (a clear detection gain). On the v7 0.8B under the official protocol, adding the original image size to the prompt moved detection accuracy from 0.616 to 0.622 (+0.6 points, 95% CI -0.5 to +1.7; 1,551 MSV detection items). On v6r it moved -0.4 points. So we ship the base's processor unchanged and no custom code. |
| Over 27B active parameters (API evaluation)? | No (both models) |
