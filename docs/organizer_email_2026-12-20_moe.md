# E-mail draft to the organizers: Track 3 MoE parameter limits (2026-12-20)

Status: DRAFT for the point of contact to send (agents never send e-mail). Drafted by the assistant from section 5 of
docs/overhaul_addendum_moe_2026-12-20.md, approved by the user on 2026-12-20 09:35 CET (decision E1), and narrowed at
10:13 CET after the user relayed the organizers' words "You can edit all aspects of the form until the deadline of the
challenge" (docs/office_hours_log.md, 2026-12-20 10:13 row). That answers question 1(a) of the original draft (may we
replace the Step-1 base); the questions below are still open and decide whether a Track-3 MoE may be designated.
Send it today or Mon Dec 21 by 12:00 CET: replies are unlikely Dec 24-28 and our upload cutoff is Mon Dec 28 12:00.
After sending, log the date in docs/office_hours_log.md; file the reply verbatim before any MoE designation.

---

**To:** rdcunha@stanford.edu
**Subject:** MMBU Track 3: parameter limits for a Mixture-of-Experts base (team Mithrl)

Hi Ryan,

Thank you for confirming that we can edit all aspects of the form until the challenge deadline. For Track 3 we plan to
switch our base from Qwen/Qwen3.5-0.8B to Qwen/Qwen3.6-35B-A3B, a Mixture-of-Experts model with 35.1B total and 3.9B
active parameters (without its multi-token-prediction head; about 34.6B total and 3.4B active after we remove unused
vocabulary rows). vLLM 0.32.0 loads it natively, so no custom code is needed.

Could you please confirm in writing, ideally by December 22:
1. Base. Is this model allowed as a Track 3 base, given "The largest base model allowed is a 4B model"? It has under
   4B active but more than 4.66B total parameters.
2. Size cap. Does the brief's MoE limit, "≤ 12B total parameters and ≤ 4B active parameters", apply to our submitted
   model? If it does, we would keep 72 of the 256 experts in each layer: 11.4B total and 3.4B active parameters.
3. Score. In the efficiency term (Pmax/P)^0.1, is P the active parameter count, as the brief says, or the total, as the
   FAQ's "The count is total parameters at inference time" suggests? The final form has a single "Total Parameters"
   field: which number will you use for P?
4. Will your answer apply to all teams, or be shared with them (rule 12)?

Unless you prefer otherwise, we will write the total, the active count and the expert configuration in the "Total
Parameters" field and in MMBU_EVAL.md.

Thank you,
[NAME] (point of contact), team Mithrl
