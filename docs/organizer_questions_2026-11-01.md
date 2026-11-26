# Questions for the MMBU organizers (updated 2026-11-26)

Only questions whose answer changes what we build or submit. Rulings and documents: `docs/office_hours_log.md`.

## Answered since 2026-11-01
1. Track 2 scope of the Oct 19 ruling: official training splits are allowed in all tracks, incl. Track 2, with
   disclosure (Discord, relayed by the user 2026-11-26).
2. How the processor may add the original image size: custom processor code may live in the repo
   (`trust_remote_code: true`, declared in the Step-1 form, reviewed by organizers) and receives the original image
   (Submission Guide, "Images" and "Custom code").
3. RadImageNet: allowed with disclosure; the data-use agreement is still required (Discord, relayed 2026-11-26).
   Moot: the user abandoned RadImageNet on 2026-11-26.

α is not open: the brief of 2026-11-06 fixes α = 0.1 and Pmax = 4.66B.

## Still worth asking (before the Dec 10 Step-1 form)
1. **FP32 tensors.** Stock Qwen3.5 checkpoints keep a few tensors in FP32 (linear-attention `A_log` and some norms),
   and so do our exports. Does that pass "Precision: BF16 or FP16", or must every tensor be cast?
   *Decides whether we cast them and re-validate the model.*
2. **Eval image.** Which vLLM version (or eval image tag) should we test against? `MMBU_EVAL.md` asks for it, and
   whether text added by a custom processor survives vLLM's processing path can depend on the version.
   *Decides whether we ship the image-size line (custom processor) or no custom code.*
   Evidence (2026-11-26): our Qwen3.5 0.8B package runs with exactly the yaml settings in vLLM 0.30.0, but vLLM 0.19.1
   crashes in its default FlashInfer GDN prefill kernel, a backend the yaml cannot select.
