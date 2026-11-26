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
2. **Eval image.** Which vLLM version (or eval image tag) does the official runner use, and does stock Qwen3.5
   (`Qwen3_5ForConditionalGeneration`) run in it with default engine arguments? `MMBU_EVAL.md` asks us to name the
   versions we tested, and whether text added by a custom processor survives vLLM's processing path can depend on the
   version.
   *Decides the "tested versions" line and whether we ship the image-size line (custom processor) or no custom code.*
   Not urgent: our package runs with exactly the yaml settings and default engine arguments in every correctly built
   vLLM we tried (0.17.1, 0.19.1, 0.24.0, 0.30.0, 0.34.0; `/home/prachh/work/mmbu/compat/vllm_matrix_2026-11-26.md`).
   The 0.19.1 crash seen earlier on 2026-11-26 was an artefact of our own training environment (a FlashInfer JIT kernel
   linked against the system CUDA 11.5 runtime), so do not mention it to the organizers.
