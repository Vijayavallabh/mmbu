# Sourced by train/sft.sh: sets TRAINABLE_ARGS, the ms-swift arguments that choose which parameters train, from the
# optional env TRAINABLE (tests/test_trainable_args.py).
#   all          (default) the full-SFT recipe: language model, ViT (vit_lr 2e-6) and aligner (aligner_lr 1e-5) train.
#   mlp_gate_up  only the language model's MLP gate_proj and up_proj weights train (strategy update 2026-12-04, rows
#                A2(a) and A4); attention, linear attention, norms, embeddings, lm_head, vision tower, projector and
#                down_proj stay frozen. ms-swift (tuner_type full) first freezes every parameter
#                (freeze_parameters_ratio 1, its documented way to freeze all before unfreezing a subset), then
#                unfreezes the names that trainable_parameters_regex matches. freeze_vit and freeze_aligner must be
#                true: with freeze_aligner false, ms-swift adds the aligner to trainable_parameters, which outranks
#                every freeze. vit_lr / aligner_lr are left out (nothing of the ViT or aligner trains).
# Track-3 MoE route, Qwen3.6-35B-A3B (docs/overhaul_addendum_moe_2026-12-20.md, approved 2026-12-20 09:35 CET):
#   moe_nonrouted  MoE run 1's trainable set (X_U, addendum 2.2), for further X_U seeds: the 'all' recipe with every
#                  routed expert frozen by freeze_parameters_regex '\.mlp\.experts\.' (the value chain_moe1.sh passed):
#                  attention, GDN, norms, router, shared expert, embed_tokens and lm_head train, the ViT at 2e-6 and
#                  the aligner at 1e-5 (2,894,927,216 of 35,107,181,936 parameters).
#   moe_heal       the heal of X_P (addendum 2.3 step 4; run 1 pruned to 72 routed experts per layer): only the kept
#                  experts' fused gate_up_proj, the router mlp.gate.weight and the shared expert's gate_proj/up_proj
#                  train (6,129,582,080 of 11,939,550,576); the experts' down_proj, shared_expert.down_proj,
#                  shared_expert_gate, attention, GDN, norms, embeddings, lm_head, ViT and aligner stay frozen. Same
#                  mechanism as mlp_gate_up (freeze_parameters_ratio 1, then the regex; freeze_vit/aligner true).
# The router trains in both MoE modes, so their runs also pass --router_aux_loss_coef 0.001 (ms-swift's default is 0);
# tools/moe/make_chain_moe.sh adds it.
MLP_GATE_UP_REGEX='^model\.language_model\.layers\.[0-9]+\.mlp\.(gate_proj|up_proj)\.weight$'
MOE_ROUTED_EXPERTS_REGEX='\.mlp\.experts\.'
MOE_HEAL_REGEX='^model\.language_model\.layers\.[0-9]+\.mlp\.(experts\.gate_up_proj|gate\.weight|shared_expert\.(gate_proj|up_proj)\.weight)$'
case "${TRAINABLE:-all}" in
  all) TRAINABLE_ARGS=(--freeze_vit false --freeze_aligner false --vit_lr 2e-6 --aligner_lr 1e-5) ;;
  mlp_gate_up) TRAINABLE_ARGS=(--freeze_vit true --freeze_aligner true --freeze_parameters_ratio 1
                               --trainable_parameters_regex "$MLP_GATE_UP_REGEX") ;;
  moe_nonrouted) TRAINABLE_ARGS=(--freeze_vit false --freeze_aligner false --vit_lr 2e-6 --aligner_lr 1e-5
                                 --freeze_parameters_regex "$MOE_ROUTED_EXPERTS_REGEX") ;;
  moe_heal) TRAINABLE_ARGS=(--freeze_vit true --freeze_aligner true --freeze_parameters_ratio 1
                            --trainable_parameters_regex "$MOE_HEAL_REGEX") ;;
  *) echo "TRAINABLE must be 'all', 'mlp_gate_up', 'moe_nonrouted' or 'moe_heal', not '${TRAINABLE}'" >&2
     return 2 2>/dev/null || exit 2 ;;
esac
