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
MLP_GATE_UP_REGEX='^model\.language_model\.layers\.[0-9]+\.mlp\.(gate_proj|up_proj)\.weight$'
case "${TRAINABLE:-all}" in
  all) TRAINABLE_ARGS=(--freeze_vit false --freeze_aligner false --vit_lr 2e-6 --aligner_lr 1e-5) ;;
  mlp_gate_up) TRAINABLE_ARGS=(--freeze_vit true --freeze_aligner true --freeze_parameters_ratio 1
                               --trainable_parameters_regex "$MLP_GATE_UP_REGEX") ;;
  *) echo "TRAINABLE must be 'all' or 'mlp_gate_up', not '${TRAINABLE}'" >&2; return 2 2>/dev/null || exit 2 ;;
esac
