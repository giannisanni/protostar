#!/bin/sh
# Inkling anti-drift round (plan doc "Round 2"): anchor + gate, full vs attention-only LoRA, seeds 0,1.
cd ~/protostar
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/models/unsloth-venv/bin/python; R=/mnt/data/protostar/runs/inkling; M=fkl_gkd_w_filt
systemctl --user stop inkling-vllm.service; sleep 10
# 4-fact pilot of the new code paths; stop the round if it crashes
$PY accretion/inkling_dream.py --arm $M --tag _anchor_attn_debug --facts 4 --anchor 0.2 --attn-only --gate 2 > $R/drift_debug.out 2>&1 || { systemctl --user start inkling-vllm.service; exit 1; }
for s in 0 1; do
  $PY accretion/inkling_dream.py --arm $M --tag _anchor --anchor 0.2 --gate 2 --seed $s > $R/${M}_anchor_s$s.out 2>&1
  $PY accretion/inkling_dream.py --arm $M --tag _anchor_attn --anchor 0.2 --attn-only --gate 2 --seed $s > $R/${M}_anchor_attn_s$s.out 2>&1
done
systemctl --user start inkling-vllm.service
