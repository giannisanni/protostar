#!/bin/sh
# rerun of round 2's full-LoRA config after its OOM (anchor 256 tok -> 128); waits for the attention-only runs.
cd ~/protostar
while pgrep -f "inkling_drift[.]sh" >/dev/null; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/models/unsloth-venv/bin/python; R=/mnt/data/protostar/runs/inkling; M=fkl_gkd_w_filt
systemctl --user stop inkling-vllm.service; sleep 10
mkdir -p $R/crashed_oom; mv $R/${M}_anchor_s0.out $R/${M}_anchor_s1.out $R/crashed_oom/ 2>/dev/null; rm -rf $R/${M}_anchor_s0 $R/${M}_anchor_s1
for s in 0 1; do
  $PY accretion/inkling_dream.py --arm $M --tag _anchor --anchor 0.2 --gate 2 --seed $s > $R/${M}_anchor_s$s.out 2>&1
done
systemctl --user start inkling-vllm.service
