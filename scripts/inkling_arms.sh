#!/bin/sh
# Inkling dream arms (docs/plans/2026-12-01-inkling-dream.md): stop the server, run 3 arms, restart the server.
cd ~/protostar
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/mnt/models/unsloth-venv/bin/python; R=/mnt/data/protostar/runs/inkling
systemctl --user stop inkling-vllm.service; sleep 10
for arm in ${ARMS:-rkl_w_filt rkl raw}; do
  $PY accretion/inkling_dream.py --arm $arm --seed ${SEED:-0} ${EXTRA} > $R/${arm}_s${SEED:-0}${TAG}.out 2>&1
done
[ -z "$KEEP_STOPPED" ] && systemctl --user start inkling-vllm.service
