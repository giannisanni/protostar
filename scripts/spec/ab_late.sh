#!/bin/sh
# Decode speed late in long contexts, tier ON: live config (dspark, KV 4.45 GB, window 262k) vs DFlash2 (KV 2.7 GB, window 96k).
export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 PATH=/mnt/models/vllm-nightly/bin:/usr/local/cuda-13.0/bin:$PATH
export INKLING_DFLASH_NORMED_EMBED=1 INKLING_KVTIER=1 INKLING_KVTIER_DEVICE=2 INKLING_KVTIER_GB=6.8
R=/mnt/data/protostar/runs/spec; S=$HOME/protostar/scripts/spec; PY=/mnt/models/vllm-nightly/bin/python
systemctl --user stop inkling-vllm.service; sleep 15
echo on > /tmp/inkling-kvtier.ctl
run() {  # arm kvmem window spec
  INKLING_KVTIER_WINDOW=$3 vllm serve /mnt/models/inkling2-mini-unbound-v3.1 --served-model-name inkling2-mini \
    --host 127.0.0.1 --port 8704 --tensor-parallel-size 2 --max-num-seqs 1 --gpu-memory-utilization 0.96 \
    --max-num-batched-tokens 1024 --kv-cache-memory $2 --kv-cache-dtype fp8 --max-model-len 786432 \
    --speculative-config "$4" > $R/late_$1.log 2>&1 &
  PID=$!
  for i in $(seq 1 120); do curl -s -m 3 127.0.0.1:8704/v1/models | grep -q '"id"' && break; kill -0 $PID 2>/dev/null || break; sleep 5; done
  if curl -s -m 3 127.0.0.1:8704/v1/models | grep -q '"id"'; then
    $PY -I $S/longspeed.py 8704 200 7000 22000 44000 | sed "s/^/{\"arm\":\"$1\",\"r\":/; s/$/}/" >> $R/late.jsonl
  else echo "{\"arm\":\"$1\",\"error\":\"server did not start\"}" >> $R/late.jsonl; fi
  kill $PID; wait $PID 2>/dev/null; pkill -f "VLLM[:]"; sleep 45
}
run live_dspark 4450000000 262144 '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
run dflash2 2700000000 98304 '{"method":"dflash","model":"/mnt/models/dflash2-drafter-v31-shared","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
echo off > /tmp/inkling-kvtier.ctl
systemctl --user start inkling-vllm.service
cd ~/protostar && sh scripts/inkling_drift_full.sh > /mnt/data/protostar/runs/inkling/drift_full_driver.txt 2>&1
