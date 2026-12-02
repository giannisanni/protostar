#!/bin/sh
# DFlash2 under the live long-context (KV tier) setup vs the live config itself. Runs after chain3 (drift).
export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 PATH=/mnt/models/vllm-nightly/bin:/usr/local/cuda-13.0/bin:$PATH
export INKLING_DFLASH_NORMED_EMBED=1 INKLING_KVTIER=1 INKLING_KVTIER_DEVICE=2 INKLING_KVTIER_GB=6.8
R=/mnt/data/protostar/runs/spec; S=$HOME/protostar/scripts/spec; PY=/mnt/models/vllm-nightly/bin/python
systemctl --user stop inkling-vllm.service; sleep 15
run() {  # arm kvmem window spec
  INKLING_KVTIER_WINDOW=$3 vllm serve /mnt/models/inkling2-mini-unbound-v3.1 --served-model-name inkling2-mini \
    --host 127.0.0.1 --port 8704 --tensor-parallel-size 2 --max-num-seqs 1 --gpu-memory-utilization 0.96 \
    --max-num-batched-tokens 1024 --kv-cache-memory $2 --kv-cache-dtype fp8 --max-model-len 786432 \
    --speculative-config "$4" > $R/long_$1.log 2>&1 &
  PID=$!
  for i in $(seq 1 120); do curl -s -m 3 127.0.0.1:8704/v1/models | grep -q '"id"' && break; kill -0 $PID 2>/dev/null || break; sleep 5; done
  if curl -s -m 3 127.0.0.1:8704/v1/models | grep -q '"id"'; then
    for t in; do echo "{\"arm\":\"$1\",\"r\":$($PY -I $S/bench.py 8704 $t)}" >> $R/long.jsonl; done
    echo "{\"arm\":\"$1\",\"needle\":$($PY -I $S/needle.py 8704)}" >> $R/long.jsonl
  else echo "{\"arm\":\"$1\",\"error\":\"server did not start, see long_$1.log\"}" >> $R/long.jsonl; fi
  kill $PID; wait $PID 2>/dev/null; pkill -f "VLLM[:]" ; sleep 45
}
DF='{"method":"dflash","model":"/mnt/models/dflash2-drafter-v31-shared","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
echo on > /tmp/inkling-kvtier.ctl   # the tier is gated by /longctx; inkling-vllm's ExecStartPre resets it to off
run tieron_dspark_w16k 4450000000 16384 '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
run tieron_dflash2_w96k 2700000000 98304 "$DF"
echo off > /tmp/inkling-kvtier.ctl
systemctl --user start inkling-vllm.service
sh scripts/inkling_drift_full.sh > /mnt/data/protostar/runs/inkling/drift_full_driver.txt 2>&1
