#!/bin/sh
# DFlash2 under the live long-context (KV tier) setup vs the live config itself. Runs after chain3 (drift).
while pgrep -f "chain3[.]sh" >/dev/null || pgrep -f "inkling_dream[.]py" >/dev/null; do sleep 60; done
export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 PATH=/mnt/models/vllm-nightly/bin:/usr/local/cuda-13.0/bin:$PATH
export INKLING_KVTIER=1 INKLING_KVTIER_DEVICE=2 INKLING_KVTIER_GB=6.8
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
    for t in 0 0.8; do echo "{\"arm\":\"$1\",\"r\":$($PY -I $S/bench.py 8704 $t)}" >> $R/long.jsonl; done
    echo "{\"arm\":\"$1\",\"needle\":$($PY -I $S/needle.py 8704)}" >> $R/long.jsonl
  else echo "{\"arm\":\"$1\",\"error\":\"server did not start, see long_$1.log\"}" >> $R/long.jsonl; fi
  kill $PID; wait $PID 2>/dev/null; sleep 20
}
run live_dspark 4450000000 262144 '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
run tier_dflash2 2000000000 114688 '{"method":"dflash","model":"/mnt/models/dflash2-drafter-v31","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
systemctl --user start inkling-vllm.service
