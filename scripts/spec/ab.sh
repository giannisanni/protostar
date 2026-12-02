#!/bin/sh
# A/B: built-in dspark head vs RightNow's prepared DFlash2 drafter, on unbound v3.1, same server args.
# Waits for the Inkling drift round to finish, then restores inkling-vllm.
while pgrep -f "chain2[.]sh" >/dev/null || pgrep -f "inkling_dream[.]py" >/dev/null; do sleep 60; done
export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 PATH=/mnt/models/vllm-nightly/bin:/usr/local/cuda-13.0/bin:$PATH
R=/mnt/data/protostar/runs/spec; mkdir -p $R; B=$HOME/protostar/scripts/spec/bench.py
systemctl --user stop inkling-vllm.service; sleep 15
for arm in ${ARMS:-none dspark dflash2}; do
  case $arm in
    none) SPEC="";;
    dspark) SPEC='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}';;
    dflash2) SPEC='{"method":"dflash","model":"/mnt/models/dflash2-drafter-v31","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}';;
  esac
  /mnt/models/vllm-nightly/bin/vllm serve /mnt/models/inkling2-mini-unbound-v3.1 --served-model-name inkling2-mini \
    --host 127.0.0.1 --port 8703 --tensor-parallel-size 2 --max-num-seqs 1 --gpu-memory-utilization 0.96 \
    --max-num-batched-tokens 1024 --kv-cache-memory ${KV:-4450000000} --kv-cache-dtype fp8 --max-model-len ${MAXLEN:-32768} \
    ${SPEC:+--speculative-config "$SPEC"} > $R/serve_$arm.log 2>&1 &
  PID=$!
  for i in $(seq 1 120); do curl -s -m 3 127.0.0.1:8703/v1/models | grep -q '"id"' && break; kill -0 $PID 2>/dev/null || break; sleep 5; done
  if curl -s -m 3 127.0.0.1:8703/v1/models | grep -q '"id"'; then
    for t in 0 0.8; do echo "{\"arm\":\"$arm\",\"r\":$(/mnt/models/vllm-nightly/bin/python -I $B 8703 $t)}" >> $R/ab.jsonl; done
  else echo "{\"arm\":\"$arm\",\"error\":\"server did not start, see serve_$arm.log\"}" >> $R/ab.jsonl; fi
  kill $PID; wait $PID 2>/dev/null; sleep 20
done
systemctl --user start inkling-vllm.service
