#!/bin/sh
# 750k-token check on the LIVE server (8702): tier on for the test, back off after.
R=/mnt/data/protostar/runs/spec; S=$HOME/protostar/scripts/spec; PY=/mnt/models/vllm-nightly/bin/python
echo on > /tmp/inkling-kvtier.ctl
echo "{\"needle\":$($PY -I $S/needle.py 8702 42000)}" >> $R/live_long.jsonl
$PY -I $S/longspeed.py 8702 41000 | sed 's/^/{"speed":/; s/$/}/' >> $R/live_long.jsonl
echo off > /tmp/inkling-kvtier.ctl
