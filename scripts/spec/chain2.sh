#!/bin/sh
cd ~/protostar
ARMS="dspark dflash2" KV=2000000000 MAXLEN=16384 sh scripts/spec/ab.sh > /mnt/data/protostar/runs/spec_driver3.txt 2>&1
sh scripts/inkling_drift_full.sh > /mnt/data/protostar/runs/inkling/drift_full_driver.txt 2>&1
