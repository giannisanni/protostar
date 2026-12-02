#!/bin/sh
cd ~/protostar
while pgrep -f "ab_long[.]sh" >/dev/null; do sleep 60; done
sh scripts/inkling_drift_full.sh > /mnt/data/protostar/runs/inkling/drift_full_driver.txt 2>&1
