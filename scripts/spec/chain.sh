#!/bin/sh
cd ~/protostar
sh scripts/spec/ab.sh > /mnt/data/protostar/runs/spec_driver.txt 2>&1
sh scripts/inkling_drift_full.sh > /mnt/data/protostar/runs/inkling/drift_full_driver.txt 2>&1
