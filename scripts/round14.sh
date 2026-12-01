#!/bin/sh
# round 14: per-fact forgetting vs row popularity (arXiv 2609.08067 hypothesis).
# dense (filters only, = round 12 "both") vs sparse25 (= round 13a), 3 seeds, GPU 2 only.
cd ~/protostar
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=/mnt/data/protostar/runs/xl_cue_qk_subs/ckpt_cue.pt
R=/mnt/data/protostar/runs/round14; mkdir -p $R
run() { CUDA_VISIBLE_DEVICES=2 .venv/bin/python accretion/lifetime.py --ckpt $C --data /mnt/data/protostar/fineweb10B --replay 0.3 --out /mnt/data/protostar/lifetime_r14 --device cuda:0 --no-gate --dream --consensus --day stream --replay-flip --replay-ablate --per-fact --seed $2 $3 > $R/$1.txt 2>&1; }
run dense_s0 0 "" & run sparse_s0 0 "--sparse 0.25" & wait
run dense_s1 1 "" & run sparse_s1 1 "--sparse 0.25" & wait
run dense_s2 2 "" & run sparse_s2 2 "--sparse 0.25" & wait
