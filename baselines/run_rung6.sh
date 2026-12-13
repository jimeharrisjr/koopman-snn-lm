#!/bin/sh
# Rung 6, Part A (docs/31): every configuration for the six 20-epoch arm E
# models. The three 512-neuron models side by side, then the three
# 1024-neuron models. Finished configurations are skipped on a restart.
B=./target/release/rung6
T=data/text8/text8
for S in 0 1 2; do $B $T compress 512 $S 4 2> results/rung6-log-512-s$S.txt & done
wait
for S in 0 1 2; do $B $T compress 1024 $S 6 2> results/rung6-log-1024-s$S.txt & done
wait
