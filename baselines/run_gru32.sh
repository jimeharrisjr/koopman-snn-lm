#!/bin/sh
# GRU-32 for the size sweep (docs/19), under rung 3's procedure: the lr0
# grid on seed 0, then seeds 1 and 2 at the lr0 with the lower seed-0
# validation BPC, then seed 0 retrained with export for the Pi.
set -e
PY=.venv/bin/python
T=data/text8/text8
export GRU_TSV=results/sweep-gru.tsv
touch $GRU_TSV
run() { grep -q "^32	$1	$2	" $GRU_TSV || $PY baselines/gru.py $T 32 $1 $2 2; }
run 0.001 0 & run 0.003 0 & wait
BEST=$(awk -F'\t' '$1==32 && $3==0 {print $5, $2}' $GRU_TSV | sort -n | head -1 | cut -d' ' -f2)
run $BEST 1 & run $BEST 2 & wait
GRU_TSV=results/sweep-gru-export.tsv $PY baselines/gru_export.py $T 32 $BEST 0 2 models/gru-32-s0.bin
