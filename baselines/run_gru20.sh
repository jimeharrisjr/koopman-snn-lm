#!/bin/sh
# GRU baselines at 20 epochs (docs/29). Gate G0 first: the changed script at
# its default of 10 epochs must reproduce GRU-32 seed 0. Then, per size and
# side by side, rung 3's procedure at 20 epochs: the lr0 grid on seed 0, then
# seeds 1 and 2 at the lr0 with the lower seed-0 validation BPC.
set -e
PY=.venv/bin/python
T=data/text8/text8
G0=results/gru20-g0.tsv
rm -f $G0
GRU_TSV=$G0 $PY baselines/gru.py $T 32 0.003 0 2
awk -F'\t' '{ dv = $5 - 2.5372066318178073; dt = $6 - 2.495719946770768;
  if (dv < 0) dv = -dv; if (dt < 0) dt = -dt;
  if (dv > 5e-4 || dt > 5e-4) { print "GATE G0 FAILED: valid " $5 " test " $6; exit 1 }
  print "G0 PASS: valid " $5 " test " $6 }' $G0 >&2
export GRU_TSV=results/gru20.tsv GRU_EPOCHS=20
touch $GRU_TSV
run() { grep -q "^$1	$2	$3	" $GRU_TSV || $PY baselines/gru.py $T $1 $2 $3 2; }
size() {
  run $1 0.001 0 & run $1 0.003 0 & wait
  BEST=$(awk -F'\t' -v h=$1 '$1==h && $3==0 {print $5, $2}' $GRU_TSV | sort -n | head -1 | cut -d' ' -f2)
  run $1 $BEST 1 & run $1 $BEST 2 & wait
}
for H in 32 64 128 292; do size $H & done
wait
