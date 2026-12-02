#!/bin/bash
# Accuracy against the number of training sequences. usage: lowdata.sh   (after the benchmark data are in data/nt)
# For 4 tasks and 500, 2,000 and 8,000 training sequences (class-balanced subsamples, seed 0; the test set is unchanged)
# it trains 3 seeds of the base pyramid network and fine-tunes NT-v2 250M and DNABERT-2 for 10 epochs, and records
# the wall-clock time of every run in logs/lowdata_time.log.
mkdir -p logs; TASKS="enhancers promoter_all splice_sites_donors H3K4me3"; SIZES="500 2000 8000"
python3 - <<'P'
import random
for T in "enhancers promoter_all splice_sites_donors H3K4me3".split():
    R=[];cur=None
    for l in open('data/nt/%s_train.fna'%T):
        if l[0]=='>': cur=[l,'']; R.append(cur)
        else: cur[1]+=l
    random.Random(0).shuffle(R); by={}
    for h,s in R: by.setdefault(h.strip().rsplit('|',1)[1],[]).append((h,s))
    test=open('data/nt/%s_test.fna'%T).read()
    for N in (500,2000,8000):
        out=[]
        for y in by: out+=by[y][:N//len(by)]
        random.Random(1).shuffle(out); open('data/nt/lo%d_%s_train.fna'%(N,T),'w').write(''.join(h+s for h,s in out)); open('data/nt/lo%d_%s_test.fna'%(N,T),'w').write(test)
P
for N in $SIZES; do for T in $TASKS; do for S in 0 1 2; do
  [ -f results/pyr2_base_lo${N}_${T}_s$S.json ] && continue
  a=$(date +%s); CUDA_VISIBLE_DEVICES=1 python3 pyr2.py lo${N}_$T base $S > logs/lo_pyr_${N}_${T}_$S.log 2>&1; echo "pyramid lo${N}_$T $S $(( $(date +%s) - a ))" >> logs/lowdata_time.log
done; done; done
run() { # gpu, list of "N task"
  while read N T; do for M in ntv2_250 dnabert2; do
    [ -f results/fmft_${M}_lo${N}_${T}_s0.json ] && continue
    a=$(date +%s); CUDA_VISIBLE_DEVICES=$1 python3 ${FT:-fm_finetune.py} $M lo${N}_$T 0 10 2>&1 | tail -n 6 > logs/ft_${M}_lo${N}_${T}_s0.log; echo "$M lo${N}_$T 0 $(( $(date +%s) - a ))" >> logs/lowdata_time.log
  done; done
}
L=$(for N in $SIZES; do for T in $TASKS; do echo "$N $T"; done; done)
echo "$L" | awk 'NR%2==1' | run 0 &
echo "$L" | awk 'NR%2==0' | run 1 &
wait
