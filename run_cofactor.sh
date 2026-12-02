#!/bin/bash
# Cofactor screen for one cell line. usage: run_cofactor.sh <tag> <cell>   (tag k with K562, tag g with HepG2)
# Builds summit-centred windows with matched negatives for a list of transcription factors, fits the linear readout
# for each factor, and compares the motifs it reads with ChIP-seq co-occupancy. Factors without a released GRCh38
# narrowPeak file in the cell line are skipped.
TAG=$1; CELL=$2; mkdir -p logs data
COMMON=CTCF,REST,MAX,MYC,JUND,JUN,ATF3,ATF2,ATF4,CREB1,CEBPB,USF1,USF2,NRF1,YY1,SP1,SP2,ELF1,ETS1,GABPA,ELK1,EGR1,E2F4,E2F6,MAFK,MAFF,NFE2L2,BACH1,NFYA,NFYB,SRF,TEAD4,ZNF143,RFX5,NR2F2,NR2C2,ZBTB7A,ZBTB33,MXI1,MAZ,BHLHE40,FOXK2,TCF12,MEF2A,RXRA,FOSL2,KLF16,TBP,NFIC,TCF7L2
if [ "$CELL" = K562 ]; then T=$COMMON,GATA1,GATA2,TAL1,SPI1,NFE2,KLF1,RUNX1,STAT1,STAT5A,FOSL1,CEBPD,PKNOX1,THAP1,SIX5
else T=$COMMON,HNF4A,HNF4G,FOXA1,FOXA2,CEBPA,HNF1A,ONECUT1,NR5A2,PPARG,SREBF1,SREBF2,ARID5B,PROX1,HLF,NFIL3; fi
if [ ! -s data/jaspar.meme ]; then
  for u in https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt http://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt https://jaspar.genereg.net/download/data/2022/CORE/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt; do
    wget -q -O data/jaspar.meme "$u"; grep -q '^MOTIF' data/jaspar.meme && break
  done
fi
TARGETS=$T python3 encode_peaks.py 6000 $CELL $TAG > logs/enc_$TAG.log 2>&1
grep "^${TAG}enc_" tasks_${TAG}enc.txt | OMP_NUM_THREADS=3 xargs -P 8 -L 1 python3 interpret_motifs.py > logs/motif_$TAG.log 2>&1
python3 cofactor_screen.py $TAG $CELL > logs/cofactor_$TAG.log 2>&1
