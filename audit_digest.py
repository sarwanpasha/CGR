# Where a linear model on the pyramid features puts its weight, for every task with a results/motif_<task>.json file.
# usage: audit_digest.py <tasks file> [<tasks file> ...]
# top8: largest share of the absolute weight of the 64-bin level held by 8 adjacent bins (0.125 if uniform), with the
# first of these bins; center: share of the 8 central bins; left: share of the left half; edge: share of the first
# and last bin together (0.031 if uniform); peak: position of the largest single-position weight.
import sys,json,numpy as np
for tf in sys.argv[1:]:
    for t in [l.strip() for l in open(tf) if l.strip()]:
        try: r=json.load(open('results/motif_%s.json'%t))
        except Exception: print('%-34s no result'%t); continue
        p=np.array(r['profile64']); p=p/p.sum(); w=np.convolve(p,np.ones(8),'valid'); i=int(w.argmax())
        print('%-34s L %4d mcc %.3f top8 %.3f at bin %2d center %.3f left %.3f edge %.3f peak %d'%(t,r['L'],r['mcc'],w[i],i,p[28:36].sum(),p[:32].sum(),p[0]+p[-1],r['peak_pos']))
