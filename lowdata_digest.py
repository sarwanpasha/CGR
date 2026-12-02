# Table of the low-data experiment (lowdata.sh): test MCC of the pyramid (3-seed ensemble of the base network) and of
# the fine-tuned foundation models for each task and training-set size, and the wall-clock time of the runs.
import glob,json,numpy as np
try: import P as PP
except ImportError: import cgr_features as PP
from sklearn.metrics import matthews_corrcoef as M
def sm(z):
    z=np.asarray(z,float)
    if np.allclose(z.sum(1),1,atol=1e-3) and z.min()>=0: return z
    e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
TM={}
try:
    for l in open('logs/lowdata_time.log'):
        a=l.split(); TM.setdefault((a[0],a[1]),[]).append(int(a[3]))
except IOError: pass
for T in "enhancers promoter_all splice_sites_donors H3K4me3".split():
    for N in (500,2000,8000):
        t='lo%d_%s'%(N,T); y=np.asarray(PP.read(t,'test')[1]); row=['LOW %-22s %5d'%(T,N)]
        f=sorted(glob.glob('results/pyr2_base_%s_s*.npy'%t))
        row.append('pyramid %s (%d seeds, %s s)'%('%.3f'%M(y,np.mean([sm(np.load(x)) for x in f],0).argmax(1)) if f else '  -  ',len(f),'%.0f'%np.mean(TM[('pyramid',t)]) if ('pyramid',t) in TM else '-'))
        for m in ('ntv2_250','dnabert2'):
            g=glob.glob('results/fmft_%s_%s_s0.npy'%(m,t)); row.append('%s %s (%s s)'%(m,'%.3f'%M(y,np.load(g[0]).argmax(1)) if g else '  -  ','%.0f'%TM[(m,t)][0] if (m,t) in TM else '-'))
        print('  '.join(row),flush=True)
