# Fusion of the pyramid with all fine-tuned foundation models. usage: fusion_all.py <task list file> [prefix filter]
# P  = pyramid ensemble averaged with the CNN branch (as in summit_ensemble.py)
# DB = average of the DNABERT-2 fine-tuning seeds, NT = average of the NT-v2 seeds, F = (DB + NT) / 2
# Reports the MCC of P, DB, NT, F, DB+P, NT+P and (P + DB + NT) / 3 for every task, the number of tasks on which adding
# the pyramid helps, and paired bootstrap intervals (1000 resamples of each test set) of the mean gain.
import sys,glob,json,numpy as np
try: import P as PP
except ImportError: import cgr_features as PP
from sklearn.metrics import matthews_corrcoef as M
def sm(z):
    z=np.asarray(z,float)
    if np.allclose(z.sum(1),1,atol=1e-3) and z.min()>=0: return z
    e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
def L(pat): return [sm(np.load(f)) for f in sorted(glob.glob(pat))]
pre=sys.argv[2] if len(sys.argv)>2 else ''; tasks=[l.strip() for l in open(sys.argv[1]) if l.strip() and l.startswith(pre)]
B=1000; rng=np.random.RandomState(0); K=['P','DB','NT','F','DB+P','NT+P','F+P']; C=[('DB+P','DB'),('NT+P','NT'),('F+P','F'),('F+P','NT'),('F+P','DB'),('F','NT'),('P','F')]
G={c:np.zeros(B) for c in C}; R={}
for T in tasks:
    p=[x for v in ('base','r2','k6','k6w_lr3') for x in L('results/pyr2_%s_%s_s*.npy'%(v,T))]; c=L('results/pyr2_cnn_%s_s*.npy'%T); d=L('results/fmft_dnabert2_%s_s*.npy'%T); n=L('results/fmft_ntv2_250_%s_s*.npy'%T)
    if not (p and c and d and n): print('SKIP',T,len(p),len(c),len(d),len(n)); continue
    y=np.asarray(PP.read(T,'test')[1]); Pp=(np.mean(p,0)+np.mean(c,0))/2; D=np.mean(d,0); N=np.mean(n,0)
    pr={'P':Pp,'DB':D,'NT':N,'F':(D+N)/2,'DB+P':(D+Pp)/2,'NT+P':(N+Pp)/2,'F+P':(D+N+Pp)/3}; a={k:pr[k].argmax(1) for k in K}
    R[T]=[M(y,a[k]) for k in K]; print('FUS %-24s n %d %d %d %d |'%(T,len(p),len(c),len(d),len(n)),' '.join('%.3f'%x for x in R[T]),flush=True)
    for i in range(B):
        ix=rng.randint(0,len(y),len(y)); m={k:M(y[ix],a[k][ix]) for k in K}
        for u,v in C: G[(u,v)][i]+=m[u]-m[v]
A=np.array(list(R.values())); print('tasks',len(R)); print('MEAN',' '.join('%s %.4f'%(k,x) for k,x in zip(K,A.mean(0))))
out={'tasks':R,'mean':dict(zip(K,A.mean(0).tolist()))}
for u,v in C:
    g=G[(u,v)]/len(R); i,j=K.index(u),K.index(v); w=int((A[:,i]>A[:,j]).sum()); out['%s minus %s'%(u,v)]=[float(A[:,i].mean()-A[:,j].mean()),float(np.percentile(g,2.5)),float(np.percentile(g,97.5)),w]
    print('GAIN %-5s minus %-3s %+.4f [%+.4f, %+.4f] better on %d of %d'%(u,v,A[:,i].mean()-A[:,j].mean(),np.percentile(g,2.5),np.percentile(g,97.5),w,len(R)))
json.dump(out,open('results/fusion_all_%s.json'%(pre or 'all'),'w'))
