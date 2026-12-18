# Validation-based selection among the pyrx.py runs. usage: px_digest.py <task list file>
# For every task: (A) strand-mirror runs or plain runs, whichever ensemble has the higher validation MCC; (B) greedy
# forward selection of runs on the validation set (with replacement, 25 steps). Test MCC is reported once for each
# selected ensemble, alone, averaged with the CNN branch, and as a member of the foundation-model ensembles, next to the
# earlier pyramid ensemble and the fine-tuned models. Paired bootstrap intervals for the mean differences.
import sys,glob,json,re,numpy as np
try: import P as PP
except ImportError: import cgr_features as PP
from sklearn.metrics import matthews_corrcoef as M
def sm(z):
    z=np.asarray(z,float)
    if np.allclose(z.sum(1),1,atol=1e-3) and z.min()>=0: return z
    e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
def L(pat): return [sm(np.load(f)) for f in sorted(glob.glob(pat)) if not f.endswith('_val.npy')]
tasks=[l.strip() for l in open(sys.argv[1]) if l.strip()]; B=1000; rng=np.random.RandomState(0)
K=['Pold','A','Bsel','A+C','B+C','DB','NT','F','F+Pold','F+A+C','F+B+C','NT+B+C']; C=[('A+C','Pold'),('B+C','Pold'),('B+C','NT'),('B+C','F'),('F+B+C','F'),('F+B+C','F+Pold'),('NT+B+C','NT')]
G={c:np.zeros(B) for c in C}; R={}; CH={}
for T in tasks:
    S,Y=PP.read(T,'train'); yt=np.asarray(PP.read(T,'test')[1]); rs0=np.random.RandomState(0); vm=np.zeros(len(Y),bool)
    for c in np.unique(Y):
        ix=np.where(Y==c)[0]; vm[rs0.choice(ix,max(1,len(ix)//10),replace=False)]=True
    yv=np.asarray(Y)[vm]; runs={}
    for f in sorted(glob.glob('results/pyrx_*_%s_s*_val.npy'%T)):
        m=re.match(r'results/pyrx_(.+)_%s_s(\d+)_val\.npy'%re.escape(T),f)
        if m: runs[(m.group(1),int(m.group(2)))]=(np.load(f),np.load(f.replace('_val.npy','.npy')))
    old=[x for v in ('base','r2','k6','k6w_lr3') for x in L('results/pyr2_%s_%s_s*.npy'%(v,T))]; c=L('results/pyr2_cnn_%s_s*.npy'%T); d=L('results/fmft_dnabert2_%s_s*.npy'%T); n=L('results/fmft_ntv2_250_%s_s*.npy'%T)
    if not (runs and old and c and d and n): print('SKIP',T,len(runs),len(old),len(c),len(d),len(n)); continue
    grp={o:[k for k in runs if k[0].endswith('-'+o)] for o in ('none','m')}; vs={o:(M(yv,np.mean([runs[k][0] for k in g],0).argmax(1)) if g else -2) for o,g in grp.items()}; pick=max(vs,key=vs.get)
    A=np.mean([runs[k][1] for k in grp[pick]],0); keys=sorted(runs); sel=[]; cur=None; best=-2
    for _ in range(25):
        cand=[(M(yv,((cur*len(sel)+runs[k][0])/(len(sel)+1) if sel else runs[k][0]).argmax(1)),i) for i,k in enumerate(keys)]; s,i=max(cand)
        if s<best-1e-9 and len(sel)>=5: break
        best=max(best,s); cur=(cur*len(sel)+runs[keys[i]][0])/(len(sel)+1) if sel else runs[keys[i]][0].copy(); sel.append(keys[i])
    Bs=np.mean([runs[k][1] for k in sel],0); Cn=np.mean(c,0); D=np.mean(d,0); N=np.mean(n,0); Po=(np.mean(old,0)+Cn)/2; AC=(A+Cn)/2; BC=(Bs+Cn)/2
    pr={'Pold':Po,'A':A,'Bsel':Bs,'A+C':AC,'B+C':BC,'DB':D,'NT':N,'F':(D+N)/2,'F+Pold':(D+N+Po)/3,'F+A+C':(D+N+AC)/3,'F+B+C':(D+N+BC)/3,'NT+B+C':(N+BC)/2}; a={k:pr[k].argmax(1) for k in K}
    R[T]=[M(yt,a[k]) for k in K]; CH[T]=(pick,vs,len(runs),len(set(sel)))
    print('PX %-22s runs %2d pick %-4s (val none %.3f m %.3f) sel %2d |'%(T,len(runs),pick,vs['none'],vs['m'],len(set(sel))),' '.join('%.3f'%x for x in R[T]),flush=True)
    for i in range(B):
        ix=rng.randint(0,len(yt),len(yt)); mm={k:M(yt[ix],a[k][ix]) for k in set(sum(C,()))}
        for u,v in C: G[(u,v)][i]+=mm[u]-mm[v]
A_=np.array(list(R.values())); print('tasks',len(R),'columns',' '.join(K)); print('PXMEAN',' '.join('%s %.4f'%(k,x) for k,x in zip(K,A_.mean(0))))
for u,v in C:
    g=G[(u,v)]/len(R); i,j=K.index(u),K.index(v); print('PXGAIN %-7s minus %-7s %+.4f [%+.4f, %+.4f] better on %d of %d'%(u,v,A_[:,i].mean()-A_[:,j].mean(),np.percentile(g,2.5),np.percentile(g,97.5),int((A_[:,i]>A_[:,j]).sum()),len(R)))
json.dump({'tasks':R,'columns':K,'choice':{t:[CH[t][0],CH[t][1],CH[t][2],CH[t][3]] for t in CH}},open('results/px_digest.json','w'))
