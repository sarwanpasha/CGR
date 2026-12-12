# Pyramid ensemble and CNN branch against fine-tuned foundation models on the summit-centred windows.
# Columns: networks, CNN runs, ensemble, ensemble+CNN, then for each foundation model the MCC of the average of its
# fine-tuning seeds and the MCC of that average combined with the pyramid.
# The last lines give the mean gain from averaging over the targets with a paired bootstrap interval (1000 resamples of the test sets).
import glob,json,numpy as np,P as PP
from sklearn.metrics import matthews_corrcoef as M
def sm(z):
    z=np.asarray(z,float)
    if np.allclose(z.sum(1),1,atol=1e-3) and z.min()>=0: return z
    e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
def L(v,T): return [np.load(f) for x in v for f in sorted(glob.glob('results/pyr2_%s_%s_s*.npy'%(x,T)))]
V=['base','r2','k6','k6w_lr3']; S={}; FM=['dnabert2','ntv2_250']; B=1000; rng=np.random.RandomState(0)
G={m:np.zeros(B) for m in FM}; D={m:np.zeros(B) for m in FM}; n=0
for T in [l.strip() for l in open('tasks_enc.txt') if l.startswith('enc_H')]:
    y=np.asarray(PP.read(T,'test')[1]); p=L(V,T); c=L(['cnn'],T)
    pe=np.mean(p,0); pc=(pe+np.mean(c,0))/2; r=[len(p),len(c),M(y,pe.argmax(1)),M(y,pc.argmax(1))]
    idx=[rng.randint(0,len(y),len(y)) for _ in range(B)]; a=pc.argmax(1)
    for m in FM:
        f=np.mean([sm(np.load(x)) for x in sorted(glob.glob('results/fmft_%s_%s_s*.npy'%(m,T)))],0); b=f.argmax(1); ab=((pc+f)/2).argmax(1)
        r+=[M(y,b),M(y,ab)]
        for i,ix in enumerate(idx):
            mb=M(y[ix],b[ix]); G[m][i]+=M(y[ix],ab[ix])-mb; D[m][i]+=M(y[ix],a[ix])-mb
    S[T]=r; n+=1; print(T[4:],' '.join('%.3f'%x if x<1 else '%d'%x for x in r),flush=True)
print('mean',' '.join('%.3f'%x for x in np.mean(list(S.values()),0)[2:]))
out={'tasks':S}
for m in FM:
    g=G[m]/n; d=D[m]/n; out[m]={'gain':[float(np.percentile(g,2.5)),float(np.percentile(g,97.5))],'pyr_minus_fm':[float(np.percentile(d,2.5)),float(np.percentile(d,97.5))]}
    print('CI',m,'gain from averaging [%.3f, %.3f]'%tuple(out[m]['gain']),'pyramid+CNN minus model [%.3f, %.3f]'%tuple(out[m]['pyr_minus_fm']))
json.dump(out,open('results/summit_ensemble.json','w'))
