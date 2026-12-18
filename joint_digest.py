# Joint fine-tuning with pyramid features (fm_joint.py) against plain fine-tuning (fm_finetune.py). usage: joint_digest.py <task list file> [prefix=fmjoint]
# For each model and task: MCC of the joint model (seed 0), MCC of every plain fine-tuning seed, the average of the plain
# seeds (ensemble) and the average of that ensemble with the pyramid ensemble + CNN branch. Paired bootstrap intervals
# (1000 resamples of each test set) of the mean difference of the joint model to the mean single plain run.
import sys,glob,json,numpy as np
try: import P as PP
except ImportError: import cgr_features as PP
from sklearn.metrics import matthews_corrcoef as M
def sm(z):
    z=np.asarray(z,float)
    if np.allclose(z.sum(1),1,atol=1e-3) and z.min()>=0: return z
    e=np.exp(z-z.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
def L(pat): return [sm(np.load(f)) for f in sorted(glob.glob(pat))]
tasks=[l.strip() for l in open(sys.argv[1]) if l.strip()]; PRE=sys.argv[2] if len(sys.argv)>2 else 'fmjoint'; B=1000; rng=np.random.RandomState(0)
for m in ('dnabert2','ntv2_250'):
    R=[]; G=np.zeros(B); n=0
    for T in tasks:
        j=L('results/%s_%s_%s_s0.npy'%(PRE,m,T)); f=L('results/fmft_%s_%s_s*.npy'%(m,T))
        if not (j and f): continue
        y=np.asarray(PP.read(T,'test')[1]); p=[x for v in ('base','r2','k6','k6w_lr3') for x in L('results/pyr2_%s_%s_s*.npy'%(v,T))]; c=L('results/pyr2_cnn_%s_s*.npy'%T)
        Pp=(np.mean(p,0)+np.mean(c,0))/2; a=j[0].argmax(1); fa=[x.argmax(1) for x in f]; ea=np.mean(f,0).argmax(1); pa=((np.mean(f,0)+Pp)/2).argmax(1); ja=((j[0]+Pp)/2).argmax(1)
        r=[M(y,a),float(np.mean([M(y,x) for x in fa])),M(y,ea),M(y,pa),M(y,ja)]; R.append(r); n+=1
        try: s0=json.load(open('results/fmft_%s_%s_s0.json'%(m,T)))['mcc']
        except Exception: s0=float('nan')
        print('JD %-9s %-24s joint %.3f | plain mean of %d runs %.3f (seed 0 %.3f) | plain ensemble %.3f | ensemble + pyramid %.3f | joint + pyramid %.3f'%(m,T,r[0],len(f),r[1],s0,r[2],r[3],r[4]),flush=True)
        for i in range(B):
            ix=rng.randint(0,len(y),len(y)); G[i]+=M(y[ix],a[ix])-np.mean([M(y[ix],x[ix]) for x in fa])
    if n:
        A=np.array(R); g=G/n
        print('JD MEAN %-9s tasks %d joint %.4f plain mean %.4f plain ensemble %.4f ensemble+pyramid %.4f joint+pyramid %.4f | joint minus plain run %+.4f [%+.4f, %+.4f] better on %d of %d'%(m,n,A[:,0].mean(),A[:,1].mean(),A[:,2].mean(),A[:,3].mean(),A[:,4].mean(),A[:,0].mean()-A[:,1].mean(),np.percentile(g,2.5),np.percentile(g,97.5),int((A[:,0]>A[:,1]).sum()),n))
