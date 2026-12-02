# Positional spread of a factor's motif around the peak summit against the bin width that the data select.
# usage: theory_spread.py <task>        (e.g. kenc_CTCF; needs data/jaspar.meme) -> results/spread_<task>.json
#        theory_spread.py <tasks file> [...]   digest over the tasks that have a result
# Spread: the best match of the factor's JASPAR motif (either strand) is located in every positive window; windows whose
# best score reaches the 95th percentile of the best scores of the negative windows are kept, and sigma is 1.4826 times
# the median absolute deviation of the match center from the window center. The resolution analysis predicts a bin
# width of 2.80 sigma. Selected width: a linear model is fitted to each pyramid level separately and the level with
# the highest validation MCC is taken (widths 1000, 250, 62.5, 15.6 and 1 nt for a 1,000-nt window).
import sys,json,itertools,numpy as np
if sys.argv[1].endswith('.txt'):
    from scipy.stats import spearmanr
    R=[]
    for tf in sys.argv[1:]:
        for t in [l.strip() for l in open(tf) if l.strip()]:
            try: R.append(json.load(open('results/spread_%s.json'%t)))
            except Exception: pass
    R=[r for r in R if r['n_hits']>=200 and r['sigma']==r['sigma']]
    if not R: print('no results'); sys.exit()
    W=np.array([1000,250,62.5,15.625,1.0]); pos=W[1:]
    pred=np.array([2.8*r['sigma'] for r in R]); sel=np.array([W[int(np.argmax(r['val_level']))] for r in R]); nearest=np.array([pos[np.abs(np.log(pos)-np.log(max(p,1.0))).argmin()] for p in pred])
    print('factors with at least 200 motif hits',len(R)); print('sigma: median %.1f, quartiles %.1f to %.1f'%(np.median(pred/2.8),np.percentile(pred/2.8,25),np.percentile(pred/2.8,75)))
    for w in W: print('selected width %6.1f: %3d factors, median sigma %.1f, median predicted width %.1f'%(w,(sel==w).sum(),np.median(pred[sel==w]/2.8) if (sel==w).any() else float('nan'),np.median(pred[sel==w]) if (sel==w).any() else float('nan')))
    print('selected level is the positional level nearest to 2.80 sigma: %d of %d; within one level: %d'%((sel==nearest).sum(),len(R),sum(abs(list(W).index(a)-list(W).index(b))<=1 for a,b in zip(sel,nearest))))
    r,p=spearmanr(pred,sel); print('Spearman of predicted and selected width %.3f (p=%.2g)'%(r,p))
    gain=np.array([r['mcc_level'][int(np.argmax(r['val_level']))]-r['mcc_level'][0] for r in R]); print('test MCC of the selected level minus whole-sequence level: median %.3f'%np.median(gain))
    for r in sorted(R,key=lambda r:r['sigma']): print('SP %-16s hits %5d sigma %6.1f predicted %6.1f selected %6.1f  val %s'%(r['task'],r['n_hits'],r['sigma'],2.8*r['sigma'],W[int(np.argmax(r['val_level']))],' '.join('%.3f'%x for x in r['val_level'])))
    sys.exit()
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
T=sys.argv[1]; name=T.split('_',1)[1].upper(); LUT=np.full(256,4,np.int64)
for i,c in enumerate('ACGT'): LUT[ord(c)]=i; LUT[ord(c.lower())]=i
M=None; cur=None; rows=[]
for l in open('data/jaspar.meme'):
    if l.startswith('MOTIF'):
        if cur==name and len(rows)>=5 and M is None: M=np.array(rows)
        a=l.split(); cur=(a[2] if len(a)>2 else a[1]).upper(); rows=[]
    else:
        a=l.split()
        if len(a)==4:
            try: rows.append([float(x) for x in a])
            except ValueError: pass
if cur==name and len(rows)>=5 and M is None: M=np.array(rows)
if M is None: print('SPREAD',T,'no motif'); sys.exit()
def read(s):
    S=[];Y=[];c=[]
    for l in open('data/nt/%s_%s.fna'%(T,s)):
        l=l.strip()
        if l.startswith('>'):
            if c: S.append(''.join(c)); c=[]
            Y.append(int(l.rsplit('|',1)[1]))
        elif l: c.append(l)
    if c: S.append(''.join(c))
    return S,np.array(Y)
S,Y=read('train'); St,Yt=read('test'); L0=len(S[0]); A=np.stack([LUT[np.frombuffer(q.encode(),np.uint8)] for q in S])
lo=np.log2((M+0.01)/(M+0.01).sum(1,keepdims=True)/0.25); m=len(lo); lf=np.concatenate([lo,np.full((m,1),-2.0)],1); lr=np.concatenate([lo[::-1,::-1],np.full((m,1),-2.0)],1)
n=L0-m+1; sf=np.zeros((len(A),n)); sr=np.zeros((len(A),n))
for j in range(m): sf+=lf[j][A[:,j:j+n]]; sr+=lr[j][A[:,j:j+n]]
sc=np.maximum(sf,sr); best=sc.max(1); at=sc.argmax(1)+m/2.0-L0/2.0; thr=np.percentile(best[Y==0],95); hit=(Y==1)&(best>=thr); d=at[hit]
sigma=float(1.4826*np.median(np.abs(d-np.median(d)))) if hit.sum()>20 else float('nan'); frac=float(hit.sum()/max((Y==1).sum(),1))
LEV=[(5,1),(4,4),(3,16),(3,64),(2,0)]
def lev(a,k,r):
    nn=len(a)-k+1; R=r if r else L0; v=np.zeros(R*4**k,np.float32); km=np.zeros(nn,np.int64); bad=np.zeros(nn,bool)
    for j in range(k): km=km*4+np.minimum(a[j:j+nn],3); bad|=a[j:j+nn]>3
    p=np.arange(nn)[~bad]; b=(p*r//nn) if r else np.minimum(p,R-1); np.add.at(v,b*4**k+km[~bad],1); return np.log1p(v)
At=np.stack([LUT[np.frombuffer(q.encode(),np.uint8)] for q in St]); rs=np.random.RandomState(0); idx=rs.permutation(len(A)); nv=len(A)*15//100; va=idx[:nv]; tr=idx[nv:]; val=[]; tst=[]
for k,r in LEV:
    X=np.stack([lev(a,k,r) for a in A]); Xt=np.stack([lev(a,k,r) for a in At]); mu=X[tr].mean(0); sd=X[tr].std(0)+1e-6
    c=LogisticRegression(C=0.01,max_iter=300).fit((X[tr]-mu)/sd,Y[tr]); val.append(float(matthews_corrcoef(Y[va],c.predict((X[va]-mu)/sd)))); tst.append(float(matthews_corrcoef(Yt,c.predict((Xt-mu)/sd))))
W=[float(L0),L0/4.0,L0/16.0,L0/64.0,1.0]; b=int(np.argmax(val))
res={'task':T,'motif_len':int(m),'n_hits':int(hit.sum()),'hit_fraction':frac,'sigma':sigma,'val_level':val,'mcc_level':tst,'width_sel':W[b]}
json.dump(res,open('results/spread_%s.json'%T,'w')); print('SPREAD',T,'hits %d (%.2f)'%(hit.sum(),frac),'sigma %.1f predicted width %.1f selected %.1f'%(sigma,2.8*sigma,W[b]),'val',' '.join('%.3f'%x for x in val),flush=True)
