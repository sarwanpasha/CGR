# What a linear model on the pyramid features reads from a task.
# usage: interpret_motifs.py <task> -> results/motif_<task>.json and one line starting with MOTIF
# 1. Known-motif recovery: AUC of the whole-sequence 5-mer weights for separating 5-mers that match the
#    consensus of the assayed factor (either strand) from all other 5-mers, and the 10 largest weights.
# 2. Localization: share of the absolute weight of the 64-bin level in the 8 central bins (0.125 if uniform),
#    share of the same level in the left half (0.5 if symmetric), and share of the single-position level within
#    31 nt of the window center. The json also stores the 1,024 whole-sequence 5-mer weights (w5).
# 3. Consensus: around the position with the largest single-position weight, the preferred nucleotide at each position.
import sys,json,time,itertools,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef,roc_auc_score
T=sys.argv[1]; LUT=np.full(256,4,np.int64)
for i,c in enumerate('ACGT'): LUT[ord(c)]=i; LUT[ord(c.lower())]=i
IU={'A':'A','C':'C','G':'G','T':'T','R':'AG','Y':'CT','S':'CG','W':'AT','K':'GT','M':'AC','N':'ACGT'}
CONS={'CTCF':['CCASYAGRKGGCRSY'],'REST':['CAGCACC','GGACAG'],'GATA1':['WGATAR'],'MAX':['CACGTG']}
def rc(s): return s[::-1].translate(str.maketrans('ACGT','TGCA'))
def motif5(name):
    out=set()
    for c in CONS[name]:
        for i in range(len(c)-4):
            for p in itertools.product(*[IU[x] for x in c[i:i+5]]):
                s=''.join(p); out.add(s); out.add(rc(s))
    return out
def read(s):
    S=[];Y=[];cur=[]
    for l in open('data/nt/%s_%s.fna'%(T,s)):
        l=l.strip()
        if l.startswith('>'):
            if cur: S.append(''.join(cur)); cur=[]
            Y.append(int(l.rsplit('|',1)[1]))
        elif l: cur.append(l)
    if cur: S.append(''.join(cur))
    return S,np.array(Y)
S,Y=read('train'); St,Yt=read('test'); L0=len(S[0])
LEV=[(5,1),(4,4),(3,16),(3,64),(2,0)]; DL=[(r if r else L0)*4**k for k,r in LEV]; OFF=np.concatenate([[0],np.cumsum(DL)])
def pyr(q):
    a=LUT[np.frombuffer(q.encode(),np.uint8)]; o=[]
    for k,r in LEV:
        n=len(a)-k+1; R=r if r else L0; v=np.zeros(R*4**k,np.float32)
        if n>0:
            km=np.zeros(n,np.int64); bad=np.zeros(n,bool)
            for j in range(k): km=km*4+np.minimum(a[j:j+n],3); bad|=a[j:j+n]>3
            pos=np.arange(n)[~bad]; b=(pos*r//n) if r else np.minimum(pos,R-1)
            np.add.at(v,b*4**k+km[~bad],1)
        o.append(v)
    return np.log1p(np.concatenate(o))
t0=time.time(); X=np.stack([pyr(q) for q in S]); Xt=np.stack([pyr(q) for q in St]); mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xt=(Xt-mu)/sd
m=LogisticRegression(C=0.01,max_iter=300).fit(X,Y); full=float(matthews_corrcoef(Yt,m.predict(Xt)))
if len(m.classes_)!=2: print('MOTIF',T,'not binary'); sys.exit()
w=m.coef_[0]; res={'task':T,'L':L0,'mcc':full,'n_train':len(Y)}
K5=[''.join(p) for p in itertools.product('ACGT',repeat=5)]; w5=w[OFF[0]:OFF[1]]; o=np.argsort(w5)[::-1]
name=[n for n in CONS if T.endswith('_'+n)]; line=['MOTIF',T,'mcc %.3f'%full]
if name:
    ms=motif5(name[0]); lab=np.array([k in ms for k in K5]); auc=float(roc_auc_score(lab,w5))
    top=[K5[i]+('*' if lab[i] else '') for i in o[:10]]; ntop=int(lab[o[:10]].sum()); n20=int(lab[o[:20]].sum())
    res.update({'motif':name[0],'n_motif_5mers':int(lab.sum()),'auc_5mer':auc,'top10':top,'motif_in_top10':ntop,'motif_in_top20':n20})
    line+=['motif5 %d'%lab.sum(),'auc %.3f'%auc,'top10hits %d'%ntop,'top20hits %d'%n20,' '.join(top)]
else:
    res['top10']=[K5[i] for i in o[:10]]; res['bottom10']=[K5[i] for i in o[::-1][:10]]; line+=['top5mers',' '.join(res['top10'])]
p64=np.abs(w[OFF[3]:OFF[4]]).reshape(64,64).sum(1); c64=float(p64[28:36].sum()/p64.sum())
pL=np.abs(w[OFF[4]:OFF[5]]).reshape(L0,16).sum(1); c=L0//2; cL=float(pL[c-31:c+31].sum()/pL.sum()); pk=int(pL.argmax())
left=float(p64[:32].sum()/p64.sum())
res.update({'w5':[float(x) for x in w5],'left_share_64':left,'profile64':[float(x) for x in p64],'center_share_64':c64,'center_share_pos':cL,'uniform_share_pos':62.0/L0,'peak_pos':pk,'profile_pos':[float(x) for x in pL]})
line+=['center64 %.3f'%c64,'left64 %.3f'%left,'centerpos %.3f (uniform %.3f)'%(cL,62.0/L0),'peak %d'%pk]
W2=w[OFF[4]:OFF[5]].reshape(L0,16); cons=''
for q in range(max(0,pk-12),min(L0-1,pk+10)):
    s=np.zeros(4)
    for d in range(16): s[d//4]+=max(W2[q,d],0)
    cons+='ACGT'[int(s.argmax())] if s.max()>0.25*np.abs(W2).max() else 'n'
    if q==pk-1: cons+='|'
res['consensus_around_peak']=cons; line.append('cons '+cons)
json.dump(res,open('results/motif_%s.json'%T,'w')); print(' '.join(line),'(%ds)'%(time.time()-t0),flush=True)
