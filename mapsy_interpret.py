# Which sequence changes drive the pyramid score on the MaPSy variants. usage: mapsy_interpret.py   (after mapsy_check.py)
# Each substitution removes 5 overlapping 5-mers of the exon and creates 5 others. The script compares the pyramid score
# and the measured loss of splicing (1) with the change in the 5-mer weights of the linear model on the splice-site
# tasks (interpret_motifs.py), (2) across classes of 5-mers with a known role in exon definition, and (3) 5-mer by 5-mer.
import json,glob,itertools,numpy as np
from scipy.stats import spearmanr
K5=[''.join(p) for p in itertools.product('ACGT',repeat=5)]; KI={k:i for i,k in enumerate(K5)}; CP=str.maketrans('ACGT','TGCA')
T=[l.rstrip('\n').split('\t') for l in open('results/mapsy_scores.tsv')]; V=[dict(zip(T[0],v)) for v in T[1:]]
Lb={l.split('\t')[0]:l.rstrip('\n').split('\t')[1:] for l in open('data/mapsy/mapsy_labels.tsv')}
E={k:json.load(open('results/mapsy_%s.json'%k)) for k in ('sai','pan','mms')}
D={}
for l in open(glob.glob('data/mapsy/MaPsy*.txt')[0]):
    a=l.rstrip('\n').split('\t')
    if len(a)>3: D[a[0]]=(a[2].upper(),a[3].upper()); D[a[1]]=D[a[0]]
R=[]
for v in V:
    i=v['id']
    if i not in D or i not in Lb or float(v['pyr'])<-1e8 or any(i not in E[k] for k in E): continue
    y=[float(x) for x in Lb[i][:2]]
    if not all(np.isfinite(y)): continue
    w,m=D[i]; d=[p for p in range(min(len(w),len(m))) if w[p]!=m[p]]
    if len(w)!=len(m) or len(d)!=1 or d[0]<4 or d[0]>len(w)-5: continue
    p=d[0]; cw=w[p-4:p+5]; cm=m[p-4:p+5]
    if (w[p]==v['ref'])!=(v['strand']=='+'): cw=cw.translate(CP)[::-1]; cm=cm.translate(CP)[::-1]
    if set(cw+cm)-set('ACGT'): continue
    R.append(dict(lost=[KI[cw[j:j+5]] for j in range(5)],gain=[KI[cm[j:j+5]] for j in range(5)],pyr=float(v['pyr']),vivo=-y[0],vitro=-y[1],sai=float(E['sai'][i]),pan=float(E['pan'][i]),mms=float(E['mms'][i])))
n=len(R); print('variants',n); Y={k:np.array([r[k] for r in R]) for k in ('pyr','vivo','vitro','sai','pan','mms')}
X=np.zeros((n,1024))
for a,r in enumerate(R):
    for k in r['lost']: X[a,k]+=1
    for k in r['gain']: X[a,k]-=1
sp=lambda a,b: '%.3f (p=%.0e)'%spearmanr(a,b)
# (1) linear model on the splice-site tasks: loss of weight carried by the 5-mers that the substitution removes
W=[]
for t in ('splice_sites_donors','splice_sites_acceptors'):
    w=np.array(json.load(open('results/motif_%s.json'%t))['w5']); W.append((w-w.mean())/w.std())
W.append((W[0]+W[1])/2)
for nm,w in zip(('donor weights','acceptor weights','mean weights'),W):
    s=X@w; print('LIN %-16s with pyramid score %s | loss in cells %s | loss in extract %s'%(nm,sp(s,Y['pyr']),sp(s,Y['vivo']),sp(s,Y['vitro'])))
wm=W[2]; o=np.argsort(wm); print('  highest mean weights',' '.join(K5[i] for i in o[::-1][:15])); print('  lowest mean weights ',' '.join(K5[i] for i in o[:15]))
# (2) classes of 5-mers
C={'purine-rich with GA (enhancer-like)':[i for i,k in enumerate(K5) if set(k)<=set('AG') and 'GA' in k and 'GGG' not in k],
   'GGG (silencer-like)':[i for i,k in enumerate(K5) if 'GGG' in k],'TAG (silencer-like)':[i for i,k in enumerate(K5) if 'TAG' in k],
   'pyrimidine only':[i for i,k in enumerate(K5) if set(k)<=set('CT')]}
z=lambda a:(a-a.mean())/a.std()
for nm,ix in C.items():
    d=X[:,ix].sum(1); lo=d>0; ga=d<0
    print('CLASS %-36s 5-mers %3d mean weight %+.2f | removed in %3d created in %3d | pyramid z %+.2f / %+.2f | loss in cells z %+.2f / %+.2f | extract z %+.2f / %+.2f | SpliceAI z %+.2f / %+.2f | MMSplice z %+.2f / %+.2f'%(nm,len(ix),wm[ix].mean(),lo.sum(),ga.sum(),z(Y['pyr'])[lo].mean(),z(Y['pyr'])[ga].mean(),z(Y['vivo'])[lo].mean(),z(Y['vivo'])[ga].mean(),z(Y['vitro'])[lo].mean(),z(Y['vitro'])[ga].mean(),z(Y['sai'])[lo].mean(),z(Y['sai'])[ga].mean(),z(Y['mms'])[lo].mean(),z(Y['mms'])[ga].mean()))
# (3) 5-mer by 5-mer: mean signed score over the substitutions that remove (+) or create (-) the 5-mer
cnt=np.abs(X).sum(0); ok=np.where(cnt>=8)[0]; eff={k:np.array([(X[:,j]*z(Y[k])).sum()/cnt[j] for j in ok]) for k in Y}
print('5-mers with at least 8 events',len(ok))
for k in ('pyr','sai','pan','mms'): print('KMER effect of %-4s against measured effect: cells %s | extract %s | against mean weights %s'%(k,sp(eff[k],eff['vivo']),sp(eff[k],eff['vitro']),sp(eff[k],wm[ok])))
print('KMER measured effect in extract against mean weights',sp(eff['vitro'],wm[ok]),'| in cells',sp(eff['vivo'],wm[ok]))
o=np.argsort(eff['pyr'])
print('  removal lowers the pyramid score most :',' '.join('%s(%+.1f,%+.1f)'%(K5[ok[i]],eff['pyr'][i],eff['vitro'][i]) for i in o[::-1][:14]))
print('  removal raises the pyramid score most :',' '.join('%s(%+.1f,%+.1f)'%(K5[ok[i]],eff['pyr'][i],eff['vitro'][i]) for i in o[:14]))
json.dump({'n':n,'kmers':[K5[j] for j in ok],'eff':{k:eff[k].tolist() for k in eff},'count':cnt[ok].tolist()},open('results/mapsy_interpret.json','w'))
