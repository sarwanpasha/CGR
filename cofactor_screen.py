# Cofactor screen: do the 5-mer weights of a linear model on the pyramid features of factor A point to the motif of
# another factor B, and is B then found at the binding sites of A in ChIP-seq data that the model never saw?
# usage: cofactor_screen.py <tag> <cell> [jaspar meme file]   (after encode_peaks.py with TARGETS and interpret_motifs.py)
#   E[A][B]  enrichment of the JASPAR motif of B in the weights of A: mean z-scored weight of the 20 5-mers that score
#            highest under the motif of B (either strand)
#   O[A][B]  co-occupancy: log2 ratio of the share of positive windows of A whose central 200 nt overlap a ChIP-seq peak
#            of B to the same share for the matched negative windows of A
# Prints the rank of each factor's own motif, the rank correlation of E and O over pairs A != B, the share of predicted
# pairs that are co-occupied, and the strongest predicted pairs. Writes results/cofactor_<tag>.json.
import sys,glob,gzip,json,itertools,numpy as np
from scipy.stats import spearmanr
TAG=sys.argv[1]; CELL=sys.argv[2]; MEME=sys.argv[3] if len(sys.argv)>3 else 'data/jaspar.meme'
K5=[''.join(p) for p in itertools.product('ACGT',repeat=5)]; IDX=np.array([['ACGT'.index(c) for c in k] for k in K5])
RC=np.array([K5.index(k[::-1].translate(str.maketrans('ACGT','TGCA'))) for k in K5])
def motifs(path):
    M={}; name=None; rows=[]
    for l in open(path):
        if l.startswith('MOTIF'):
            if name and len(rows)>=5 and name not in M: M[name]=np.array(rows)
            a=l.split(); name=(a[2] if len(a)>2 else a[1]).upper(); rows=[]
        else:
            a=l.split()
            if len(a)==4:
                try: rows.append([float(x) for x in a])
                except ValueError: pass
    if name and len(rows)>=5 and name not in M: M[name]=np.array(rows)
    return M
def score5(pfm):
    lo=np.log2((pfm+0.01)/(pfm+0.01).sum(1,keepdims=True)/0.25); best=np.full(1024,-1e9)
    for i in range(len(lo)-4):
        s=sum(lo[i+j,IDX[:,j]] for j in range(5)); best=np.maximum(best,s)
    return np.maximum(best,best[RC])
tasks=[l.strip() for l in open('tasks_%senc.txt'%TAG) if l.startswith(TAG+'enc_')]
W={}
for t in tasks:
    try:
        r=json.load(open('results/motif_%s.json'%t))
        if 'w5' in r: W[t.split('_',1)[1]]=(np.array(r['w5']),r['mcc'],r['center_share_64'])
    except Exception: pass
J=motifs(MEME); F=sorted(W); FM=[f for f in F if f.upper() in J]; print('factors',len(F),'with a JASPAR motif',len(FM),'JASPAR motifs',len(J),flush=True)
SC={n:score5(J[n]) for n in J}; TOP={n:np.argsort(SC[n])[::-1][:20] for n in J}
def enrich(a,n):
    w=W[a][0]; z=(w-w.mean())/(w.std()+1e-12); return float(z[TOP[n]].mean())
own={}
for a in FM:
    e={n:enrich(a,n) for n in J}; order=sorted(e,key=lambda n:-e[n]); own[a]=(order.index(a.upper())+1,e[a.upper()],order[:5])
rk=np.array([own[a][0] for a in FM]); print('own motif: median rank %d of %d, in top 10 for %d of %d, in top 5%% for %d'%(np.median(rk),len(J),(rk<=10).sum(),len(FM),(rk<=0.05*len(J)).sum()))
def peaks(b):
    g=sorted(glob.glob('data/enc/%s%s_*.bed.gz'%('' if CELL=='K562' else CELL+'-',b)))
    if not g: return None
    D={}
    for l in gzip.open(g[0],'rt'):
        a=l.split('\t'); D.setdefault(a[0],[]).append((int(a[1]),int(a[2])))
    I={}
    for c,v in D.items():
        v=np.array(sorted(v)); I[c]=(v[:,0],np.maximum.accumulate(v[:,1]))
    return I
def windows(a):
    P=[];N=[]
    for sp in ('train','test'):
        for l in open('data/nt/%senc_%s_%s.fna'%(TAG,a,sp)):
            if l[0]=='>':
                h,y=l[1:].strip().rsplit('|',1); c,r=h.split(':'); s=int(r.split('-')[0]); (P if y=='1' else N).append((c,s+400,s+600))
    return P,N
def share(Wn,I):
    k=0
    for c,s,e in Wn:
        if c in I:
            b,en=I[c]; j=np.searchsorted(b,e,'left')-1
            if j>=0 and en[j]>s: k+=1
    return k/max(len(Wn),1),len(Wn)
PK={b:peaks(b) for b in F}; WN={a:windows(a) for a in F}
E=np.full((len(F),len(F)),np.nan); O=np.full((len(F),len(F)),np.nan); FP=np.full((len(F),len(F)),np.nan); FN=np.full((len(F),len(F)),np.nan)
for i,a in enumerate(F):
    for j,b in enumerate(F):
        if PK[b] is None: continue
        fp,n1=share(WN[a][0],PK[b]); fn,n2=share(WN[a][1],PK[b]); FP[i,j]=fp; FN[i,j]=fn
        O[i,j]=np.log2((fp+0.5/n1)/(fn+0.5/n2))
        if b.upper() in J: E[i,j]=enrich(a,b.upper())
m=~np.isnan(E)&~np.isnan(O)&~np.eye(len(F),dtype=bool); print('pairs A!=B with motif and ChIP-seq',int(m.sum()))
r,p=spearmanr(E[m],O[m]); print('Spearman of motif enrichment and co-occupancy over pairs: %.3f (p=%.1e)'%(r,p))
dg=np.eye(len(F),dtype=bool); Ec=E-np.nanmean(np.where(dg,np.nan,E),0,keepdims=True); Oc=O-np.nanmean(np.where(dg,np.nan,O),0,keepdims=True); r2,p2=spearmanr(Ec[m],Oc[m]); print('after removing the mean of each B over all A: %.3f (p=%.1e)'%(r2,p2))
rs=np.random.RandomState(0); null=[]
for _ in range(1000):
    pm=rs.permutation(len(F)); Ep=Ec[pm]; mm=~np.isnan(Ep)&~np.isnan(Oc)&~np.eye(len(F),dtype=bool); null.append(spearmanr(Ep[mm],Oc[mm])[0])
print('permutation of the factors A: p=%.4f'%((np.sum(np.array(null)>=r2)+1)/1001.0))
base=float(np.mean(Oc[m]>0.5)); out={'factors':F,'E':E.tolist(),'O':O.tolist(),'FP':FP.tolist(),'FN':FN.tolist(),'spearman':r,'spearman_centered':r2}
for thr in (1.0,2.0,3.0):
    s=m&(Ec>thr)
    if s.sum(): print('pairs with centered enrichment > %.0f: %d, co-occupancy above the factor mean by > 0.5 in %.2f (all pairs %.2f), median fold of raw co-occupancy %.1f'%(thr,s.sum(),np.mean(Oc[s]>0.5),base,2**np.median(O[s])))
pairs=sorted([(Ec[i,j],F[i],F[j],E[i,j],O[i,j],Oc[i,j],FP[i,j],FN[i,j]) for i in range(len(F)) for j in range(len(F)) if m[i,j]],reverse=True)
print('strongest predicted pairs (A reads the motif of B): centered enrichment, enrichment, log2 co-occupancy, centered, share of A sites with B peak, share of negatives')
for x in pairs[:40]: print('PAIR %-8s %-8s %5.2f %5.2f %5.2f %5.2f %.3f %.3f'%(x[1],x[2],x[0],x[3],x[4],x[5],x[6],x[7]))
# pairs of unrelated motifs: the 5-mer scores of the motifs of A and B are weakly correlated, so B is not a relative of A
SIM=np.full((len(F),len(F)),np.nan)
for i,a in enumerate(F):
    for j,b in enumerate(F):
        if a.upper() in J and b.upper() in J: SIM[i,j]=np.corrcoef(SC[a.upper()],SC[b.upper()])[0,1]
h=m&(SIM<0.2); print('pairs with unrelated motifs (correlation of 5-mer scores < 0.2)',int(h.sum()))
if h.sum()>10:
    rh,ph=spearmanr(Ec[h],Oc[h]); baseh=float(np.mean(Oc[h]>0.5)); print('unrelated motifs: Spearman after centering %.3f (p=%.1e)'%(rh,ph)); out['spearman_unrelated']=rh
    for thr in (1.0,1.5,2.0):
        s=h&(Ec>thr)
        if s.sum(): print('unrelated motifs, centered enrichment > %.1f: %d pairs, co-occupancy above the factor mean by > 0.5 in %.2f (all such pairs %.2f), median fold of raw co-occupancy %.1f'%(thr,s.sum(),np.mean(Oc[s]>0.5),baseh,2**np.median(O[s])))
    ph_=sorted([(Ec[i,j],F[i],F[j],E[i,j],O[i,j],Oc[i,j],FP[i,j],FN[i,j],SIM[i,j]) for i in range(len(F)) for j in range(len(F)) if h[i,j]],reverse=True)
    for x in ph_[:40]: print('HPAIR %-8s %-8s %5.2f %5.2f %5.2f %5.2f %.3f %.3f sim %.2f'%(x[1],x[2],x[0],x[3],x[4],x[5],x[6],x[7],x[8]))
    out['unrelated_pairs']=[list(map(lambda v: v if isinstance(v,str) else float(v),x)) for x in ph_[:200]]
out['SIM']=SIM.tolist(); out['own_rank']={a:int(own[a][0]) for a in own}
out['pairs']=[list(map(lambda v: v if isinstance(v,str) else float(v),x)) for x in pairs[:200]]
json.dump(out,open('results/cofactor_%s.json'%TAG,'w'))
