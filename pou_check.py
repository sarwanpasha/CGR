# Model-free test of the motif associations that the linear readout produced for the histone marks, with the
# POU/octamer association of H3K27me3 as the target. usage: pou_check.py <task list file> [prefix=enc_H]
# Reads data/nt/<task>_{train,test}.fna: 1,000 nt windows centered on ENCODE peak summits whose negatives were
# matched to the positives in GC content and in the number of CpG dinucleotides, so an enrichment measured here
# is not a base-composition effect. Every JASPAR motif is scanned on both strands; the score of a window is the
# best log-odds over all offsets. Reported per mark: the AUC separating positives from their matched negatives,
# the AUC separating this mark's positives from the pooled positives of the other marks, and, for H3K27me3, the
# same quantities after removing windows that lie within 1 kb of an H3K4me3 window (bivalent promoters).
# Writes results/pou_check.json.
import sys,os,json,itertools,numpy as np
from multiprocessing import Pool
PRE=sys.argv[2] if len(sys.argv)>2 else 'enc_H'
FAM=os.environ.get('FAM','POU').split(','); NS=int(os.environ.get('NS','3000')); NPROC=int(os.environ.get('NPROC','36')); rs=np.random.RandomState(0)
LUT=np.full(256,4,np.uint8)
for i,ch in enumerate('ACGT'): LUT[ord(ch)]=i; LUT[ord(ch.lower())]=i
def read_fna(p):
    co=[];la=[];sq=[];h=None;buf=[]
    for l in open(p):
        if l[0]=='>':
            if h is not None: co.append(h[0]);la.append(h[1]);sq.append(''.join(buf))
            a=l[1:].strip().split('|'); h=(a[0],int(a[1])); buf=[]
        else: buf.append(l.strip())
    if h is not None: co.append(h[0]);la.append(h[1]);sq.append(''.join(buf))
    return co,np.array(la),sq
def enc(seqs):
    L=min(len(s) for s in seqs)
    return np.stack([LUT[np.frombuffer(s[:L].encode(),np.uint8)] for s in seqs])
def center(c):
    a=c.split(':')[1].split('-'); return c.split(':')[0],(int(a[0])+int(a[1]))//2
def motifs(path):
    M={};name=None;rows=[]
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
def lods(pfm):
    p=(pfm+0.01)/ (pfm+0.01).sum(1,keepdims=True); lo=np.log2(p/0.25).astype(np.float32)
    return np.vstack([lo.T,np.zeros((1,lo.shape[0]),np.float32)]).T  # extra row for N, score 0
def best(S,lo):
    w=lo.shape[0]; n,L=S.shape; out=np.full(n,-1e9,np.float32)
    for a in range(0,n,400):
        B=S[a:a+400]; acc=np.zeros((B.shape[0],L-w+1),np.float32)
        for j in range(w): acc+=lo[j][B[:,j:L-w+1+j]]
        out[a:a+400]=acc.max(1)
    return out
def rc(lo):
    return lo[::-1][:,[3,2,1,0,4]]
def auc(x,y):
    r=np.empty(len(x),float); o=np.argsort(x,kind='mergesort'); xs=x[o]
    i=0
    while i<len(xs):
        j=i
        while j+1<len(xs) and xs[j+1]==xs[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0+1; i=j+1
    n1=int(y.sum()); n0=len(y)-n1
    if n1==0 or n0==0: return float('nan')
    return (r[y==1].sum()-n1*(n1+1)/2.0)/(n1*n0)
J=motifs('data/jaspar.meme'); NAMES=sorted(J); LO={n:(lods(J[n]),rc(lods(J[n]))) for n in NAMES}
tasks=[l.strip() for l in open(sys.argv[1]) if l.strip().startswith(PRE)]
D={}
for t in tasks:
    co=[];la=[];sq=[]
    for sp in ('train','test'):
        p='data/nt/%s_%s.fna'%(t,sp)
        if not os.path.exists(p): continue
        a,b,c=read_fna(p); co+=a; la+=list(b); sq+=c
    if not sq: print('MISSING',t,flush=True); continue
    la=np.array(la); D[t]=(co,la,sq); print('loaded',t,len(sq),'positives',int((la==1).sum()),flush=True)
tasks=[t for t in tasks if t in D]
k27=[t for t in tasks if 'H3K27me3' in t]; k4=[t for t in tasks if 'H3K4me3' in t]
biv=None
if k27 and k4:
    cen={}
    for c,l in zip(D[k4[0]][0],D[k4[0]][1]):
        if l==1:
            ch,m=center(c); cen.setdefault(ch,[]).append(m)
    for ch in cen: cen[ch]=np.array(sorted(cen[ch]))
    f=[]
    for c,l in zip(D[k27[0]][0],D[k27[0]][1]):
        ch,m=center(c); v=cen.get(ch)
        if v is None: f.append(False); continue
        i=np.searchsorted(v,m); d=min([abs(v[j]-m) for j in (i-1,i) if 0<=j<len(v)] or [10**9]); f.append(d<=1000)
    biv=np.array(f)
    print('H3K27me3 windows within 1 kb of an H3K4me3 window:',int(biv[D[k27[0]][1]==1].sum()),'of',int((D[k27[0]][1]==1).sum()),flush=True)
SUB={}
for t in tasks:
    co,la,sq=D[t]; ip=np.where(la==1)[0]; ineg=np.where(la==0)[0]
    ip=rs.permutation(ip)[:NS]; ineg=rs.permutation(ineg)[:NS]
    SUB[t]=(enc([sq[i] for i in ip]),enc([sq[i] for i in ineg]),ip)
OWN=np.concatenate([[i]*len(SUB[t][0]) for i,t in enumerate(tasks)])
def job(n):
    a,b=LO[n]; out={}; keep=[]
    for t in tasks:
        sp=np.maximum(best(SUB[t][0],a),best(SUB[t][0],b)); sn=np.maximum(best(SUB[t][1],a),best(SUB[t][1],b)); keep.append(sp)
        out[t]=[float(auc(np.concatenate([sp,sn]),np.concatenate([np.ones(len(sp)),np.zeros(len(sn))]))),float(sp.mean()),float(sn.mean())]
    sall=np.concatenate(keep)
    for i,t in enumerate(tasks):
        out[t].append(float(auc(sall,(OWN==i).astype(int))))
    return n,out
if __name__=='__main__':
    P=Pool(NPROC); R=dict(P.map(job,NAMES,chunksize=4)); P.close()
    fam=lambda n: any(f in n for f in FAM)
    print('motifs',len(R),'marks',len(tasks),flush=True)
    for t in tasks:
        o=sorted(R,key=lambda n:-R[n][t][0])
        pou=[n for n in NAMES if fam(n)]; rk=[o.index(n)+1 for n in pou]
        if not pou: pou=[NAMES[0]]; rk=[o.index(NAMES[0])+1]
        print('POUCHK %-16s top: %s'%(t,' '.join('%s(%.3f)'%(n,R[n][t][0]) for n in o[:10])),flush=True)
        print('    vs other marks top: %s'%' '.join('%s(%.3f)'%(n,R[n][t][3]) for n in sorted(R,key=lambda n:-R[n][t][3])[:10]),flush=True)
        print('    family %s n %d mean AUC %.3f best %s(%.3f) median rank %d of %d'%('+'.join(FAM),len(pou),float(np.mean([R[n][t][0] for n in pou])),max(pou,key=lambda n:R[n][t][0]),max(R[n][t][0] for n in pou),int(np.median(rk)),len(o)),flush=True)
    if biv is not None and k27:
        t=k27[0]; co,la,sq=D[t]; ip=SUB[t][2]; bb=biv[ip]
        print('POUCHK bivalency split for %s: %d bivalent, %d not'%(t,int(bb.sum()),int((~bb).sum())),flush=True)
        for n in sorted([x for x in NAMES if fam(x)] or NAMES[:1],key=lambda x:-R[x][t][0])[:6]:
            a,b=LO[n]; sp=np.maximum(best(SUB[t][0],a),best(SUB[t][0],b)); sn=np.maximum(best(SUB[t][1],a),best(SUB[t][1],b))
            y=np.concatenate([np.ones(int((~bb).sum())),np.zeros(len(sn))]); x=np.concatenate([sp[~bb],sn])
            print('    %-18s AUC all %.3f | non-bivalent only %.3f | bivalent only %.3f'%(n,R[n][t][0],auc(x,y),auc(np.concatenate([sp[bb],sn]),np.concatenate([np.ones(int(bb.sum())),np.zeros(len(sn))]))),flush=True)
    json.dump({'marks':tasks,'auc':{n:{t:R[n][t] for t in tasks} for n in NAMES}},open(os.environ.get('OUT','results/pou_check_%s.json'%os.path.basename(sys.argv[1]).split('.')[0]),'w'))
