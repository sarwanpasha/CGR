# Candidate partners outside the profiled set. usage: cofactor_novel.py <tag>   (after cofactor_screen.py)
# For every factor A of the screen and every JASPAR motif B it computes the enrichment of B in the 5-mer weights of A,
# removes the mean of each B over all A, and lists the strongest pairs in which B was not among the profiled factors,
# with the similarity of B to the motif of A and to the closest profiled motif. Writes results/cofactor_novel_<tag>.json.
import sys,json,itertools,numpy as np
TAG=sys.argv[1]; K5=[''.join(p) for p in itertools.product('ACGT',repeat=5)]; IDX=np.array([['ACGT'.index(c) for c in k] for k in K5])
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
W={}
for t in [l.strip() for l in open('tasks_%senc.txt'%TAG) if l.startswith(TAG+'enc_')]:
    try:
        r=json.load(open('results/motif_%s.json'%t))
        if 'w5' in r: w=np.array(r['w5']); W[t.split('_',1)[1]]=(w-w.mean())/(w.std()+1e-12)
    except Exception: pass
J=motifs('data/jaspar.meme'); N=sorted(J); F=sorted(W); SC=np.stack([score5(J[n]) for n in N]); TOP=np.argsort(SC,1)[:,::-1][:,:20]
E=np.array([[W[a][TOP[j]].mean() for j in range(len(N))] for a in F]); Ec=E-E.mean(0); SIM=np.corrcoef(SC)
prof=[N.index(a.upper()) for a in F if a.upper() in N]; ni={n:i for i,n in enumerate(N)}
C=[]
for i,a in enumerate(F):
    for j,n in enumerate(N):
        if j in prof: continue
        sa=SIM[ni[a.upper()],j] if a.upper() in ni else float('nan'); k=prof[int(np.argmax(SIM[prof,j]))]
        C.append((float(Ec[i,j]),a,n,float(E[i,j]),float(sa),N[k],float(SIM[k,j])))
C.sort(reverse=True); print('factors',len(F),'motifs',len(N),'profiled motifs',len(prof),'pairs',len(C))
new=[c for c in C if c[6]<0.5 and not (c[4]>=0.2)]
print('pairs with a motif unlike every profiled motif (similarity < 0.5) and unlike the motif of A (< 0.2):',len(new),'; centered enrichment > 1.5:',sum(c[0]>1.5 for c in new),'> 1:',sum(c[0]>1 for c in new))
for c in new[:60]: print('CAND %-8s %-16s %5.2f %5.2f simA %5.2f nearest %-8s %.2f'%(c[1],c[2],c[0],c[3],c[4],c[5],c[6]))
json.dump({'all':C[:3000],'new':new[:500]},open('results/cofactor_novel_%s.json'%TAG,'w'))
