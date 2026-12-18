# Which factor motifs the linear readout uses for each histone mark. usage: hist_motifs.py <task list file> [prefix=enc_H]
# For each mark task with results/motif_<task>.json (interpret_motifs.py) it computes, for every JASPAR motif, the mean
# standardized 5-mer weight of the 20 5-mers that best match the motif, centers each motif over the marks, and lists
# the strongest positive and negative motifs per mark. Writes results/hist_motifs.json.
import sys,json,itertools,numpy as np
pre=sys.argv[2] if len(sys.argv)>2 else 'enc_H'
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
W={}; info={}
for t in [l.strip() for l in open(sys.argv[1]) if l.strip().startswith(pre)]:
    try: r=json.load(open('results/motif_%s.json'%t))
    except Exception: continue
    w=np.array(r['w5']); W[t]=(w-w.mean())/(w.std()+1e-12); info[t]=(r.get('mcc'),r.get('center_share_64'))
J=motifs('data/jaspar.meme'); N=sorted(J); F=sorted(W); SC=np.stack([score5(J[n]) for n in N]); TOP=np.argsort(SC,1)[:,::-1][:,:20]
E=np.array([[W[a][TOP[j]].mean() for j in range(len(N))] for a in F]); Ec=E-E.mean(0)
print('marks',len(F),'motifs',len(N)); print('correlation of motif profiles between marks:'); C=np.corrcoef(E)
for i,a in enumerate(F): print('  %-14s mcc %s center %s | '%(a,info[a][0] and round(info[a][0],3),info[a][1] and round(info[a][1],3))+' '.join('%+.2f'%x for x in C[i]))
for i,a in enumerate(F):
    o=np.argsort(E[i]); oc=np.argsort(Ec[i]); w=W[a]; ow=np.argsort(w)
    print('MARK %-14s top 5-mers %s | bottom %s'%(a,' '.join(K5[j] for j in ow[::-1][:8]),' '.join(K5[j] for j in ow[:8])))
    print('   motifs + (raw): %s'%' '.join('%s(%.2f)'%(N[j],E[i,j]) for j in o[::-1][:12])); print('   motifs - (raw): %s'%' '.join('%s(%.2f)'%(N[j],E[i,j]) for j in o[:8]))
    print('   motifs + (vs other marks): %s'%' '.join('%s(%+.2f)'%(N[j],Ec[i,j]) for j in oc[::-1][:12]),flush=True)
json.dump({'marks':F,'motifs':N,'E':E.tolist()},open('results/hist_motifs.json','w'))
