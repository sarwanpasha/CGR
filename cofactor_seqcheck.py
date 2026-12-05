# Sequence evidence for candidate partners. usage: cofactor_seqcheck.py <tag> [pairs=40]   (after cofactor_novel.py)
# For each candidate pair (A reads the motif of B) and for the strongest validated pairs of the screen as controls, it
# scans the bound and the matched unbound windows of A with the full JASPAR matrices of A and B and reports
#   occ    share of bound / unbound windows with a site of B in the central 200 nt, and the log2 ratio
#   mode   most frequent offset and relative orientation of the site of B from the best site of A within 50 nt, its
#          share of all such pairs of sites (uniform expectation 1/202 = 0.005), and the number of pairs of sites
#   over   share of the pairs of sites that overlap (a composite or related motif when high)
import sys,json,numpy as np
TAG=sys.argv[1]; NP=int(sys.argv[2]) if len(sys.argv)>2 else 40
LUT=np.full(256,4,np.int64)
for i,c in enumerate('ACGT'): LUT[ord(c)]=i; LUT[ord(c.lower())]=i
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
J=motifs('data/jaspar.meme')
def read(a):
    S={'0':[],'1':[]}; cur=None
    for sp in ('train','test'):
        for l in open('data/nt/%senc_%s_%s.fna'%(TAG,a,sp)):
            if l[0]=='>': cur=[]; S[l.strip().rsplit('|',1)[1]].append(cur)
            else: cur.append(l.strip())
    out=[]
    for y in ('1','0'):
        q=[''.join(c) for c in S[y]]; L=max(len(s) for s in q); out.append(np.stack([LUT[np.frombuffer(s.encode(),np.uint8)] for s in q if len(s)==L]))
    return out
def scan(X,pfm):
    lo=np.log2((pfm+0.01)/(pfm+0.01).sum(1,keepdims=True)/0.25); w=len(lo); n=X.shape[1]-w+1; f=np.zeros((len(X),n),np.float32); r=np.zeros((len(X),n),np.float32)
    mf=np.c_[lo,np.full(w,-2.0)].astype(np.float32); mr=np.c_[lo[::-1,::-1],np.full(w,-2.0)].astype(np.float32)
    for j in range(w): f+=mf[j][X[:,j:j+n]]; r+=mr[j][X[:,j:j+n]]
    return f,r,w
def sites(X,Xn,name):
    f,r,w=scan(X,J[name]); fn,rn,_=scan(Xn,J[name]); thr=np.quantile(np.maximum(fn,rn),0.9999); return f,r,w,thr,np.maximum(fn,rn)>=thr
new=json.load(open('results/cofactor_novel_%s.json'%TAG))['new'][:NP]; P=[(c[1],c[2],c[0],'cand') for c in new]
try: P+=[(x[1],x[2].upper(),x[0],'ctrl') for x in json.load(open('results/cofactor_%s.json'%TAG))['unrelated_pairs'][:12]]
except Exception: pass
cache={}; out=[]
for a,b,ec,kind in P:
    if a.upper() not in J or b not in J: continue
    if a not in cache: cache={a:read(a)}
    X,Xn=cache[a]; L=X.shape[1]; fa,ra,wa,ta,_=sites(X,Xn,a.upper()); fb,rb,wb,tb,hn=sites(X,Xn,b)
    hb=np.maximum(fb,rb)>=tb; cb=np.arange(hb.shape[1])+wb/2.0; cen=(cb>=L/2-100)&(cb<L/2+100)
    op=float(hb[:,cen].any(1).mean()); on=float(hn[:,cen].any(1).mean()); ma=np.maximum(fa,ra); pa=ma.argmax(1); ok=ma.max(1)>=ta
    D=[]
    for i in np.where(ok)[0]:
        sa=1 if fa[i,pa[i]]>=ra[i,pa[i]] else -1; ca=pa[i]+wa/2.0
        for p in np.where(hb[i])[0]:
            d=(p+wb/2.0-ca)*sa
            if abs(d)<=50: D.append((int(round(d)),'same' if (fb[i,p]>=rb[i,p])==(sa==1) else 'opp'))
    if D:
        u,c=np.unique(np.array(['%d %s'%x for x in D]),return_counts=True); k=c.argmax(); mode=u[k]; ms=c[k]/len(D); ov=float(np.mean([abs(x[0])<(wa+wb)/2.0 for x in D]))
    else: mode='-'; ms=0.0; ov=0.0
    print('SEQ %s %-8s %-16s Ec %5.2f | occ %.3f / %.3f log2 %5.2f | A sites %.2f | mode %-9s share %.3f of %4d | over %.2f'%(kind,a,b,ec,op,on,np.log2((op+1e-3)/(on+1e-3)),ok.mean(),mode,ms,len(D),ov),flush=True)
    out.append([kind,a,b,ec,op,on,float(ok.mean()),mode,float(ms),len(D),ov])
json.dump(out,open('results/cofactor_seqcheck_%s.json'%TAG,'w'))
