# Overlap of factor ChIP-seq peaks with the windows of each histone mark. usage: peak_overlap.py <window tasks file> <factor tasks file> [distance=500]
# Both files list task names with data/nt/<task>_{train,test}.fna, whose headers are >chr:start-end|label. For every
# factor, the summit-centered positive windows give the peak positions. For every window task it reports the share of
# positive windows and of matched negative windows (same GC content and CpG count) whose center lies within the
# distance of a factor peak, the odds ratio and the Fisher exact p-value. Writes results/peak_overlap.json.
import sys,os,json,numpy as np
from scipy.stats import fisher_exact
D=int(sys.argv[3]) if len(sys.argv)>3 else 500
def read(t):
    out=[]
    for sp in ('train','test'):
        p='data/nt/%s_%s.fna'%(t,sp)
        if not os.path.exists(p): continue
        for l in open(p):
            if l[0]=='>':
                a=l[1:].strip().rsplit('|',1); c,r=a[0].rsplit(':',1); s,e=r.split('-')[-2:]; out.append((c,(int(s)+int(e))//2,int(a[1])))
    return out
def index(rows):
    d={}
    for c,m,l in rows:
        if l==1: d.setdefault(c,[]).append(m)
    return {c:np.array(sorted(v)) for c,v in d.items()}
def hits(ix,rows,lab):
    n=0; tot=0; by={}
    for c,m,l in rows:
        if l==lab: by.setdefault(c,[]).append(m); tot+=1
    for c,ms in by.items():
        v=ix.get(c)
        if v is None: continue
        ms=np.array(ms); i=np.searchsorted(v,ms); lo=np.clip(i-1,0,len(v)-1); hi=np.clip(i,0,len(v)-1)
        n+=int(((np.abs(v[lo]-ms)<=D)|(np.abs(v[hi]-ms)<=D)).sum())
    return n,tot
W=[l.strip() for l in open(sys.argv[1]) if l.strip()]; F=[l.strip() for l in open(sys.argv[2]) if l.strip()]
WR={t:read(t) for t in W}; WR={t:r for t,r in WR.items() if r}; R={}
for f in F:
    fr=read(f)
    if not fr: print('MISSING',f); continue
    ix=index(fr); npk=sum(len(v) for v in ix.values()); R[f]={}
    print('FACTOR %s peaks %d'%(f,npk),flush=True)
    for t,rows in WR.items():
        if t==f: continue
        a,n1=hits(ix,rows,1); b,n0=hits(ix,rows,0)
        o,p=fisher_exact([[a,n1-a],[b,n0-b]])
        R[f][t]=[a,n1,b,n0,float(o),float(p)]
        print('  %-14s positives %5d of %5d (%.4f) | negatives %5d of %5d (%.4f) | odds ratio %.2f p %.1e'%(t,a,n1,a/max(n1,1),b,n0,b/max(n0,1),o,p),flush=True)
json.dump(R,open(os.environ.get('OUT','results/peak_overlap.json'),'w'))
