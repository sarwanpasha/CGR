# Does the E-box signal of the H3K36me3 windows come from splice sites? usage: k36_splice.py <gtf.gz> <task> [<task> ...]
# The E-box CAGGTG is also the consensus of the 5' splice site (CAG|GTG). For every task (data/nt/<task>_{train,test}.fna,
# bound windows label 1, matched negatives label 0) it reports the share of windows that hold an annotated exon end
# (a 5' splice site), the number of CAGGTG occurrences on either strand per window, how many of them sit exactly on an
# annotated 5' splice site, and the AUC of the occurrence count before and after the occurrences on annotated sites
# are removed.
import sys,os,gzip,re,numpy as np
def auc(x,y):
    x=np.asarray(x,float); y=np.asarray(y,int); n1=int(y.sum()); n0=len(y)-n1
    o=np.argsort(x,kind='mergesort'); r=np.empty(len(x)); xs=x[o]; i=0
    while i<len(xs):
        j=i
        while j+1<len(xs) and xs[j+1]==xs[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0+1; i=j+1
    return (r[y==1].sum()-n1*(n1+1)/2.0)/(n1*n0)
DP={};DM={}
for l in gzip.open(sys.argv[1],'rt'):
    if l[0]=='#': continue
    a=l.split('\t',8)
    if a[2]!='exon': continue
    if a[6]=='+': DP.setdefault(a[0],set()).add(int(a[4]))
    else: DM.setdefault(a[0],set()).add(int(a[3]))
SP={c:np.array(sorted(v)) for c,v in DP.items()}; SM={c:np.array(sorted(v)) for c,v in DM.items()}
print('annotated exon ends: plus %d minus %d'%(sum(len(v) for v in SP.values()),sum(len(v) for v in SM.values())),flush=True)
def near(S,c,p):
    v=S.get(c)
    if v is None: return False
    i=np.searchsorted(v,p-1); return i<len(v) and v[i]<=p+1
def inwin(S,c,a,b):
    v=S.get(c)
    return 0 if v is None else int(np.searchsorted(v,b,'right')-np.searchsorted(v,a,'left'))
for t in sys.argv[2:]:
    rows=[]
    for sp in ('train','test'):
        p='data/nt/%s_%s.fna'%(t,sp)
        if not os.path.exists(p): continue
        h=None;buf=[]
        def flush():
            if h is None or not buf: return
            c,s0,y=h; s=''.join(buf).upper(); nd=inwin(SP,c,s0,s0+len(s))+inwin(SM,c,s0,s0+len(s)); tot=0; on=0
            for m in re.finditer('(?=CAGGTG)',s):
                tot+=1; on+=near(SP,c,s0+m.start()+3)
            for m in re.finditer('(?=CACCTG)',s):
                tot+=1; on+=near(SM,c,s0+m.start()+4)
            rows.append((y,nd,tot,on))
        for l in open(p):
            if l[0]=='>':
                flush(); a=l[1:].strip().rsplit('|',1); c,r=a[0].rsplit(':',1); s_,e_=r.split('-')[-2:]; h=(c,int(s_),int(a[1])); buf=[]
            else: buf.append(l.strip())
        flush()
    R=np.array(rows); y=R[:,0]
    for lab in (1,0):
        w=R[y==lab]
        print('K36 %-14s %-9s n %5d | windows with an annotated exon end %.3f | exon ends per window %.2f | CAGGTG per window %.3f | on an annotated 5 prime splice site %d of %d (%.3f)'%(t,'bound' if lab else 'negatives',len(w),(w[:,1]>0).mean(),w[:,1].mean(),w[:,2].mean(),w[:,3].sum(),w[:,2].sum(),w[:,3].sum()/max(w[:,2].sum(),1)),flush=True)
    print('K36 %-14s AUC of the exon-end count %.3f | of the CAGGTG count %.3f | of the CAGGTG count off annotated sites %.3f | of the CAGGTG count in windows without any exon end %.3f'%(t,auc(R[:,1],y),auc(R[:,2],y),auc(R[:,2]-R[:,3],y),auc(R[R[:,1]==0][:,2],y[R[:,1]==0])),flush=True)
