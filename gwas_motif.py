# Trait enrichment of GWAS Catalog variants in enhancer-mark windows that carry the lineage motif of the cell type.
# usage: gwas_motif.py <gwas tsv: trait, chr, pos, snp, p, mapped trait> <K562 window task> <HepG2 window task>
# Windows are data/nt/<task>_{train,test}.fna (bound windows, label 1, and matched negatives, label 0). A window carries
# a motif when its best log-odds score for the JASPAR matrix (both strands) is at least THR (default 0.8) of the maximum
# score of the matrix. Variants with p <= 5e-8 are grouped into red blood cell traits, liver and lipid traits, and all
# other traits. For every window set it reports the number of variants of each group inside the windows and the
# enrichment of the group against all other traits (Fisher exact test).
import sys,os,re,numpy as np
from scipy.stats import fisher_exact
THR=float(os.environ.get('THR','0.8'))
LUT=np.full(256,4,np.uint8)
for i,ch in enumerate('ACGT'): LUT[ord(ch)]=i; LUT[ord(ch.lower())]=i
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
    p=(pfm+0.01)/(pfm+0.01).sum(1,keepdims=True); lo=np.log2(p/0.25).astype(np.float32)
    return np.hstack([lo,np.zeros((lo.shape[0],1),np.float32)])
def best(S,lo):
    w=lo.shape[0]; n,L=S.shape; out=np.empty(n,np.float32)
    for a in range(0,n,400):
        B=S[a:a+400]; acc=np.zeros((B.shape[0],L-w+1),np.float32)
        for j in range(w): acc+=lo[j][B[:,j:L-w+1+j]]
        out[a:a+400]=acc.max(1)
    return out
def read(t):
    C=[];Y=[];S=[]
    for sp in ('train','test'):
        p='data/nt/%s_%s.fna'%(t,sp)
        if not os.path.exists(p): continue
        h=None; buf=[]
        def flush():
            if h is not None and buf:
                C.append(h[:2]); Y.append(h[2]); S.append(LUT[np.frombuffer(''.join(buf)[:1000].encode(),np.uint8)])
        for l in open(p):
            if l[0]=='>':
                flush(); a=l[1:].strip().rsplit('|',1); c,r=a[0].rsplit(':',1); s,e=r.split('-')[-2:]; h=(c,(int(s)+int(e))//2,int(a[1])); buf=[]
            else: buf.append(l.strip())
        flush()
    L=min(len(s) for s in S)
    return C,np.array(Y),np.stack([s[:L] for s in S])
J=motifs('data/jaspar.meme')
def has(S,name):
    lo=lods(J[name]); rc=lo[::-1][:,[3,2,1,0,4]]; mx=float(lo[:,:4].max(1).sum())
    return np.maximum(best(S,lo),best(S,rc))>=THR*mx
BL=re.compile(r'erythrocyte|red blood cell|red cell|hemoglobin|haemoglobin|hematocrit|haematocrit|mean corpuscular|reticulocyte')
LV=re.compile(r'ldl|hdl|cholesterol|triglyceride|lipid|alanine aminotransferase|aspartate aminotransferase|gamma-glutamyl|liver|bilirubin|apolipoprotein|serum albumin')
snp={'blood':{},'liver':{},'other':{}}
for l in open(sys.argv[1],encoding='utf-8',errors='replace'):
    a=l.rstrip('\n').split('\t')
    if len(a)<6 or not a[2].isdigit(): continue
    try:
        if float(a[4])>5e-8: continue
    except ValueError: continue
    t=(a[0]+' '+a[5]).lower(); g='blood' if BL.search(t) else ('liver' if LV.search(t) else 'other')
    snp[g][a[3]]=('chr'+a[1],int(a[2]))
for g in ('blood','liver'):
    for k in snp[g]: snp['other'].pop(k,None)
print('variants: blood %d liver/lipid %d other %d'%(len(snp['blood']),len(snp['liver']),len(snp['other'])),flush=True)
P={g:{} for g in snp}
for g in snp:
    for c,p in snp[g].values(): P[g].setdefault(c,[]).append(p)
    for c in P[g]: P[g][c]=np.array(sorted(P[g][c]))
def count(cent,g):
    n=0
    for c,m in cent:
        v=P[g].get(c)
        if v is not None: n+=int(np.searchsorted(v,m+500,'right')-np.searchsorted(v,m-500,'left'))
    return n
for task,mot,cell in ((sys.argv[2],'GATA1','K562'),(sys.argv[3],'HNF4A','HepG2')):
    C,Y,S=read(task)
    for mname in ('GATA1','HNF4A'):
        h=has(S,mname)
        for lab,sel in (('bound, with %s motif'%mname,(Y==1)&h),('bound, without %s motif'%mname,(Y==1)&~h),('matched negatives',Y==0)):
            cent=[C[i] for i in np.where(sel)[0]]; k={g:count(cent,g) for g in snp}
            out=[]
            for g in ('blood','liver'):
                o,p=fisher_exact([[k[g],len(snp[g])-k[g]],[k['other'],len(snp['other'])-k['other']]]); out.append('%s %4d enrichment %.2f p %.1e'%(g,k[g],o,p))
            print('GW %-6s %-12s %-28s windows %5d | other %5d | %s'%(cell,task,lab,len(cent),k['other'],' | '.join(out)),flush=True)
