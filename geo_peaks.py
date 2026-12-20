# Peaks from a GEO supplementary archive, lifted from hg19 to GRCh38 and written as header-only window files that
# peak_overlap.py can read. usage: geo_peaks.py <RAW.tar> <hg19ToHg38.over.chain.gz> <prefix>
# Every *.bed.gz member of the archive is one sample (columns chr, start, end, ...). Its peak centers are lifted with
# the chain file. Written per sample: data/nt/<prefix>_<sample>_train.fna with one header >chr:start-end|1 per peak
# (1,000 nt around the lifted center, no sequence). Samples whose name contains the same condition key (text before
# _rep) are also pooled (union) and intersected (centers of replicate 1 within 300 nt of a replicate 2 center).
import sys,gzip,tarfile,io,re,bisect,os
def chain(path):
    B={}; n=0
    for l in gzip.open(path,'rt'):
        a=l.split()
        if not a: continue
        if a[0]=='chain':
            tn,ts,qn,qsz,qst,qs=a[2],int(a[5]),a[7],int(a[8]),a[9],int(a[10]); t=ts; q=qs; n+=1
        else:
            s=int(a[0]); B.setdefault(tn,[]).append((t,s,q,qn,qsz,qst,n))
            if len(a)==3: t+=s+int(a[1]); q+=s+int(a[2])
    for k in B: B[k].sort()
    return B,{k:[x[0] for x in v] for k,v in B.items()}
def lift(B,S,c,p):
    v=B.get(c)
    if v is None: return None
    i=bisect.bisect_right(S[c],p); best=None
    for j in range(i-1,max(-1,i-60),-1):
        t,s,q,qn,qsz,qst,n=v[j]
        if t<=p<t+s and (best is None or n<best[0]):
            x=q+(p-t); best=(n,qn,x if qst=='+' else qsz-1-x)
    return None if best is None else (best[1],best[2])
B,S=chain(sys.argv[2]); pre=sys.argv[3]; T=tarfile.open(sys.argv[1]); samples={}
for m in T.getmembers():
    if not m.name.endswith('.bed.gz'): continue
    name=re.sub(r'^GSM\d+_','',os.path.basename(m.name)).replace('_FPKM.bed.gz','').replace('.bed.gz','')
    rows=[]; tot=0
    for l in gzip.open(io.BytesIO(T.extractfile(m).read()),'rt'):
        a=l.split()
        if len(a)<3 or not a[1].isdigit(): continue
        tot+=1; r=lift(B,S,a[0],(int(a[1])+int(a[2]))//2)
        if r and '_' not in r[0]: rows.append(r)
    samples[name]=rows; print('SAMPLE %s peaks %d lifted %d'%(name,tot,len(rows)),flush=True)
def write(tag,rows):
    rows=sorted(set(rows))
    with open('data/nt/%s_%s_train.fna'%(pre,tag),'w') as f:
        for c,p in rows: f.write('>%s:%d-%d|1\n'%(c,p-500,p+500))
    print('WROTE %s_%s %d'%(pre,tag,len(rows)),flush=True)
groups={}
for n,r in samples.items():
    write(n,r); groups.setdefault(re.split(r'_?rep',n,flags=re.I)[0],[]).append(r)
for g,rs in groups.items():
    if len(rs)<2: continue
    write(g+'_union',[x for r in rs for x in r])
    ix={}
    for c,p in rs[1]: ix.setdefault(c,[]).append(p)
    for c in ix: ix[c].sort()
    both=[]
    for c,p in rs[0]:
        v=ix.get(c,[]); i=bisect.bisect_left(v,p)
        if any(0<=j<len(v) and abs(v[j]-p)<=300 for j in (i-1,i)): both.append((c,p))
    write(g+'_both',both)
