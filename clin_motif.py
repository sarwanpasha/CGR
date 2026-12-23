# ClinVar single-nucleotide variants inside bound factor motifs. usage: clin_motif.py scan <clinvar.vcf.gz> <task> ... | digest
# scan: for each task the factor's own JASPAR matrix is matched in the bound windows (best match at or above the 95th
# percentile of the matched negatives, within 150 nt of the summit). Every non-coding ClinVar single-nucleotide variant
# that falls inside such a match is scored by the change in log-odds (alternative minus reference allele).
# digest: compares the change between pathogenic and benign variants and lists pathogenic variants and variants of
# uncertain significance that remove a bound motif.
import sys,os,json,glob,gzip,numpy as np
import sigma_ctrl as S
COD=('missense','nonsense','synonymous','splice_donor','splice_acceptor','initiat','stop_lost','frameshift','inframe')
def clinvar(path):
    V={}
    for l in gzip.open(path,'rt'):
        if l[0]=='#': continue
        a=l.rstrip('\n').split('\t')
        if len(a[3])!=1 or len(a[4])!=1 or a[4] not in 'ACGT': continue
        info=dict(x.split('=',1) for x in a[7].split(';') if '=' in x); mc=info.get('MC','')
        if any(c in mc for c in COD): continue
        sig=info.get('CLNSIG','')
        V.setdefault('chr'+a[0],[]).append((int(a[1]),a[3],a[4],sig,info.get('GENEINFO','').split(':')[0],mc.split('|')[-1].split(',')[0],info.get('CLNDN','')[:60],a[2]))
    return {c:sorted(v) for c,v in V.items()}
def scan(arg):
    try: return scan1(arg)
    except Exception as e: print('CLIN',arg[0],'failed',repr(e),flush=True)
def scan1(arg):
    task,V=arg; V=GV; M=S.meme('data/jaspar.meme'); name=task.split('_',1)[1].upper()
    if name not in M: return
    P=(M[name]+0.01)/(M[name]+0.01).sum(1,keepdims=True); A=np.log2(P/0.25); m=len(A)
    lut=np.full(256,4,np.int8)
    for i,c in enumerate('ACGT'): lut[ord(c)]=i; lut[ord(c.lower())]=i
    X=[];Y=[];H=[]
    for sp in ('train','test'):
        p='data/nt/%s_%s.fna'%(task,sp)
        if not os.path.exists(p): continue
        for l in open(p):
            if l[0]=='>':
                a=l[1:].strip().rsplit('|',1); c,r=a[0].rsplit(':',1); s_,e_=r.split('-')[-2:]; H.append((c,int(s_))); Y.append(int(a[1]))
            else: X.append(lut[np.frombuffer(l.strip().encode(),np.uint8)])
    L=min(len(x) for x in X); X=np.array([x[:L] for x in X]); Y=np.array(Y); n=len(X)
    Af=np.hstack([A,np.full((m,1),-10.0)]); Ar=np.hstack([A[::-1,::-1],np.full((m,1),-10.0)]); b=np.empty(n); pos=np.empty(n,int); st=np.empty(n,int)
    for a in range(0,n,2000):
        x=X[a:a+2000]; sf=np.zeros((len(x),L-m+1)); sr=np.zeros_like(sf)
        for j in range(m):
            seg=x[:,j:L-m+1+j]; sf+=Af[j][seg]; sr+=Ar[j][seg]
        kf=sf.argmax(1); kr=sr.argmax(1); r=np.arange(len(x)); fw=sf[r,kf]>=sr[r,kr]
        b[a:a+2000]=np.where(fw,sf[r,kf],sr[r,kr]); pos[a:a+2000]=np.where(fw,kf,kr); st[a:a+2000]=np.where(fw,1,-1)
    thr=np.percentile(b[Y==0],95); hit=np.where((Y==1)&(b>=thr)&(np.abs(pos+m//2-L//2)<=150))[0]
    idx={c:np.array([v[0] for v in V[c]]) for c in V}; rows=[]; match=[0,0,0]; B='ACGT'
    for i in hit:
        c,s0=H[i]
        if c not in idx: continue
        for o in (0,1):
            g0=s0+pos[i]+o; a=np.searchsorted(idx[c],g0); e=np.searchsorted(idx[c],g0+m)
            for k in range(a,e):
                p,ref,alt,sig,gene,mc,dn,vid=V[c][k]; j=p-g0; wb=X[i,pos[i]+j]
                if o==0: match[2]+=1
                if wb<4 and B[wb]==ref: match[o]+=1
                else: continue
                if st[i]>0: d=A[j,B.index(alt)]-A[j,B.index(ref)]
                else: d=A[m-1-j,3-B.index(alt)]-A[m-1-j,3-B.index(ref)]
                rows.append((o,name,c,p,ref,alt,sig,gene,mc,dn,vid,float(d),float(b[i]),int(pos[i]+m//2-L//2)))
    o=0 if match[0]>=match[1] else 1; rows=[r[1:] for r in rows if r[0]==o]
    json.dump({'task':task,'offset':o,'match':match,'anchors':int(len(hit)),'rows':rows},open('results/clin_%s.json'%task,'w'))
    print('CLIN %s anchors %d variants in motifs %d (reference allele matched %d and %d of %d, offset %d)'%(task,len(hit),len(rows),match[0],match[1],match[2],o),flush=True)
def auc(x,y):
    from scipy.stats import rankdata
    r=rankdata(np.concatenate([x,y])); return (r[:len(x)].sum()-len(x)*(len(x)+1)/2.0)/(len(x)*len(y))
def digest():
    from scipy.stats import mannwhitneyu
    R={}
    for f in glob.glob('results/clin_*.json'):
        d=json.load(open(f)); cell=d['task'].split('_',1)[0]
        for r in d['rows']:
            k=(r[0],r[1],r[2],r[4]); R.setdefault(k,{'r':r,'cells':set()})['cells'].add(cell)
    V=list(R.values()); print('variant and factor pairs',len(V),'distinct variants',len(set(k[1:] for k in R)))
    cat=lambda s:'P' if ('athogenic' in s and 'Conflicting' not in s) else ('B' if ('enign' in s and 'Conflicting' not in s) else ('U' if 'Uncertain' in s else 'O'))
    G={}
    for v in V: G.setdefault(cat(v['r'][5]),[]).append(v)
    for c in 'PBUO':
        d=np.array([v['r'][10] for v in G.get(c,[])])
        if len(d): print('CLASS %s n %d | mean change %.2f median %.2f | share losing 3 bits or more %.3f | share gaining 3 or more %.3f'%(c,len(d),d.mean(),np.median(d),(d<=-3).mean(),(d>=3).mean()))
    if 'P' in G and 'B' in G:
        p=np.array([v['r'][10] for v in G['P']]); b=np.array([v['r'][10] for v in G['B']])
        print('PATHOGENIC against BENIGN: AUC of motif loss %.3f, Mann-Whitney p %.1e (n %d and %d)'%(auc(-p,-b),mannwhitneyu(p,b,alternative='two-sided')[1],len(p),len(b)))
        for mcs in ('upstream','5_prime','intron','3_prime'):
            p2=np.array([v['r'][10] for v in G['P'] if mcs in v['r'][7]]); b2=np.array([v['r'][10] for v in G['B'] if mcs in v['r'][7]])
            if len(p2)>=5 and len(b2)>=5: print('   %-9s AUC %.3f p %.1e (n %d and %d) | pathogenic losing 3 bits %.2f benign %.2f'%(mcs,auc(-p2,-b2),mannwhitneyu(p2,b2,alternative='two-sided')[1],len(p2),len(b2),(p2<=-3).mean(),(b2<=-3).mean()))
    fmt=lambda v:'%-8s %s:%d %s>%s change %.1f match %.1f at %d nt | %s | %s | %s | %s | cells %s'%(v['r'][0],v['r'][1],v['r'][2],v['r'][3],v['r'][4],v['r'][10],v['r'][11],v['r'][12],v['r'][6],v['r'][7],v['r'][5][:28],v['r'][8][:45],'+'.join(sorted(v['cells'])))
    print('PATHOGENIC non-coding variants inside bound motifs, strongest loss first')
    for v in sorted(G.get('P',[]),key=lambda v:v['r'][10])[:70]: print('  P',fmt(v))
    print('UNCERTAIN variants removing a bound motif (loss of 5 bits or more), both cell lines first')
    for v in sorted([v for v in G.get('U',[]) if v['r'][10]<=-5],key=lambda v:(-len(v['cells']),v['r'][10]))[:80]: print('  U',fmt(v))
if __name__=='__main__':
    if sys.argv[1]=='scan':
        from multiprocessing import Pool
        GV=clinvar(sys.argv[2]); print('non-coding single-nucleotide variants',sum(len(v) for v in GV.values()),flush=True)
        Pool(min(int(os.environ.get('NPROC','8')),len(sys.argv)-3)).map(scan,[(t,None) for t in sys.argv[3:]],chunksize=1)
    else: digest()
