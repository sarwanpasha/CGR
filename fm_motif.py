# Fine-mapped trait variants inside bound factor motifs, against reporter allelic effects (Siraj et al.).
# usage: fm_motif.py scan <supplement.zip> <hg19ToHg38.over.chain.gz> <task> ... | digest <supplement.zip>
# Variant identifiers of the tables are GRCh37 positions; they are lifted to GRCh38 with the chain file (same
# chromosome, forward strand) and kept only when the reference allele agrees with the window sequence.
# The supplement zip holds media-9.xlsx (S7 high-confidence variants, S8 disease variants) and media-5.xlsx (S10 skew
# per cell type). scan: for each task the factor's own JASPAR matrix is matched in the bound windows (best match at or
# above the 95th percentile of the matched negatives, within 150 nt of the summit); every single-nucleotide variant of
# the tables that falls inside such a match is scored by the change in log-odds (allele 2 minus allele 1).
# digest: compares the change with the measured skew in the cell line of the binding data and in the other cell line.
import sys,os,json,glob,io,zipfile,numpy as np
import sigma_ctrl as S
B='ACGT'
# FMSET=fmneg repeats the scan in the matched negative windows (same matrix and threshold) as a control.
SET=os.environ.get('FMSET','fm'); LAB=0 if SET=='fmneg' else 1
def tables(path):
    cache=path+'.tab.json'
    if os.path.exists(cache): return json.load(open(cache))
    import openpyxl
    z=zipfile.ZipFile(path); T={'s7':{},'s8':{},'s10':{}}
    wb=openpyxl.load_workbook(io.BytesIO(z.read('media-9.xlsx')),read_only=True)
    for ws in wb.worksheets:
        k=ws.title.split('.')[0]
        if k=='S7':
            for i,r in enumerate(ws.iter_rows(values_only=True)):
                if i<2 or r[0] is None: continue
                f=lambda x: None if x in (None,'NA') else float(x)
                T['s7'][r[0]]={'cohort':r[1],'HEPG2':[f(r[28]),f(r[33])],'K562':[f(r[29]),f(r[34])]}
        if k=='S8':
            for i,r in enumerate(ws.iter_rows(values_only=True)):
                if i<2 or r[0] is None: continue
                T['s8'].setdefault(r[0],[]).append(str(r[1]))
    wb=openpyxl.load_workbook(io.BytesIO(z.read('media-5.xlsx')),read_only=True)
    for ws in wb.worksheets:
        if ws.title.split('.')[0]!='S10': continue
        for i,r in enumerate(ws.iter_rows(values_only=True)):
            if i<2 or r[0] is None or r[1] not in ('HEPG2','K562') or r[8] in (None,'NA'): continue
            T['s10'].setdefault(r[0],{})[r[1]]=[float(r[8]),None if r[10] in (None,'NA') else float(r[10]),None if r[3] in (None,'NA') else float(r[3])]
    json.dump(T,open(cache,'w')); return T
def chain(path):
    import gzip
    C={}; cur=None
    for l in gzip.open(path,'rt'):
        a=l.split()
        if not a: continue
        if a[0]=='chain':
            cur=None
            if a[2]==a[7] and a[4]=='+' and a[9]=='+': cur=[int(a[1]),a[2],int(a[5]),int(a[10])]
        elif cur is not None:
            n=int(a[0]); C.setdefault(cur[1],[]).append((cur[2],cur[2]+n,cur[3],cur[0]))
            if len(a)==3: cur[2]+=n+int(a[1]); cur[3]+=n+int(a[2])
    return {c:sorted(v) for c,v in C.items()}
def variants(T,cpath):
    import bisect
    C=chain(cpath); ST={c:[b[0] for b in v] for c,v in C.items()}; V={}; n=0; lost=0
    for vid in set(T['s7'])|set(T['s10']):
        a=vid.split(':')
        if len(a)!=4 or len(a[2])!=1 or len(a[3])!=1 or a[2] not in B or a[3] not in B: continue
        n+=1; c=a[0] if a[0].startswith('chr') else 'chr'+a[0]; p0=int(a[1])-1; best=None
        if c in C:
            i=bisect.bisect_right(ST[c],p0)-1; k=0
            while i>=0 and k<60:
                b=C[c][i]
                if b[0]<=p0<b[1] and (best is None or b[3]>best[3]): best=b
                i-=1; k+=1
        if best is None: lost+=1; continue
        V.setdefault(c,[]).append((best[2]+p0-best[0]+1,a[2],a[3],vid))
    print('single-nucleotide variants',n,'not lifted',lost,flush=True)
    return {c:sorted(v) for c,v in V.items()}
def scan(task):
    try: return scan1(task)
    except Exception as e: print('FM',task,'failed',repr(e),flush=True)
def scan1(task):
    V=GV; M=S.meme('data/jaspar.meme'); name=task.split('_',1)[1].upper()
    if name not in M: return
    P=(M[name]+0.01)/(M[name]+0.01).sum(1,keepdims=True); A=np.log2(P/0.25); m=len(A)
    lut=np.full(256,4,np.int8)
    for i,c in enumerate(B): lut[ord(c)]=i; lut[ord(c.lower())]=i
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
    thr=np.percentile(b[Y==0],95); hit=np.where((Y==LAB)&(b>=thr)&(np.abs(pos+m//2-L//2)<=150))[0]
    idx={c:np.array([v[0] for v in V[c]]) for c in V}; rows=[]; match=[0,0,0]; inwin=0
    for i in np.where(Y==1)[0]:
        c,s0=H[i]
        if c in idx: inwin+=int(np.searchsorted(idx[c],s0+L)-np.searchsorted(idx[c],s0))
    for i in hit:
        c,s0=H[i]
        if c not in idx: continue
        for o in (0,1):
            g0=s0+pos[i]+o; a=np.searchsorted(idx[c],g0); e=np.searchsorted(idx[c],g0+m)
            for k in range(a,e):
                p,ref,alt,vid=V[c][k]; j=p-g0; wb=X[i,pos[i]+j]
                if o==0: match[2]+=1
                if wb<4 and B[wb]==ref: match[o]+=1
                else: continue
                if st[i]>0: d=A[j,B.index(alt)]-A[j,B.index(ref)]
                else: d=A[m-1-j,3-B.index(alt)]-A[m-1-j,3-B.index(ref)]
                rows.append((o,name,vid,float(d),float(b[i]),int(pos[i]+m//2-L//2)))
    o=0 if match[0]>=match[1] else 1; rows=[r[1:] for r in rows if r[0]==o]
    json.dump({'task':task,'offset':o,'match':match,'anchors':int(len(hit)),'inwin':inwin,'rows':rows},open('results/%s_%s.json'%(SET,task),'w'))
    print('FM %s anchors %d variants in bound windows %d in motifs %d (reference allele matched %d and %d of %d, offset %d)'%(task,len(hit),inwin,len(rows),match[0],match[1],match[2],o),flush=True)
def digest(path):
    from scipy.stats import spearmanr,binom_test
    T=tables(path); CELL={'genc':'HEPG2','kenc':'K562'}; OTH={'HEPG2':'K562','K562':'HEPG2'}; R={}
    for f in glob.glob('results/%s_*.json'%SET):
        d=json.load(open(f)); cell=CELL.get(d['task'].split('_',1)[0])
        if cell is None: continue
        for name,vid,dd,bb,rp in d['rows']:
            k=(cell,name,vid)
            if k not in R or abs(dd)>abs(R[k][0]): R[k]=(dd,bb,rp)
    print('variant, factor and cell line triples',len(R),'distinct variants',len(set(k[2] for k in R)))
    for cell in ('HEPG2','K562','both'):
        D=[];O=[];X=[];LF=[]
        for (c,name,vid),(dd,bb,rp) in R.items():
            if cell!='both' and c!=cell: continue
            s=T['s10'].get(vid,{})
            if c not in s: continue
            D.append(dd); O.append(s[c][0]); LF.append(1.0 if s[c][1] is None else s[c][1]); X.append(s[OTH[c]][0] if OTH[c] in s else np.nan)
        D=np.array(D);O=np.array(O);X=np.array(X);LF=np.array(LF)
        if len(D)<10: print('CELL',cell,'too few',len(D)); continue
        r1,p1=spearmanr(D,O); ok=~np.isnan(X); r2,p2=spearmanr(D[ok],X[ok]); r3,p3=spearmanr(D[ok],O[ok])
        print('CELL %s n %d | motif change against skew in the same cell line rho %.3f p %.1e | pairs with both lines n %d same %.3f (p %.1e) other %.3f (p %.1e)'%(cell,len(D),r1,p1,ok.sum(),r3,p3,r2,p2))
        for thr in (3,5):
            for lab,sel in (('all',np.abs(D)>=thr),('skew LFSR below 0.05',(np.abs(D)>=thr)&(LF<0.05))):
                k=int((np.sign(D[sel])==np.sign(O[sel])).sum()); n=int(sel.sum())
                if n: print('   change of %d bits or more, %s: sign agrees %d of %d (%.2f, binomial p %.1e) | mean skew for losses %.3f for gains %.3f'%(thr,lab,k,n,k/float(n),binom_test(k,n,0.5),O[sel&(D<0)].mean() if (sel&(D<0)).any() else float('nan'),O[sel&(D>0)].mean() if (sel&(D>0)).any() else float('nan')))
        sm=np.abs(D)<1
        if sm.any(): print('   change below 1 bit: n %d mean absolute skew %.3f | 3 bits or more: mean absolute skew %.3f'%(sm.sum(),np.abs(O[sm]).mean(),np.abs(O[np.abs(D)>=3]).mean()))
    # per factor
    F={}
    for (c,name,vid),(dd,bb,rp) in R.items():
        s=T['s10'].get(vid,{})
        if c in s: F.setdefault((name,c),[]).append((dd,s[c][0]))
    print('FACTORS with 15 or more variants')
    for k,v in sorted(F.items(),key=lambda kv:-len(kv[1])):
        if len(v)<15: continue
        a=np.array(v); r,p=spearmanr(a[:,0],a[:,1]); print('   %-8s %-5s n %3d rho %.2f p %.1e'%(k[0],k[1],len(v),r,p))
    # list
    L={}
    for (c,name,vid),(dd,bb,rp) in R.items():
        s=T['s10'].get(vid,{}); h=T['s7'].get(vid)
        if c not in s or abs(dd)<3: continue
        sk,lf=s[c][0],s[c][1]; fdr=h[c][1] if h and h[c][1] is not None else None
        if np.sign(sk)!=np.sign(dd) or lf is None or lf>=0.05: continue
        L.setdefault(vid,[]).append((c,name,dd,sk,lf,fdr,rp,s[OTH[c]][0] if OTH[c] in s else float('nan')))
    print('TRAIT VARIANTS with a bound-motif change of 3 bits or more and a concordant skew (LFSR below 0.05):',len(L),'| with a listed disease',sum(1 for v in L if v in T['s8']),'| high-confidence set',sum(1 for v in L if v in T['s7']))
    for vid,v in sorted(L.items(),key=lambda kv:-max(abs(x[3]) for x in kv[1]))[:150]:
        coh=T['s7'][vid]['cohort'] if vid in T['s7'] else '-'
        print('  V %-22s %-12s | %s | %s'%(vid,coh,' ; '.join('%s %s change %.1f skew %.2f other %.2f at %d nt'%(x[1],x[0],x[2],x[3],x[7],x[6]) for x in sorted(v,key=lambda x:-abs(x[2]))[:4]),','.join(sorted(set(T['s8'].get(vid,[])))[:4])[:90]))
if __name__=='__main__':
    if sys.argv[1]=='scan':
        from multiprocessing import Pool
        GV=variants(tables(sys.argv[2]),sys.argv[3])
        Pool(min(int(os.environ.get('NPROC','8')),len(sys.argv)-4)).map(scan,sys.argv[4:],chunksize=1)
    else: digest(sys.argv[2])
