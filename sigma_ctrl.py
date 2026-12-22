# Control for the factor-precision result: is the cross-cell-line agreement of the motif spread explained by motif strength?
# usage: sigma_ctrl.py scan <task> [<task> ...]   (writes results/sctrl_<task>.json, one process per task)
#        sigma_ctrl.py digest [min hits=200]
# scan: finds the JASPAR matrix named after the factor (data/jaspar.meme), scans both strands of every window
# (data/nt/<task>_{train,test}.fna), keeps bound windows whose best score reaches the 95th percentile of the matched
# negatives, and fits the hit positions with a centered Gaussian plus a uniform background by EM. It stores the information
# content of the matrix, the robust spread of all hits, the spread of the centered component and its weight.
# digest: Spearman correlation between cell lines of the centered spread, raw and after removing information content,
# matrix length, hit fraction and centered weight by rank regression; the same within families.
import sys,os,json,glob,numpy as np
def meme(path):
    M={};name=None;rows=[]
    for l in open(path):
        if l.startswith('MOTIF'):
            if name and rows: M.setdefault(name,np.array(rows))
            p=l.split(); name=p[2].upper() if len(p)>2 else p[1].upper(); rows=[]
        elif name and l.strip() and l.strip()[0] in '0123456789.' and len(l.split())==4:
            rows.append([float(x) for x in l.split()])
    if name and rows: M.setdefault(name,np.array(rows))
    return M
def read(task):
    X=[];Y=[]
    lut=np.full(256,4,np.int8)
    for i,c in enumerate('ACGT'): lut[ord(c)]=i; lut[ord(c.lower())]=i
    for sp in ('train','test'):
        p='data/nt/%s_%s.fna'%(task,sp)
        if not os.path.exists(p): continue
        y=None
        for l in open(p):
            if l[0]=='>': y=int(l.strip().rsplit('|',1)[1])
            else: X.append(lut[np.frombuffer(l.strip().encode(),np.uint8)]); Y.append(y)
    L=min(len(x) for x in X); return np.array([x[:L] for x in X]),np.array(Y)
def best(X,W):
    m=len(W); n,L=X.shape; out=np.empty(n); pos=np.empty(n)
    Wf=np.hstack([W,np.full((m,1),-10.0)]); Wr=np.hstack([W[::-1,::-1],np.full((m,1),-10.0)])
    for a in range(0,n,2000):
        x=X[a:a+2000]; sf=np.zeros((len(x),L-m+1)); sr=np.zeros_like(sf)
        for j in range(m):
            seg=x[:,j:L-m+1+j]; sf+=Wf[j][seg]; sr+=Wr[j][seg]
        s=np.maximum(sf,sr); k=s.argmax(1); out[a:a+2000]=s[np.arange(len(x)),k]; pos[a:a+2000]=k+m/2.0-L/2.0
    return out,pos
def em(d,L):
    s=min(50.0,L/8.0); w=0.5; u=1.0/L
    for _ in range(300):
        g=w*np.exp(-d*d/(2*s*s))/(s*np.sqrt(2*np.pi)); r=g/(g+(1-w)*u)
        w2=r.mean(); s2=np.sqrt((r*d*d).sum()/max(r.sum(),1e-9))
        if abs(w2-w)<1e-6 and abs(s2-s)<1e-4: break
        w,s=min(max(w2,1e-4),1-1e-4),max(s2,0.5)
    return float(s),float(w)
def scan(task):
    M=meme('data/jaspar.meme'); name=task.split('_',1)[1].upper()
    if name not in M: print('SCTRL',task,'no matrix'); return
    P=(M[name]+0.01)/(M[name]+0.01).sum(1,keepdims=True); ic=float((2+(P*np.log2(P)).sum(1)).sum()); W=np.log2(P/0.25)
    X,Y=read(task); b,pos=best(X,W); thr=np.percentile(b[Y==0],95); hit=(Y==1)&(b>=thr); d=pos[hit]; L=X.shape[1]
    if len(d)<21: print('SCTRL',task,'few hits'); return
    mad=1.4826*np.median(np.abs(d-np.median(d))); s,w=em(d,L)
    r={'task':task,'ic':ic,'len':len(W),'n_hits':int(hit.sum()),'hit_fraction':float(hit.sum())/max(int((Y==1).sum()),1),'sigma_mad':float(mad),'sigma_core':s,'w_core':w,'within20':float((np.abs(d)<=20).mean())}
    json.dump(r,open('results/sctrl_%s.json'%task,'w')); print('SCTRL %s ic %.1f len %d hits %d (%.2f) mad %.1f core %.1f weight %.2f'%(task,ic,len(W),r['n_hits'],r['hit_fraction'],mad,s,w),flush=True)
FAM={'GATA':'GATA1 GATA2 GATA3 GATA4 TRPS1','bZIP':'JUN JUND JUNB FOS FOSL1 FOSL2 ATF1 ATF2 ATF3 ATF4 ATF7 CREB1 CREM CEBPB CEBPA CEBPD CEBPG MAFF MAFK MAFG NFE2 NFE2L2 BACH1 NFIL3 HLF',
'bHLH':'MAX MYC MXI1 MNT USF1 USF2 TCF12 TCF3 TAL1 BHLHE40 SREBF1 SREBF2 MITF TFE3 ARNT HIF1A MLX MLXIP','ETS':'ELF1 ELK1 ELK4 ETS1 GABPA ETV6 ETV4 ELF4 ERG FLI1 SPI1 EHF',
'C2H2':'CTCF REST SP1 SP2 SP4 KLF1 KLF10 KLF16 YY1 ZNF143 ZNF274 EGR1 ZBTB33 ZBTB7A MAZ ZNF263 PATZ1 ZBTB40 ZFX ZNF24 ZEB1 ZNF384 PRDM10 E4F1 ZBED1 IKZF1 ZNF281',
'NR':'HNF4A HNF4G RXRA RXRB NR2F1 NR2F2 NR2F6 ESRRA NR2C1 NR2C2 THRB RARA PPARG NR5A2 NR3C1','Forkhead':'FOXA1 FOXA2 FOXK2 FOXO1 FOXP1 FOXM1 FOXJ3',
'Homeo':'HNF1A HNF1B PBX1 MEIS2 PKNOX1 HHEX ONECUT1 ONECUT2 CUX1 TGIF2 SIX5 PROX1','E2F':'E2F1 E2F4 E2F6 E2F8 TFDP1'}
F2={n:k for k,v in FAM.items() for n in v.split()}
def resid(y,C):
    from scipy.stats import rankdata
    A=np.column_stack([np.ones(len(y))]+[rankdata(c) for c in C]); ry=rankdata(y); return ry-A.dot(np.linalg.lstsq(A,ry,rcond=None)[0])
def digest(minh):
    from scipy.stats import spearmanr,kruskal
    D={}
    for f in glob.glob('results/sctrl_*.json'):
        r=json.load(open(f))
        if r['n_hits']<minh: continue
        p,n=r['task'].split('_',1); D.setdefault(p,{})[n.upper()]=r
    P=sorted(D); print('prefixes',{p:len(D[p]) for p in P})
    for i in range(len(P)):
        for j in range(i+1,len(P)):
            a,b=D[P[i]],D[P[j]]; sh=sorted(set(a)&set(b))
            if len(sh)<8: continue
            for key in ('sigma_mad','sigma_core','within20'):
                x=np.array([a[n][key] for n in sh]); y=np.array([b[n][key] for n in sh])
                r0,p0=spearmanr(x,y)
                cx=[[a[n][k] for n in sh] for k in ('ic','len','hit_fraction','w_core')]; cy=[[b[n][k] for n in sh] for k in ('ic','len','hit_fraction','w_core')]
                r1,p1=spearmanr(resid(x,cx[:2]),resid(y,cy[:2])); r2,p2=spearmanr(resid(x,cx),resid(y,cy))
                print('CTRL %s %s n %d %-10s rho %.2f p %.1e | minus information content and length rho %.2f p %.1e | minus those, hit fraction and centered weight rho %.2f p %.1e'%(P[i],P[j],len(sh),key,r0,p0,r1,p1,r2,p2))
            st=[n for n in sh if a[n]['w_core']>=0.5 and b[n]['w_core']>=0.5]
            if len(st)>=8:
                x=np.array([a[n]['sigma_core'] for n in st]); y=np.array([b[n]['sigma_core'] for n in st]); r,p=spearmanr(x,y)
                cx=[[a[n][k] for n in st] for k in ('ic','len')]; cy=[[b[n][k] for n in st] for k in ('ic','len')]; r1,p1=spearmanr(resid(x,cx),resid(y,cy))
                print('CTRL centered factors only (weight at least 0.5 in both) n %d core rho %.2f p %.1e | minus information content and length rho %.2f p %.1e | range %.0f to %.0f'%(len(st),r,p,r1,p1,x.min(),x.max()))
                print('   ',' '.join('%s(%.0f,%.0f)'%(n,a[n]['sigma_core'],b[n]['sigma_core']) for n in sorted(st,key=lambda n:a[n]['sigma_core'])))
    for p in P:
        v=D[p]; ns=sorted(v); sc=np.array([v[n]['sigma_core'] for n in ns]); ic=np.array([v[n]['ic'] for n in ns])
        r,pv=spearmanr(sc,ic); print('IC %s centered spread vs information content rho %.2f p %.1e (n %d)'%(p,r,pv,len(ns)))
        rs=resid(sc,[ic,[v[n]['len'] for n in ns]]); g={}
        for n,x,raw in zip(ns,rs,sc): g.setdefault(F2.get(n,'other'),[]).append((x,raw))
        gs={k:[t[0] for t in u] for k,u in g.items() if len(u)>=3 and k!='other'}
        if len(gs)>=3:
            H,pk=kruskal(*gs.values()); print('FAMILY %s after removing information content and length: Kruskal-Wallis H %.1f p %.1e | %s'%(p,H,pk,' '.join('%s n%d med core %.0f'%(k,len(g[k]),np.median([t[1] for t in g[k]])) for k in gs)))
if __name__=='__main__':
    if sys.argv[1]=='scan':
        from multiprocessing import Pool
        Pool(min(int(os.environ.get('NPROC','24')),len(sys.argv)-2)).map(scan,sys.argv[2:])
    else: digest(int(sys.argv[2]) if len(sys.argv)>2 else 200)
