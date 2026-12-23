# Motif loss against saturation-mutagenesis reporter data (Kircher et al. 2019). usage: mpra_motif.py <elements.tsv.gz>
# Columns of the table: Chrom, Pos, Ref, Alt, Barcodes, DNA, RNA, Coefficient, pValue, Element, Release (GRCh38 rows are used).
# Part 1: for fixed element and factor pairs the best match of the JASPAR matrix (data/jaspar.meme) in the element is
# located, and for every single-nucleotide variant inside it the change in log-odds is compared with the measured
# log2 effect (Spearman), and variants that lose 3 bits or more are compared with all variants outside the match (AUC).
# Part 2: every ClinVar variant that clin_motif.py placed inside a bound motif (results/clin_*.json) and that lies in
# a reporter element is listed with its measured effect and its percentile among the variants of that element.
import sys,gzip,glob,json,numpy as np
from scipy.stats import spearmanr,rankdata
import sigma_ctrl as S
PAIRS=[('LDLR','SREBF1'),('LDLR','SREBF2'),('LDLR','SP1'),('LDLR.2','SREBF1'),('LDLR.2','SREBF2'),('LDLR.2','SP1'),('HNF4A','HNF1A'),('F9','HNF4A'),('F9','CEBPA'),('SORT1','CEBPA'),('SORT1.2','CEBPA'),('PKLR-24h','KLF1'),('PKLR-24h','GATA1'),('PKLR-48h','KLF1'),('PKLR-48h','GATA1'),('GP1BA','GATA1'),('HBB','KLF1'),('HBG1','GATA1'),('HBG1','KLF1')]
B='ACGT'; E={}
for l in gzip.open(sys.argv[1],'rt'):
    a=l.rstrip('\n').split('\t')
    if a[0]=='Chrom' or a[-1]!='GRCh38' or a[3] not in B or a[2] not in B or int(a[4])<10: continue
    E.setdefault(a[9],[]).append(('chr'+a[0],int(a[1]),a[2],a[3],float(a[7]),float(a[8])))
print('elements',len(E),'variants',sum(len(v) for v in E.values()))
M=S.meme('data/jaspar.meme')
def auc(x,y):
    r=rankdata(np.concatenate([x,y])); return (r[:len(x)].sum()-len(x)*(len(x)+1)/2.0)/(len(x)*len(y))
PX=[];PY=[];seen=set()
for el,f in PAIRS:
    if el not in E or f not in M: print('MPRA',el,f,'missing'); continue
    v=E[el]; lo=min(x[1] for x in v); hi=max(x[1] for x in v); seq=np.full(hi-lo+1,-1)
    for x in v: seq[x[1]-lo]=B.index(x[2])
    P=(M[f]+0.01)/(M[f]+0.01).sum(1,keepdims=True); W=np.log2(P/0.25); m=len(W); best=(-1e9,0,1)
    for i in range(len(seq)-m+1):
        s=seq[i:i+m]
        if (s<0).any(): continue
        sf=W[np.arange(m),s].sum(); sr=W[m-1-np.arange(m),3-s].sum()
        if sf>best[0]: best=(sf,i,1)
        if sr>best[0]: best=(sr,i,-1)
    sc,bp,bs=best; din=[];vin=[];vout=[]
    for c,p,ref,alt,val,pv in v:
        j=p-lo-bp
        if 0<=j<m:
            d=W[j,B.index(alt)]-W[j,B.index(ref)] if bs>0 else W[m-1-j,3-B.index(alt)]-W[m-1-j,3-B.index(ref)]
            din.append(d); vin.append(val)
        else: vout.append(val)
    din=np.array(din);vin=np.array(vin);vout=np.array(vout); des=vin[din<=-3]; rho,p=spearmanr(din,vin)
    if el.split('.')[0].split('-')[0]+f not in seen:
        seen.add(el.split('.')[0].split('-')[0]+f); PX+=list(din); PY+=list(vin)
    print('MPRA %-9s %-7s site %d%s score %.1f | variants in site %d rho %.2f p %.1e | losing 3 bits n %d mean %.2f against outside n %d mean %.2f AUC %.2f'%(el,f,lo+bp,'+' if bs>0 else '-',sc,len(din),rho,p,len(des),des.mean() if len(des) else float('nan'),len(vout),vout.mean(),1-auc(des,vout) if len(des) else float('nan')))
r,p=spearmanr(PX,PY); print('MPRA pooled over distinct element and factor pairs: n %d rho %.2f p %.1e'%(len(PX),r,p))
R={}
for f in glob.glob('results/clin_*.json'):
    for r in json.load(open(f))['rows']: R.setdefault((r[1],r[2],r[3],r[4]),[]).append((r[0],r[10],r[5]))
for el in sorted(E):
    if '.' in el or el.endswith('48h') or el.endswith('flip'): continue
    vals=np.array([x[4] for x in E[el]])
    for c,p,ref,alt,val,pv in sorted(E[el]):
        k=(c,p,ref,alt)
        if k in R:
            fs=sorted(set(x[0] for x in R[k])); d=min(x[1] for x in R[k]); sig=R[k][0][2]
            print('LOOKUP %-8s %s:%d %s>%s | %-34s | %-14s motif change %.1f | reporter %.2f p %.0e percentile %.0f'%(el,c,p,ref,alt,sig[:34],'+'.join(fs),d,val,pv,100.0*(vals<=val).mean()))
