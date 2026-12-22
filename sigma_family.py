# Is the positional spread of a factor's motif around its ChIP-seq summit a property of the factor?
# usage: sigma_family.py [min hits=200]
# Reads every results/spread_<task>.json written by theory_spread.py (sigma = robust spread of the best motif match
# around the summit, n_hits, hit_fraction). Tasks are named <prefix>_<FACTOR>; the prefix marks the cell line or the
# window layout. It reports, for every pair of prefixes, the Spearman correlation of sigma over the factors measured
# under both, the same after removing the dependence on the hit fraction, and the spread by DNA-binding-domain family
# with a Kruskal-Wallis test.
import sys,glob,json,re,numpy as np
from scipy.stats import spearmanr,kruskal,rankdata
MINH=int(sys.argv[1]) if len(sys.argv)>1 else 200
FAM={'GATA':'GATA1 GATA2 GATA3 GATA4 TRPS1','bZIP':'JUN JUND JUNB FOS FOSL1 FOSL2 ATF1 ATF2 ATF3 ATF4 ATF7 CREB1 CREM CEBPB CEBPA CEBPD CEBPG MAFF MAFK MAFG NFE2 NFE2L2 BACH1 NFIL3 HLF',
'bHLH':'MAX MYC MXI1 MNT USF1 USF2 TCF12 TCF3 TAL1 BHLHE40 SREBF1 SREBF2 MITF TFE3 ARNT HIF1A MLX MLXIP','ETS':'ELF1 ELK1 ELK4 ETS1 GABPA ETV6 ETV4 ELF4 ERG FLI1 SPI1 EHF',
'C2H2':'CTCF REST SP1 SP2 SP4 KLF1 KLF10 KLF16 YY1 ZNF143 ZNF274 EGR1 ZBTB33 ZBTB7A MAZ ZNF263 PATZ1 ZBTB40 ZFX ZNF24 ZEB1 ZNF384 PRDM10 E4F1 ZBED1 IKZF1 ZNF281',
'NR':'HNF4A HNF4G RXRA RXRB NR2F1 NR2F2 NR2F6 ESRRA NR2C1 NR2C2 THRB RARA PPARG NR5A2 NR3C1','Forkhead':'FOXA1 FOXA2 FOXK2 FOXO1 FOXP1 FOXM1 FOXJ3',
'Homeo':'HNF1A HNF1B PBX1 MEIS2 PKNOX1 HHEX ONECUT1 ONECUT2 CUX1 TGIF2 SIX5 PROX1','E2F':'E2F1 E2F4 E2F6 E2F8 TFDP1'}
F2={n:k for k,v in FAM.items() for n in v.split()}
D={}
for f in glob.glob('results/spread_*.json'):
    try: d=json.load(open(f))
    except Exception: continue
    t=d.get('task',''); 
    if '_' not in t: continue
    p,n=t.split('_',1); s=d.get('sigma')
    if s is None or s!=s or d.get('n_hits',0)<MINH: continue
    D.setdefault(p,{})[n.upper()]=(float(s),float(d.get('hit_fraction',0)),int(d['n_hits']))
print('prefixes',{p:len(v) for p,v in D.items()})
def resid(y,x):
    ry=rankdata(y); rx=rankdata(x); b=np.polyfit(rx,ry,1); return ry-np.polyval(b,rx)
P=sorted(D)
for i in range(len(P)):
    for j in range(i+1,len(P)):
        a,b=D[P[i]],D[P[j]]; sh=sorted(set(a)&set(b))
        if len(sh)<8: continue
        x=np.array([a[n][0] for n in sh]); y=np.array([b[n][0] for n in sh]); hx=np.array([a[n][1] for n in sh]); hy=np.array([b[n][1] for n in sh])
        r,p=spearmanr(x,y); r2,p2=spearmanr(resid(x,hx),resid(y,hy)); rl,pl=spearmanr(np.log(x),np.log(y))
        print('PAIR %-6s %-6s shared %3d | sigma rho %.2f p %.1e | after removing hit fraction rho %.2f p %.1e | median sigma %.1f vs %.1f | median abs log2 ratio %.2f'%(P[i],P[j],len(sh),r,p,r2,p2,np.median(x),np.median(y),np.median(np.abs(np.log2(x/y)))))
for p in P:
    g={}
    for n,(s,h,k) in D[p].items(): g.setdefault(F2.get(n,'other'),[]).append(s)
    gs={k:v for k,v in g.items() if len(v)>=3 and k!='other'}
    if len(gs)>=3:
        H,pv=kruskal(*gs.values())
        print('FAMILY %-6s Kruskal-Wallis H %.1f p %.1e | %s'%(p,H,pv,' '.join('%s n%d med %.0f'%(k,len(v),np.median(v)) for k,v in sorted(gs.items(),key=lambda kv:np.median(kv[1])))))
    r,pv=spearmanr([v[0] for v in D[p].values()],[v[1] for v in D[p].values()])
    print('   %-6s sigma vs hit fraction rho %.2f p %.1e (n %d)'%(p,r,pv,len(D[p])))
for p in P:
    o=sorted(D[p].items(),key=lambda kv:kv[1][0])
    print('ORDER %-6s tightest: %s | widest: %s'%(p,' '.join('%s(%.0f)'%(n,v[0]) for n,v in o[:8]),' '.join('%s(%.0f)'%(n,v[0]) for n,v in o[-8:])))
