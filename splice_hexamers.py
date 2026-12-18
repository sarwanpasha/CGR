# Follow-up of splice_position.py on exonic substitutions of MFASS, Vex-seq and MaPSy. usage: splice_hexamers.py
# (1) split-half reliability of the 5-mer effects near the 3' and near the 5' splice site of MFASS, and the correlation
#     between the 2 exon ends corrected for it; (2) effect of each 6-mer (removed minus created, standardized loss) on
#     MFASS with a t statistic, its replication in the pooled Vex-seq and MaPSy variants, and, when data/esrseq.tsv
#     (6-mer, ESRseq score of Ke et al. 2011) is present, the comparison with that table; (3) the GCATG element.
# Writes results/splice_records.json (variants with their 11-nt context) and results/splice_hexamers.json.
import csv,gzip,json,glob,os,itertools,collections,numpy as np
from scipy.stats import spearmanr
try:
    from scipy.stats import binomtest
except ImportError:  # scipy before 1.7
    from scipy.stats import binom_test as _bt
    class _R(object):
        def __init__(self,p): self.pvalue=p
    def binomtest(k,n,p): return _R(_bt(k,n,p))
CP=str.maketrans('ACGT','TGCA'); rc=lambda s: s.translate(CP)[::-1]
def genome(path,want):
    G={}; cur=None; buf=[]; op=gzip.open if path.endswith('.gz') else open
    for l in op(path,'rt'):
        if l[0]=='>':
            if cur in want: G[cur]=''.join(buf).upper()
            cur=l[1:].split()[0]; buf=[]
        elif cur in want: buf.append(l.rstrip())
    if cur in want: G[cur]=''.join(buf).upper()
    return G
def rec(G,c,v,sd,ref,alt,s1,e1,loss,pyr):
    if c not in G or not (s1<=v<=e1): return None
    g=G[c][v-1]
    if g==ref: ga=alt
    elif g==ref.translate(CP): ga=alt.translate(CP)
    else: return None
    d3=v-s1 if sd=='+' else e1-v; d5=e1-v if sd=='+' else v-s1
    cw=G[c][v-6:v+5]; cm=cw[:5]+ga+cw[6:]
    if sd=='-': cw,cm=rc(cw),rc(cm)
    if d3<3 or d5<3 or len(cw)!=11 or set(cw+cm)-set('ACGT') or not np.isfinite(loss) or not np.isfinite(pyr) or pyr<-1e8: return None
    return dict(d3=int(d3),d5=int(d5),w=cw,m=cm,loss=float(loss),pyr=float(pyr))
def fl(x):
    try: return float(x)
    except Exception: return float('nan')
def tsv(p):
    T=[l.rstrip('\n').split('\t') for l in open(p)]; return [dict(zip(T[0],v)) for v in T[1:]]
if os.path.exists('results/splice_records.json'): DS=json.load(open('results/splice_records.json'))
else:
    DS={}; mode=json.load(open('results/mfass.json'))['mapping']['mode']; SC={r['id']:r for r in tsv('results/mfass_scores.tsv')}
    R_=list(csv.reader(open('data/mfass/snv_data_clean.txt'),delimiter='\t')); H=[h.strip('"') for h in R_[0]]; R_=[[x.strip('"') for x in r] for r in R_[1:]]; ix={h:i for i,h in enumerate(H)}
    cS=[i for i,h in enumerate(H) if 'start_hg38' in h and 'snp' not in h][0]; cP1=[i for i,h in enumerate(H) if 'snp_position_hg38' in h and '1based' in h]; cP0=[i for i,h in enumerate(H) if 'snp_position_hg38' in h and '0based' in h]
    G=genome('data/cv/GRCh38.primary_assembly.genome.fa.gz',set(r[ix['chr']] for r in R_)); V=[]
    for r in R_:
        if r[0] not in SC: continue
        try: s0=int(float(r[cS])); v=int(float(r[cP1[0]])) if cP1 else int(float(r[cP0[0]]))+1; i1,ex,i2=[int(float(r[ix[k]])) for k in ('intron1_len','exon_len','intron2_len')]
        except Exception: continue
        sd=r[ix['strand']]; left={'tx_up':(i1 if sd=='+' else i2),'tx_down':(i2 if sd=='+' else i1),'g_i1':i1,'g_i2':i2}[mode]; s1=s0+left+1
        e=rec(G,r[ix['chr']],v,sd,r[ix['ref_allele']].upper(),r[ix['alt_allele']].upper(),s1,s1+ex-1,-fl(SC[r[0]]['dpsi']),fl(SC[r[0]]['pyr']))
        if e: V.append(e)
    DS['MFASS']=V; del G
    hg=glob.glob('data/mapsy/hg19_mapsy.fa')+glob.glob('data/vex/hg19_vex.fa'); VX=tsv('results/vex_scores.tsv'); MP=tsv('results/mapsy_scores.tsv')
    G=genome(hg[0],set(r['chrom'] for r in VX+MP)); Lb={l.split('\t')[0]:l.rstrip('\n').split('\t')[1:] for l in open('data/mapsy/mapsy_labels.tsv')}
    for nm,rows,lossf in (('Vex-seq',VX,lambda r:-fl(r['dpsi'])),('MaPSy cells',MP,lambda r:-fl(Lb[r['id']][0]) if r['id'] in Lb else float('nan')),('MaPSy extract',MP,lambda r:-fl(Lb[r['id']][1]) if r['id'] in Lb else float('nan'))):
        DS[nm]=[e for e in (rec(G,r['chrom'],int(r['pos']),r['strand'],r['ref'].upper(),r['alt'].upper(),int(r['s1']),int(r['e1']),lossf(r),fl(r['pyr'])) for r in rows if len(r['ref'])==1 and len(r['alt'])==1) if e]
    json.dump(DS,open('results/splice_records.json','w'))
print('records',{k:len(v) for k,v in DS.items()},flush=True)
z=lambda a:(a-a.mean())/(a.std()+1e-12)
def design(V,k):
    K=[''.join(p) for p in itertools.product('ACGT',repeat=k)]; KI={q:i for i,q in enumerate(K)}; X=np.zeros((len(V),4**k),np.float32)
    for a,r in enumerate(V):
        for j in range(6-k,6):
            X[a,KI[r['w'][j:j+k]]]+=1; X[a,KI[r['m'][j:j+k]]]-=1
    return K,X
def eff(X,y):
    cnt=np.abs(X).sum(0); return cnt,(X*y[:,None]).sum(0)/np.maximum(cnt,1)
# (1) split-half reliability on MFASS, 5-mers
V=DS['MFASS']; K5,X5=design(V,5); yM=z(np.array([r['loss'] for r in V])); yP=z(np.array([r['pyr'] for r in V])); d3=np.array([r['d3'] for r in V]); d5=np.array([r['d5'] for r in V])
n3=np.where((d3<=25)&(d5>25))[0]; n5=np.where((d5<=25)&(d3>25))[0]; rs=np.random.RandomState(0); O=[]
for _ in range(50):
    a3=rs.permutation(n3); a5=rs.permutation(n5); h=[a3[:len(a3)//2],a3[len(a3)//2:],a5[:len(a5)//2],a5[len(a5)//2:]]; E=[eff(X5[i],yM[i]) for i in h]; ok=np.where(np.min([e[0] for e in E],0)>=6)[0]
    r33=spearmanr(E[0][1][ok],E[1][1][ok])[0]; r55=spearmanr(E[2][1][ok],E[3][1][ok])[0]; rx=np.mean([spearmanr(E[i][1][ok],E[j][1][ok])[0] for i in (0,1) for j in (2,3)]); O.append((r33,r55,rx,len(ok)))
O=np.array(O); m=O.mean(0); print('SPLIT MFASS 5-mers (>= 6 events per half-region; %d 5-mers; 50 random splits): reliability near3 %.3f, near5 %.3f, between ends (half vs half) %.3f, corrected between-end correlation %.3f'%(m[3],m[0],m[1],m[2],m[2]/np.sqrt(m[0]*m[1])),flush=True)
E3=eff(X5[n3],yP[n3]); E5=eff(X5[n5],yP[n5]); print('   (pyramid score: between ends %.3f)'%spearmanr(E3[1],E5[1])[0])
# (2) 6-mers
K6,X6=design(V,6); cnt,e=eff(X6,yM); _,ep=eff(X6,yP); sq=(np.abs(X6)*((yM[:,None]*np.sign(X6)-e[None,:])**2)).sum(0); se=np.sqrt(sq/np.maximum(cnt-1,1))/np.sqrt(np.maximum(cnt,1)); t=e/np.maximum(se,1e-9)
rep=[r for nm in ('Vex-seq','MaPSy extract') for r in DS[nm]]; yr=np.concatenate([z(np.array([r['loss'] for r in DS[nm]])) for nm in ('Vex-seq','MaPSy extract')]); _,Xr=design(rep,6); cr,er=eff(Xr,yr)
ok=np.where(cnt>=15)[0]; print('HEX MFASS 6-mers with >= 15 events %d of 4096 | pyramid effect vs measured effect Spearman %.3f'%(len(ok),spearmanr(e[ok],ep[ok])[0]))
ok2=np.where((cnt>=15)&(cr>=4))[0]; print('HEX replication (Vex-seq + MaPSy extract pooled, >= 4 events): %d 6-mers, MFASS effect vs replication effect Spearman %.3f'%(len(ok2),spearmanr(e[ok2],er[ok2])[0]))
ES={}
if os.path.exists('data/esrseq.tsv'):
    for l in open('data/esrseq.tsv'):
        a=l.split()
        if len(a)>=2 and len(a[0])==6 and set(a[0].upper().replace('U','T'))<=set('ACGT'):
            try: ES[a[0].upper().replace('U','T')]=float(a[1])
            except ValueError: pass
    s=np.array([ES.get(k,0.0) for k in K6]); print('ESRseq table: %d 6-mers with a score | ESRseq vs measured MFASS effect (removal of an enhancer raises loss) Spearman %.3f | ESRseq vs pyramid effect %.3f | measured vs pyramid among 6-mers with ESRseq score 0: %.3f (n=%d)'%(len(ES),spearmanr(s[ok],e[ok])[0],spearmanr(s[ok],ep[ok])[0],spearmanr(e[ok][s[ok]==0],ep[ok][s[ok]==0])[0],(s[ok]==0).sum()))
sig=[i for i in ok if abs(t[i])>=4]; sg=[i for i in sig if cr[i]>=4]; ag=sum(np.sign(e[i])==np.sign(er[i]) for i in sg)
print('HEX 6-mers with |t| >= 4 on MFASS: %d (expected by chance %.2f); with >= 4 replication events %d, same sign in replication %d (binomial p=%.1e)'%(len(sig),len(ok)*6.3e-5,len(sg),ag,binomtest(int(ag),len(sg),0.5).pvalue if sg else 1))
top=sorted(sig,key=lambda i:-abs(t[i]))
for i in top[:60]: print('  HEXTOP %s effect %+.2f t %+5.1f n %3d | pyramid %+.2f | replication %+.2f (n %d) | ESRseq %s'%(K6[i],e[i],t[i],cnt[i],ep[i],er[i],cr[i],('%+.2f'%ES[K6[i]] if K6[i] in ES else ('0' if ES else 'NA'))),flush=True)
json.dump({'kmers':K6,'effect':e.tolist(),'t':t.tolist(),'n':cnt.tolist(),'pyramid':ep.tolist(),'replication':er.tolist(),'replication_n':cr.tolist(),'esrseq':[ES.get(k) for k in K6]},open('results/splice_hexamers.json','w'))
# (3) GCATG
rs=np.random.RandomState(1)
for nm,V2 in DS.items():
    y=z(np.array([r['loss'] for r in V2])); p=z(np.array([r['pyr'] for r in V2]))
    for mot in ('GCATG','TGCATG','GCATGT','TGCAT'):
        lo=np.array([i for i,r in enumerate(V2) if mot in r['w'] and mot not in r['m']],int); ga=np.array([i for i,r in enumerate(V2) if mot in r['m'] and mot not in r['w']],int)
        if len(lo)<3 or len(ga)<3: print('GCATG %-14s %-7s removed %d created %d: too few'%(nm,mot,len(lo),len(ga))); continue
        b=[y[rs.choice(lo,len(lo))].mean()-y[rs.choice(ga,len(ga))].mean() for _ in range(2000)]
        print('GCATG %-14s %-7s removed %3d created %3d | measured removed %+.2f created %+.2f difference %+.2f [%+.2f,%+.2f] | pyramid %+.2f / %+.2f'%(nm,mot,len(lo),len(ga),y[lo].mean(),y[ga].mean(),y[lo].mean()-y[ga].mean(),np.percentile(b,2.5),np.percentile(b,97.5),p[lo].mean(),p[ga].mean()),flush=True)
