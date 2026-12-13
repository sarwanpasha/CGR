# Position dependence of exonic 5-mer effects on splicing. usage: splice_position.py   (after mfass_splice.py, vexseq_splice.py, mapsy_splice.py)
# For every exonic substitution at least 3 nt from both exon ends it takes the 5 5-mers removed and the 5 created, the
# distance to the 3' splice site (d3) and to the 5' splice site (d5), the measured loss of splicing and the pyramid score.
# Regions: near3 (d3 <= 25 < d5), near5 (d5 <= 25 < d3), middle (both > 25), short (both <= 25).
# CLASS lines: mean standardized score of the variants that remove minus those that create a 5-mer of a class, by region,
# with a bootstrap interval. KPOS lines: 5-mer by 5-mer, the signed effect in each region and the rank correlation
# between the measured and the pyramid difference of effects between regions.
import csv,gzip,json,glob,itertools,collections,numpy as np
from scipy.stats import spearmanr
K5=[''.join(p) for p in itertools.product('ACGT',repeat=5)]; KI={k:i for i,k in enumerate(K5)}; CP=str.maketrans('ACGT','TGCA'); rc=lambda s: s.translate(CP)[::-1]
def genome(path,want):
    G={}; cur=None; buf=[]; op=gzip.open if path.endswith('.gz') else open
    for l in op(path,'rt'):
        if l[0]=='>':
            if cur in want: G[cur]=''.join(buf).upper()
            cur=l[1:].split()[0]; buf=[]
        elif cur in want: buf.append(l.rstrip())
    if cur in want: G[cur]=''.join(buf).upper()
    return G
def rec(G,c,v,sd,ref,alt,s1,e1,loss,pyr,st):
    if c not in G or not (s1<=v<=e1): st['not exonic']+=1; return None
    g=G[c][v-1]
    if g==ref: ga=alt
    elif g==ref.translate(CP): ga=alt.translate(CP)
    else: st['ref mismatch']+=1; return None
    d3=v-s1 if sd=='+' else e1-v; d5=e1-v if sd=='+' else v-s1
    if d3<3 or d5<3: st['at exon end']+=1; return None
    cw=G[c][v-5:v+4]; cm=cw[:4]+ga+cw[5:]
    if sd=='-': cw,cm=rc(cw),rc(cm)
    if len(cw)!=9 or set(cw+cm)-set('ACGT') or not np.isfinite(loss) or not np.isfinite(pyr) or pyr<-1e8: st['bad']+=1; return None
    st['kept']+=1; return dict(d3=d3,d5=d5,lost=[KI[cw[j:j+5]] for j in range(5)],gain=[KI[cm[j:j+5]] for j in range(5)],loss=loss,pyr=pyr)
def fl(x):
    try: return float(x)
    except Exception: return float('nan')
def tsv(p):
    T=[l.rstrip('\n').split('\t') for l in open(p)]; return [dict(zip(T[0],v)) for v in T[1:]]
DS={}
# MFASS (hg38): exon coordinates from the construct table, with the mapping mode chosen by mfass_splice.py
st=collections.Counter(); mode=json.load(open('results/mfass.json'))['mapping']['mode']; SC={r['id']:r for r in tsv('results/mfass_scores.tsv')}
R_=list(csv.reader(open('data/mfass/snv_data_clean.txt'),delimiter='\t')); H=[h.strip('"') for h in R_[0]]; R_=[[x.strip('"') for x in r] for r in R_[1:]]; ix={h:i for i,h in enumerate(H)}
cS=[i for i,h in enumerate(H) if 'start_hg38' in h and 'snp' not in h][0]; cP1=[i for i,h in enumerate(H) if 'snp_position_hg38' in h and '1based' in h]; cP0=[i for i,h in enumerate(H) if 'snp_position_hg38' in h and '0based' in h]
G=genome('data/cv/GRCh38.primary_assembly.genome.fa.gz',set(r[ix['chr']] for r in R_)); V=[]
for r in R_:
    if r[0] not in SC: continue
    try: s0=int(float(r[cS])); v=int(float(r[cP1[0]])) if cP1 else int(float(r[cP0[0]]))+1; i1,ex,i2=[int(float(r[ix[k]])) for k in ('intron1_len','exon_len','intron2_len')]
    except Exception: st['skip']+=1; continue
    sd=r[ix['strand']]; left={'tx_up':(i1 if sd=='+' else i2),'tx_down':(i2 if sd=='+' else i1),'g_i1':i1,'g_i2':i2}[mode]; s1=s0+left+1; e1=s1+ex-1
    e=rec(G,r[ix['chr']],v,sd,r[ix['ref_allele']].upper(),r[ix['alt_allele']].upper(),s1,e1,-fl(SC[r[0]]['dpsi']),fl(SC[r[0]]['pyr']),st)
    if e: V.append(e)
DS['MFASS']=V; print('MFASS mode',mode,dict(st),flush=True); del G
# Vex-seq and MaPSy (hg19)
hg=glob.glob('data/mapsy/hg19_mapsy.fa')+glob.glob('data/vex/hg19_vex.fa'); VX=tsv('results/vex_scores.tsv'); MP=tsv('results/mapsy_scores.tsv')
G=genome(hg[0],set(r['chrom'] for r in VX+MP)); Lb={l.split('\t')[0]:l.rstrip('\n').split('\t')[1:] for l in open('data/mapsy/mapsy_labels.tsv')}
for nm,rows,lossf in (('Vex-seq',VX,lambda r:-fl(r['dpsi'])),('MaPSy cells',MP,lambda r:-fl(Lb[r['id']][0]) if r['id'] in Lb else float('nan')),('MaPSy extract',MP,lambda r:-fl(Lb[r['id']][1]) if r['id'] in Lb else float('nan'))):
    st=collections.Counter(); V=[]
    for r in rows:
        if len(r['ref'])!=1 or len(r['alt'])!=1: st['not snv']+=1; continue
        e=rec(G,r['chrom'],int(r['pos']),r['strand'],r['ref'].upper(),r['alt'].upper(),int(r['s1']),int(r['e1']),lossf(r),fl(r['pyr']),st)
        if e: V.append(e)
    DS[nm]=V; print(nm,dict(st),flush=True)
C={'purine-rich with GA':[i for i,k in enumerate(K5) if set(k)<=set('AG') and 'GA' in k and 'GGG' not in k],'GGG':[i for i,k in enumerate(K5) if 'GGG' in k],'TAG':[i for i,k in enumerate(K5) if 'TAG' in k],
   'pyrimidine only':[i for i,k in enumerate(K5) if set(k)<=set('CT')],'CA-rich (A/C only, with CA)':[i for i,k in enumerate(K5) if set(k)<=set('AC') and 'CA' in k],'TGCATG-like (GCATG, TGCAT)':[KI['GCATG'],KI['TGCAT']]}
z=lambda a:(a-a.mean())/(a.std()+1e-12); rs=np.random.RandomState(0); OUT={}
for nm,V in DS.items():
    n=len(V)
    if n<100: print(nm,'too few',n); continue
    X=np.zeros((n,1024))
    for a,r in enumerate(V):
        for k in r['lost']: X[a,k]+=1
        for k in r['gain']: X[a,k]-=1
    d3=np.array([r['d3'] for r in V]); d5=np.array([r['d5'] for r in V]); Y={'measured':z(np.array([r['loss'] for r in V])),'pyramid':z(np.array([r['pyr'] for r in V]))}
    REG={'all':np.ones(n,bool),'near3':(d3<=25)&(d5>25),'near5':(d5<=25)&(d3>25),'middle':(d3>25)&(d5>25),'short':(d3<=25)&(d5<=25)}
    print('DATA %-14s n %d | %s | Spearman pyramid vs measured %.3f'%(nm,n,' '.join('%s %d'%(k,v.sum()) for k,v in REG.items()),spearmanr(Y['pyramid'],Y['measured'])[0]),flush=True)
    for cn,ixs in C.items():
        d=X[:,ixs].sum(1)
        for rn,rm in REG.items():
            lo=np.where(rm&(d>0))[0]; ga=np.where(rm&(d<0))[0]
            if len(lo)<8 or len(ga)<8: continue
            o=[]
            for t in ('measured','pyramid'):
                b=[Y[t][rs.choice(lo,len(lo))].mean()-Y[t][rs.choice(ga,len(ga))].mean() for _ in range(1000)]; o.append('%s %+.2f [%+.2f,%+.2f]'%(t,Y[t][lo].mean()-Y[t][ga].mean(),np.percentile(b,2.5),np.percentile(b,97.5)))
            print('CLASS %-14s %-28s %-6s removed %4d created %4d | %s'%(nm,cn,rn,len(lo),len(ga),' | '.join(o)),flush=True)
    E={}
    for rn in ('near3','near5','all'):
        rm=REG[rn]; cnt=np.abs(X[rm]).sum(0); E[rn]=(cnt,{t:(X[rm]*Y[t][rm][:,None]).sum(0)/np.maximum(cnt,1) for t in Y})
    ok=np.where((E['near3'][0]>=10)&(E['near5'][0]>=10))[0]
    if len(ok)>=30:
        dm=E['near3'][1]['measured'][ok]-E['near5'][1]['measured'][ok]; dp=E['near3'][1]['pyramid'][ok]-E['near5'][1]['pyramid'][ok]
        print('KPOS %-14s 5-mers with >= 10 events in both regions %d | measured effect near3 vs near5: Spearman %.3f | pyramid effect near3 vs near5 %.3f | measured difference vs pyramid difference %.3f (p=%.1e)'%((nm,len(ok),spearmanr(E['near3'][1]['measured'][ok],E['near5'][1]['measured'][ok])[0],spearmanr(E['near3'][1]['pyramid'][ok],E['near5'][1]['pyramid'][ok])[0])+tuple(spearmanr(dm,dp))),flush=True)
        o=np.argsort(dm); f=lambda i:'%s(%+.2f/%+.2f;pyr %+.2f/%+.2f)'%(K5[ok[i]],E['near3'][1]['measured'][ok[i]],E['near5'][1]['measured'][ok[i]],E['near3'][1]['pyramid'][ok[i]],E['near5'][1]['pyramid'][ok[i]])
        print('   stronger loss near 3ss when removed:',' '.join(f(i) for i in o[::-1][:10])); print('   stronger loss near 5ss when removed:',' '.join(f(i) for i in o[:10]),flush=True)
    okA=np.where(E['all'][0]>=10)[0]; OUT[nm]={'kmers':[K5[j] for j in okA],'measured':E['all'][1]['measured'][okA].tolist(),'pyramid':E['all'][1]['pyramid'][okA].tolist(),'count':E['all'][0][okA].tolist()}
    print('KALL %-14s 5-mers with >= 10 events %d | pyramid effect vs measured effect %.3f'%(nm,len(okA),spearmanr(E['all'][1]['measured'][okA],E['all'][1]['pyramid'][okA])[0]),flush=True)
N=list(OUT)
for a in range(len(N)):
    for b in range(a+1,len(N)):
        ka={k:i for i,k in enumerate(OUT[N[a]]['kmers'])}; sh=[k for k in OUT[N[b]]['kmers'] if k in ka]
        if len(sh)>=30: print('KREP measured 5-mer effects %s vs %s: shared %d Spearman %.3f'%(N[a],N[b],len(sh),spearmanr([OUT[N[a]]['measured'][ka[k]] for k in sh],[OUT[N[b]]['measured'][OUT[N[b]]['kmers'].index(k)] for k in sh])[0]))
json.dump(OUT,open('results/splice_position.json','w'))
