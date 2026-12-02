# MaPSy test set of CAGI5 (Soemedi et al. 2017): the pyramid splice-site score, MaxEntScan, SpliceAI, Pangolin and
# MMSplice against the measured change in splicing efficiency. usage: mapsy_report.py   (after mapsy_splice.py and
# mapsy_specialized.py sai | pan | mms). The data are distributed by CAGI to registered users and are not part of
# this repository. Reads results/mapsy_scores.tsv, data/mapsy/mapsy_labels.tsv and results/mapsy_{sai,pan,mms}.json.
# For every score and every sum of standardized scores it prints the Spearman correlation with the loss of splicing
# efficiency in vivo and in vitro (minus the log2 allelic ratio), and the AUC and average precision for the exonic
# splicing mutations; then paired bootstrap intervals (2,000 resamples) of the gain from adding the pyramid score.
import json,os,numpy as np
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
T=[l.rstrip('\n').split('\t') for l in open('results/mapsy_scores.tsv')]; h=T[0]; V=[dict(zip(h,v)) for v in T[1:]]
Lb={l.split('\t')[0]:l.rstrip('\n').split('\t')[1:] for l in open('data/mapsy/mapsy_labels.tsv')}
E={k:json.load(open('results/mapsy_%s.json'%k)) for k in ('sai','pan','mms') if os.path.exists('results/mapsy_%s.json'%k)}
ids=[v['id'] for v in V if all(v['id'] in E[k] for k in E) and v['id'] in Lb and float(v['pyr'])>-1e8]
D={v['id']:v for v in V}; vivo=np.array([-float(Lb[i][0]) for i in ids]); vitro=np.array([-float(Lb[i][1]) for i in ids]); esm=np.array([int(float(Lb[i][2])) for i in ids])
S={'pyr':np.array([float(D[i]['pyr']) for i in ids]),'mes':np.array([float(D[i]['mes']) for i in ids])}
for k in E: S[k]=np.array([float(E[k][i]) for i in ids])
def z(x): r=rankdata(x); return (r-r.mean())/(r.std()+1e-12)
C={k:z(S[k]) for k in S}; spec=[k for k in ('sai','pan','mms') if k in S]
combos={'pyr':['pyr'],'mes':['mes']}
for k in spec: combos[k]=[k]; combos['pyr+'+k]=['pyr',k]
if len(spec)>1: combos['spec']=spec; combos['pyr+spec']=['pyr']+spec
sc={n:np.sum([C[k] for k in ks],0) for n,ks in combos.items()}
ok=np.isfinite(vivo)&np.isfinite(vitro)
def met(x,m):
    return (spearmanr(x[m],vivo[m])[0],spearmanr(x[m],vitro[m])[0],roc_auc_score(esm[m],x[m]) if 0<esm[m].sum()<m.sum() else float('nan'),average_precision_score(esm[m],x[m]) if esm[m].sum()>0 else float('nan'))
motif=np.array([D[i]['motif']=='True' for i in ids]); exon=np.array([int(D[i]['s1'])<=int(D[i]['pos'])<=int(D[i]['e1']) for i in ids])
res={}
for nm,mk in (('all',ok),('exonic outside motifs',ok&exon&~motif),('motif',ok&motif)):
    if mk.sum()<30: continue
    print('MAPSY %s n=%d splicing mutations=%d (rate %.3f)'%(nm,mk.sum(),esm[mk].sum(),esm[mk].mean())); res[nm]={'n':int(mk.sum()),'esm':int(esm[mk].sum())}
    for n in sc:
        a=met(sc[n],mk); res[nm][n]=[float(v) for v in a]; print('  %-10s spearman vivo %.3f vitro %.3f  AUC %.3f  AP %.3f'%((n,)+a))
    rs=np.random.RandomState(0); idx=np.where(mk)[0]; B=int(os.environ.get("NB","2000"))
    for base in spec+(['spec'] if 'spec' in sc else []):
        g=np.zeros((B,3))
        for b in range(B):
            ix=rs.choice(idx,len(idx)); m2=np.zeros(len(ids),bool)
            sv=spearmanr(sc['pyr+'+base][ix],vivo[ix])[0]-spearmanr(sc[base][ix],vivo[ix])[0]; st=spearmanr(sc['pyr+'+base][ix],vitro[ix])[0]-spearmanr(sc[base][ix],vitro[ix])[0]
            ap=(average_precision_score(esm[ix],sc['pyr+'+base][ix])-average_precision_score(esm[ix],sc[base][ix])) if esm[ix].sum()>0 else np.nan
            g[b]=(sv,st,ap)
        lo=np.nanpercentile(g,2.5,0); hi=np.nanpercentile(g,97.5,0); res[nm]['gain_'+base]=[[float(a),float(b)] for a,b in zip(lo,hi)]
        print('  gain from adding the pyramid to %-5s: spearman vivo [%.3f, %.3f] vitro [%.3f, %.3f] AP [%.3f, %.3f]'%(base,lo[0],hi[0],lo[1],hi[1],lo[2],hi[2]))
json.dump(res,open('results/mapsy_report.json','w'),indent=1)
