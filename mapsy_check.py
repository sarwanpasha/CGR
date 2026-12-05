import json,numpy as np
from scipy.stats import spearmanr
T=[l.rstrip('\n').split('\t') for l in open('results/mapsy_scores.tsv')]; V=[dict(zip(T[0],v)) for v in T[1:]]
Lb={l.split('\t')[0]:l.rstrip('\n').split('\t')[1:] for l in open('data/mapsy/mapsy_labels.tsv')}
E={k:json.load(open('results/mapsy_%s.json'%k)) for k in ('sai','pan','mms')}
print('scores',len(V),'labels',len(Lb),'esm in labels',sum(v[2]=='1' for v in Lb.values()),{k:len(E[k]) for k in E},'pyr missing',sum(float(v['pyr'])<-1e8 for v in V))
I=[v for v in V if all(v['id'] in E[k] for k in E) and float(v['pyr'])>-1e8 and all(np.isfinite(float(x)) for x in Lb[v['id']][:2])]
y={'vivo':np.array([-float(Lb[v['id']][0]) for v in I]),'vitro':np.array([-float(Lb[v['id']][1]) for v in I])}
S={'pyr':np.array([float(v['pyr']) for v in I]),'mes':np.array([float(v['mes']) for v in I]),'dist':-np.array([float(v['dist']) for v in I])}
for k in E: S[k]=np.array([float(E[k][v['id']]) for v in I])
print('n',len(I),'zero or tied: ',{k:int((S[k]==np.median(S[k])).sum()) for k in S},'dist quartiles',np.percentile(-S['dist'],[25,50,75]))
rs=np.random.RandomState(0); B=[rs.randint(0,len(I),len(I)) for _ in range(1000)]
for t in y:
    r={k:spearmanr(S[k],y[t])[0] for k in S}; bs={k:np.array([spearmanr(S[k][b],y[t][b])[0] for b in B]) for k in S}
    print(t,' '.join('%s %.3f [%.3f,%.3f]'%(k,r[k],np.nanpercentile(bs[k],2.5),np.nanpercentile(bs[k],97.5)) for k in S))
    print('  pyr minus',' '.join('%s [%.3f,%.3f]'%(k,np.nanpercentile(bs['pyr']-bs[k],2.5),np.nanpercentile(bs['pyr']-bs[k],97.5)) for k in ('sai','pan','mms','dist')))
    d=-S['dist']; q=np.percentile(d,[33,67]); g=np.digitize(d,q)
    print('  pyr by distance third',' '.join('%.3f (n=%d)'%(spearmanr(S['pyr'][g==j],y[t][g==j])[0],(g==j).sum()) for j in range(3)),'mms',' '.join('%.3f'%spearmanr(S['mms'][g==j],y[t][g==j])[0] for j in range(3)))
