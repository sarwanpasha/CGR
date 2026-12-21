# Time-split check of the splice-site variant scores. usage: cv_timesplit.py <old id-to-significance tsv> [variants tsv]
# The variants table (results/cv_variants.tsv, written by the ClinVar scoring script) holds the current classification of
# every scored variant. The old table holds the classification of the same ClinVar IDs in an earlier release. Variants are
# split into those that were of uncertain significance in the earlier release and have since been classified, those that
# did not exist in the earlier release, and those that were already classified. For each group it reports the AUC of the
# pyramid score, the CNN score, their sum and the distance to the junction, overall and for variants more than 10 nt away.
import sys,csv,numpy as np
def auc(x,y):
    x=np.asarray(x,float); y=np.asarray(y,int); n1=int(y.sum()); n0=len(y)-n1
    if n1==0 or n0==0: return float('nan')
    o=np.argsort(x,kind='mergesort'); r=np.empty(len(x)); xs=x[o]; i=0
    while i<len(xs):
        j=i
        while j+1<len(xs) and xs[j+1]==xs[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0+1; i=j+1
    return (r[y==1].sum()-n1*(n1+1)/2.0)/(n1*n0)
old={}
for l in open(sys.argv[1]):
    a=l.rstrip('\n').split('\t')
    if len(a)==2: old[a[0]]=a[1]
G={}
for r in csv.DictReader(open(sys.argv[2] if len(sys.argv)>2 else 'results/cv_variants.tsv'),delimiter='\t'):
    o=old.get(r['id'])
    g='new since the old release' if o is None else ('uncertain then, classified now' if o.startswith('Uncertain_significance') else ('conflicting then, classified now' if o.startswith('Conflicting') else 'already classified'))
    try: G.setdefault(g,[]).append((int(r['label']),float(r['d_pyr']),float(r['d_cnn']),abs(float(r['rel']))))
    except ValueError: pass
print('old release IDs',len(old))
for g,v in sorted(G.items()):
    v=np.array(v)
    for name,m in (('all',np.ones(len(v),bool)),('more than 10 nt from the junction',v[:,3]>10)):
        w=v[m]; y=w[:,0]
        print('TS %-32s %-34s n %6d pathogenic %5d | pyramid %.3f cnn %.3f sum %.3f distance %.3f'%(g,name,len(w),int(y.sum()),auc(w[:,1],y),auc(w[:,2],y),auc(w[:,1]+w[:,2],y),auc(-w[:,3],y)),flush=True)
