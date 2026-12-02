# Per-position composition of the 2 classes of a task. usage: promoter_check.py <task> [<task> ...]
# For each position it computes the largest difference in nucleotide frequency between positive and negative training
# sequences, and prints the 12 positions with the largest difference, the mean difference in 10 equal segments, the GC
# content of each class in these segments, and the most frequent nucleotide of each class at the first 30 positions.
import sys,numpy as np
LUT=np.full(256,4,np.int64)
for i,c in enumerate('ACGT'): LUT[ord(c)]=i; LUT[ord(c.lower())]=i
for T in sys.argv[1:]:
    S=[];Y=[];cur=[]
    for l in open('data/nt/%s_train.fna'%T):
        l=l.strip()
        if l.startswith('>'):
            if cur: S.append(''.join(cur)); cur=[]
            Y.append(int(l.rsplit('|',1)[1]))
        elif l: cur.append(l)
    if cur: S.append(''.join(cur))
    L=len(S[0]); keep=[i for i,s in enumerate(S) if len(s)==L]; A=np.stack([LUT[np.frombuffer(S[i].encode(),np.uint8)] for i in keep]); Y=np.array(Y)[keep]
    F=[np.stack([(A[Y==y]==b).mean(0) for b in range(4)],1) for y in (0,1)]; D=np.abs(F[1]-F[0]).max(1); o=np.argsort(D)[::-1][:12]
    print('CHECK',T,'L',L,'n',len(Y),'pos',int(Y.sum()))
    print('  top positions (position:difference:nucleotide+ in positives)',' '.join('%d:%.2f:%s'%(p,D[p],'ACGT'[int(np.abs(F[1][p]-F[0][p]).argmax())]+('+' if (F[1][p]-F[0][p])[int(np.abs(F[1][p]-F[0][p]).argmax())]>0 else '-')) for p in o))
    seg=np.array_split(np.arange(L),10)
    print('  mean difference by tenth',' '.join('%.3f'%D[s].mean() for s in seg))
    print('  GC by tenth, positives  ',' '.join('%.3f'%(F[1][s][:,1]+F[1][s][:,2]).mean() for s in seg))
    print('  GC by tenth, negatives  ',' '.join('%.3f'%(F[0][s][:,1]+F[0][s][:,2]).mean() for s in seg))
    print('  first 30, positives',''.join('ACGT'[int(x)] for x in F[1][:30].argmax(1)),'max freq %.2f'%F[1][:30].max())
    print('  first 30, negatives',''.join('ACGT'[int(x)] for x in F[0][:30].argmax(1)),'max freq %.2f'%F[0][:30].max())
    print('  N per sequence: positives %.2f negatives %.2f; duplicate sequences %d'%((A[Y==1]==4).sum(1).mean(),(A[Y==0]==4).sum(1).mean(),len(S)-len(set(S))),flush=True)
