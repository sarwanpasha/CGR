# Genome-wide screen for fixed-spacing motif pairs and helical phasing around bound factor motifs.
# usage: pair_grammar.py scan <task> ... | digest [min z=6] [min count=40]
# scan: for each task (data/nt/<task>_{train,test}.fna, bound windows label 1, matched negatives label 0) the factor's own
# JASPAR matrix defines the anchor: bound windows whose best match reaches the 95th percentile of the negatives and lies
# within 150 nt of the summit. The 161 nt around each anchor are oriented along the anchor strand and scanned with every
# JASPAR matrix on both strands (threshold: 99.8th percentile of position scores in random segments of the negatives).
# For every partner matrix and relative strand it stores the histogram of partner offsets, the sharpest offset (spike),
# its count against the median count of the other non-overlapping offsets, the information content of the flanks of the
# windows that carry the spike (high values mean copies of one repeat family) and the 10 to 11 nt periodicity of the
# offsets. digest keeps pairs whose spike has the same offset and strand in two cell lines.
import sys,os,json,glob,numpy as np
import sigma_ctrl as S
W=80
def enc_scores(X,Wm):
    m=len(Wm); n,L=X.shape; s=np.zeros((n,L-m+1))
    for j in range(m): s+=Wm[j][X[:,j:L-m+1+j]]
    return s
def scan(task):
    try: return scan1(task)
    except Exception as e: print('PAIR',task,'failed',repr(e),flush=True)
def scan1(task):
    M=S.meme('data/jaspar.meme'); name=task.split('_',1)[1].upper()
    if name not in M: return
    LO={}
    for k,v in M.items():
        P=(v+0.01)/(v+0.01).sum(1,keepdims=True); LO[k]=np.hstack([np.log2(P/0.25),np.full((len(P),1),-10.0)])
    X,Y=S.read(task); n,L=X.shape; A=LO[name]; m=len(A); Ar=np.hstack([A[::-1,:4][:,::-1],A[::-1,4:]])
    b=np.empty(n); pos=np.empty(n,int); st=np.empty(n,int)
    for a in range(0,n,2000):
        sf=enc_scores(X[a:a+2000],A); sr=enc_scores(X[a:a+2000],Ar); kf=sf.argmax(1); kr=sr.argmax(1); r=np.arange(len(sf)); fw=sf[r,kf]>=sr[r,kr]
        b[a:a+2000]=np.where(fw,sf[r,kf],sr[r,kr]); pos[a:a+2000]=np.where(fw,kf,kr)+m//2; st[a:a+2000]=np.where(fw,1,-1)
    thr=np.percentile(b[Y==0],95); hit=np.where((Y==1)&(b>=thr)&(np.abs(pos-L//2)<=150))[0]
    if len(hit)<300: print('PAIR',task,'few anchors',len(hit),flush=True); return
    comp=np.array([3,2,1,0,4],np.int8); R=np.empty((len(hit),2*W+1),np.int8)
    for q,i in enumerate(hit):
        seg=X[i,pos[i]-W:pos[i]+W+1]; R[q]=seg if st[i]>0 else comp[seg[::-1]]
    rng=np.random.RandomState(0); neg=np.where(Y==0)[0]; neg=neg[rng.permutation(len(neg))[:2000]]; B=np.empty((len(neg),2*W+1),np.int8)
    for q,i in enumerate(neg):
        a=rng.randint(0,L-2*W-1); seg=X[i,a:a+2*W+1]; B[q]=seg if rng.rand()<0.5 else comp[seg[::-1]]
    out={}; names=sorted(LO); HH=np.zeros((len(names),2,2*W+1),np.int32); off=np.arange(-W,W+1)
    for ni,k in enumerate(names):
        Wf=LO[k]; mk=len(Wf); Wr=np.hstack([Wf[::-1,:4][:,::-1],Wf[::-1,4:]]); c0=mk//2
        t=np.percentile(np.concatenate([enc_scores(B,Wf).ravel(),enc_scores(B,Wr).ravel()]),99.8)
        for si,Wm in enumerate((Wf,Wr)):
            hitm=enc_scores(R,Wm)>=t; cnt=hitm.sum(0); HH[ni,si,c0:c0+len(cnt)]=cnt
            ok=np.zeros(2*W+1,bool); ok[c0:c0+len(cnt)]=True; non=ok&(np.abs(off)>=(m+mk)/2.0-1)
            if non.sum()<40: continue
            c=HH[ni,si].astype(float); med=np.median(c[non]); j=np.where(non)[0][c[non].argmax()]; z=(c[j]-med)/np.sqrt(med+1.0)
            cc=c[non]-np.convolve(c[non],np.ones(21)/21,'same'); xs=off[non]; pw=lambda p:abs((cc*np.exp(-2j*np.pi*xs/p)).sum())**2
            hel=max(pw(10.0),pw(10.5),pw(11.0)); oth=np.mean([pw(p) for p in (6,7,8,13,14,16,18,20)])
            rec={'z':float(z),'off':int(off[j]),'count':int(c[j]),'median':float(med),'len':mk,'helix':float(hel/max(oth,1e-9)),'total':int(c[non].sum())}
            if z>=5 and c[j]>=30:
                rows=R[hitm[:,j-c0]]; keep=np.ones(2*W+1,bool); keep[W-m//2-2:W+m//2+3]=False; keep[max(j-mk//2-2,0):j+mk//2+3]=False
                f=np.array([(rows[:,keep]==x).mean(0) for x in range(4)])+1e-9; rec['flank_ic']=float((2+(f*np.log2(f)).sum(0)).mean())
            out['%s|%d'%(k,si)]=rec
    json.dump({'task':task,'anchor_len':m,'n':int(len(hit)),'pairs':out},open('results/pair_%s.json'%task,'w'))
    np.savez_compressed('results/pair_%s.npz'%task,H=HH,names=np.array(names))
    top=sorted(((v['z'],k,v) for k,v in out.items() if 'flank_ic' in v and v['flank_ic']<=0.25),reverse=True)[:5]
    print('PAIR %s anchors %d | %s'%(task,len(hit),' ; '.join('%s off %d z %.1f n %d ic %.2f'%(k,v['off'],z,v['count'],v['flank_ic']) for z,k,v in top)),flush=True)
def digest(minz,minc):
    D={}
    for f in glob.glob('results/pair_*.json'):
        r=json.load(open(f)); p,n=r['task'].split('_',1); D.setdefault(p,{})[n.upper()]=r
    P=sorted(D); print('prefixes',{p:len(D[p]) for p in P})
    rows=[]; hel=[]
    for n in sorted(set(D[P[0]])&set(D[P[1]])):
        a,b=D[P[0]][n]['pairs'],D[P[1]][n]['pairs']
        for k in set(a)&set(b):
            x,y=a[k],b[k]
            if x['z']>=minz and y['z']>=minz and x['count']>=minc and y['count']>=minc and abs(x['off']-y['off'])<=1 and x.get('flank_ic',9)<=0.25 and y.get('flank_ic',9)<=0.25:
                rows.append((min(x['z'],y['z']),n,k,x,y))
            if x['helix']>=8 and y['helix']>=8 and x['total']>=300 and y['total']>=300: hel.append((min(x['helix'],y['helix']),n,k,x,y))
    print('replicated fixed-spacing pairs',len(rows),'anchors',len(set(r[1] for r in rows)))
    for z,n,k,x,y in sorted(rows,key=lambda r:(r[1],-r[0])):
        print('SPACE anchor %-8s partner %-22s strand %s offset %4d/%4d | %s z %.1f n %d of median %.0f ic %.2f | %s z %.1f n %d of median %.0f ic %.2f'%(n,k.split('|')[0],'same' if k.endswith('0') else 'opposite',x['off'],y['off'],P[0],x['z'],x['count'],x['median'],x['flank_ic'],P[1],y['z'],y['count'],y['median'],y['flank_ic']))
    print('replicated helical phasing',len(hel))
    for h,n,k,x,y in sorted(hel,reverse=True)[:60]:
        print('HELIX anchor %-8s partner %-22s strand %s | power ratio %.1f and %.1f | partner sites %d and %d'%(n,k.split('|')[0],'same' if k.endswith('0') else 'opposite',x['helix'],y['helix'],x['total'],y['total']))
if __name__=='__main__':
    if sys.argv[1]=='scan':
        from multiprocessing import Pool
        Pool(min(int(os.environ.get('NPROC','28')),len(sys.argv)-2)).map(scan,sys.argv[2:],chunksize=1)
    else: digest(float(sys.argv[2]) if len(sys.argv)>2 else 6.0,int(sys.argv[3]) if len(sys.argv)>3 else 40)
