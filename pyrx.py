# Pyramid network with optional strand-mirror training and prediction. usage: pyrx.py <task> <levels> <options> [seed]
# levels: base | r2 | k6      options: comma list of  m (mirror: train on either orientation, average both at prediction),
# h256 (hidden width 256), or 'none'. The validation split is the fixed class-stratified 10% used for the foundation
# models, so validation probabilities of all runs are aligned. Writes results/pyrx_<levels>-<options>_<task>_s<seed>
# .json, .npy (test probabilities) and _val.npy (validation probabilities).
import sys,json,time,numpy as np,torch,torch.nn as nn
try: import P as PP
except ImportError: import cgr_features as PP
from sklearn.metrics import matthews_corrcoef
T,LV,OP=sys.argv[1],sys.argv[2],sys.argv[3]; SEED=int(sys.argv[4]) if len(sys.argv)>4 else 0; O=set(OP.split(','))
torch.set_num_threads(4); dev='cpu'; t0=time.time()
LEVS={'k6':[(6,1),(5,1),(4,4),(3,16),(3,64),(2,0)],'base':PP.LEV,'r2':[(5,1),(4,2),(4,4),(3,8),(3,16),(3,32),(3,64),(2,0)]}; lev=LEVS[LV]; H=256 if 'h256' in O else 64
def rcmap(k):
    n=4**k; idx=np.arange(n); r=np.zeros(n,np.int64)
    for j in range(k): r=r*4+(3-(idx//4**j)%4)
    u,inv=np.unique(np.minimum(idx,r),return_inverse=True); return inv,len(u)
CAN=not (T.startswith('splice') or T=='promoter_tata'); W={k:rcmap(k) for k in (2,3,4,5,6)} if CAN else None; MIR='m' in O
CP=str.maketrans('ACGTacgt','TGCAtgca'); rc=lambda s: s.translate(CP)[::-1]
S,Y=PP.read(T,'train'); St,Yt=PP.read(T,'test'); L=len(S[0]); DL=PP.dims(L,lev,W); NC=int(Y.max())+1
X=np.stack([PP.feat(q,L,lev,W) for q in S]); Xt=np.stack([PP.feat(q,L,lev,W) for q in St]); mu=X.mean(0); sd=X.std(0)+1e-6
if MIR:
    Xm=np.stack([PP.feat(rc(q),L,lev,W) for q in S]); Xtm=np.stack([PP.feat(rc(q),L,lev,W) for q in St])
    mu=(mu+Xm.mean(0))/2; sd=np.sqrt((X.var(0)+Xm.var(0))/2+((X.mean(0)-Xm.mean(0))**2)/4)+1e-6; Xm=((Xm-mu)/sd).astype(np.float32); Xtm=((Xtm-mu)/sd).astype(np.float32)
X=((X-mu)/sd).astype(np.float32); Xt=((Xt-mu)/sd).astype(np.float32)
rs0=np.random.RandomState(0); vm=np.zeros(len(Y),bool)
for c in np.unique(Y):
    ix=np.where(Y==c)[0]; vm[rs0.choice(ix,max(1,len(ix)//10),replace=False)]=True
tr=np.where(~vm)[0]; va=np.where(vm)[0]
class Pyr(nn.Module):
    def __init__(s,DL,h=64,p=0.3):
        super().__init__(); s.DL=DL
        s.br=nn.ModuleList([nn.Sequential(nn.Dropout(0.1),nn.Linear(d,h),nn.ReLU(),nn.Dropout(p)) for d in DL]); s.out=nn.Linear(h*len(DL),NC)
    def forward(s,x):
        o=[];i=0
        for d,b in zip(s.DL,s.br): o.append(b(x[:,i:i+d])); i+=d
        return s.out(torch.cat(o,1))
def prob1(m,A,bs=1024):
    m.eval(); o=[]
    with torch.no_grad():
        for i in range(0,len(A),bs): o.append(torch.softmax(m(torch.from_numpy(A[i:i+bs])),1).numpy())
    return np.concatenate(o)
def prob(m,A,Am): return (prob1(m,A)+prob1(m,Am))/2 if MIR else prob1(m,A)
torch.manual_seed(SEED); rs=np.random.RandomState(SEED); m=Pyr(DL,h=H); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-5); best=(-2,None,0); pat=0
for ep in range(40):
    m.train()
    for b in np.array_split(rs.permutation(tr),max(1,len(tr)//128)):
        xb=X[b]
        if MIR: f=rs.rand(len(b))<0.5; xb=np.where(f[:,None],Xm[b],xb)
        opt.zero_grad(); l=nn.functional.cross_entropy(m(torch.from_numpy(xb)),torch.from_numpy(Y[b])); l.backward(); opt.step()
    v=matthews_corrcoef(Y[va],prob(m,X[va],Xm[va] if MIR else None).argmax(1))
    if v>best[0]: best=(v,{k:t.clone() for k,t in m.state_dict().items()},ep); pat=0
    else:
        pat+=1
        if pat>=8: break
m.load_state_dict(best[1]); p=prob(m,Xt,Xtm if MIR else None); pv=prob(m,X[va],Xm[va] if MIR else None); mcc=matthews_corrcoef(Yt,p.argmax(1)); tag='%s-%s'%(LV,OP)
json.dump(dict(task=T,variant=tag,seed=SEED,val_mcc=float(best[0]),best_ep=best[2],test_mcc=float(mcc),canonical=CAN,dims=int(sum(DL)),sec=time.time()-t0),open('results/pyrx_%s_%s_s%d.json'%(tag,T,SEED),'w'))
np.save('results/pyrx_%s_%s_s%d.npy'%(tag,T,SEED),p.astype(np.float32)); np.save('results/pyrx_%s_%s_s%d_val.npy'%(tag,T,SEED),pv.astype(np.float32))
print('TEST-pyrx-%s %s seed %d mcc %.4f val %.4f ep %d dims %d (%.0fs)'%(tag,T,SEED,mcc,best[0],best[2],sum(DL),time.time()-t0),flush=True)
