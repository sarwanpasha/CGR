# Joint fine-tuning of a foundation model with the position-pyramid features as a second input.
# usage: fm_joint.py <model> <task> [seed] [epochs] [limit]     model: dnabert2 | ntv2_250
# The mean-pooled embedding of the foundation model is concatenated with a 256-unit projection of the standardized
# pyramid features and classified by one linear layer; the whole network is trained end to end (lr 3e-5 for the
# foundation model, 1e-3 for the projection and the classifier), with the split, schedule, epochs and model selection of
# fm_finetune.py. Writes results/fmjoint_<model>_<task>_s<seed>.{json,npy}.
import sys,os,time,json,math,numpy as np
import torch,torch.nn as nn
from transformers import AutoTokenizer,AutoModel,AutoModelForMaskedLM
from sklearn.metrics import matthews_corrcoef,accuracy_score,f1_score
try: import P as PP
except ImportError: import cgr_features as PP
M,T=sys.argv[1],sys.argv[2]; SEED=int(sys.argv[3]) if len(sys.argv)>3 else 0; EP=int(sys.argv[4]) if len(sys.argv)>4 else 3; LIM=int(sys.argv[5]) if len(sys.argv)>5 else 0
NAME={'dnabert2':'zhihan1996/DNABERT-2-117M','ntv2_250':'InstaDeepAI/nucleotide-transformer-v2-250m-multi-species'}[M]
torch.manual_seed(SEED); np.random.seed(SEED); dev=torch.device('cuda'); t0=time.time()
S,Y=PP.read(T,'train'); St,Yt=PP.read(T,'test')
if LIM: a=max(1,len(S)//LIM); b=max(1,len(St)//LIM); S,Y,St,Yt=S[::a][:LIM],Y[::a][:LIM],St[::b][:LIM],Yt[::b][:LIM]
C=int(Y.max())+1; L0=len(S[0])
X=np.stack([PP.feat(q,L0) for q in S]).astype(np.float32); Xt=np.stack([PP.feat(q,L0) for q in St]).astype(np.float32)
mu=X.mean(0); sd=X.std(0)+1e-6; X=(X-mu)/sd; Xt=(Xt-mu)/sd; D=X.shape[1]
rs=np.random.RandomState(0); va=np.zeros(len(Y),bool)
for c in np.unique(Y):
    ix=np.where(Y==c)[0]; va[rs.choice(ix,max(1,len(ix)//10),replace=False)]=True
tri=np.where(~va)[0]; vai=np.where(va)[0]
tok=AutoTokenizer.from_pretrained(NAME,trust_remote_code=True)
class Joint(nn.Module):
    def __init__(s):
        super().__init__(); s.fm=(AutoModelForMaskedLM if M.startswith('ntv2') else AutoModel).from_pretrained(NAME,trust_remote_code=True); H=s.fm.config.hidden_size
        s.proj=nn.Sequential(nn.Linear(D,256),nn.ReLU(),nn.Dropout(0.3)); s.drop=nn.Dropout(0.1); s.out=nn.Linear(H+256,C)
    def forward(s,ids,am,x):
        o=s.fm(input_ids=ids,attention_mask=am,**({'output_hidden_states':True} if M.startswith('ntv2') else {})); h=o.hidden_states[-1] if M.startswith('ntv2') else (o[0] if isinstance(o,(tuple,list)) else o.last_hidden_state)
        m=am.unsqueeze(-1).to(h.dtype); e=(h*m).sum(1)/m.sum(1).clamp(min=1)
        return s.out(torch.cat([s.drop(e),s.proj(x)],1))
model=Joint().to(dev); npar=sum(p.numel() for p in model.parameters()); print('loaded %s %.1fM params, L=%d, train %d, pyramid features %d'%(NAME,npar/1e6,L0,len(tri),D),flush=True)
BS=32 if L0<=400 else 16
if M=='ntv2_250': BS//=2
def batch(Q,F,ix):
    t=tok([Q[i] for i in ix],return_tensors='pt',padding=True,truncation=True,max_length=1024)
    return t['input_ids'].to(dev),t['attention_mask'].to(dev),torch.from_numpy(F[ix]).to(dev)
def predict(Q,F,ixs):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(ixs),2*BS): out.append(model(*batch(Q,F,ixs[i:i+2*BS])).softmax(-1).cpu().numpy())
    return np.concatenate(out)
opt=torch.optim.AdamW([{'params':model.fm.parameters(),'lr':3e-5},{'params':list(model.proj.parameters())+list(model.out.parameters()),'lr':1e-3}],weight_decay=0.01)
steps=EP*math.ceil(len(tri)/BS); warm=max(1,int(0.06*steps))
sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s: min((s+1)/warm,max(0.0,(steps-s)/max(1,steps-warm))))
lf=nn.CrossEntropyLoss(); best=-2; bst=None
for ep in range(EP):
    model.train(); pm=np.random.permutation(tri); tot=0.
    for i in range(0,len(pm),BS):
        ix=np.sort(pm[i:i+BS]); ids,am,x=batch(S,X,ix); y=torch.tensor(Y[ix]).to(dev)
        opt.zero_grad(); l=lf(model(ids,am,x),y); l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sch.step(); tot+=l.item()*len(ix)
    pv=predict(S,X,vai).argmax(1); v=matthews_corrcoef(Y[vai],pv)
    print('ep %d loss %.4f val mcc %.4f %ds'%(ep,tot/len(tri),v,time.time()-t0),flush=True)
    if v>best: best=v; bst={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
model.load_state_dict(bst); pp=predict(St,Xt,np.arange(len(St))); p=pp.argmax(1)
r={'model':M,'task':T,'seed':SEED,'params_M':npar/1e6,'val_mcc':float(best),'acc':float(accuracy_score(Yt,p)),'f1':float(f1_score(Yt,p,average='macro')),'mcc':float(matthews_corrcoef(Yt,p)),'seconds':round(time.time()-t0)}
os.makedirs('results',exist_ok=True)
if not LIM: json.dump(r,open('results/fmjoint_%s_%s_s%d.json'%(M,T,SEED),'w')); np.save('results/fmjoint_%s_%s_s%d.npy'%(M,T,SEED),pp.astype(np.float32))
print('TEST-fmjoint-%s %s seed %d acc %.4f mcc %.4f (%ds)'%(M,T,SEED,r['acc'],r['mcc'],time.time()-t0),flush=True)
