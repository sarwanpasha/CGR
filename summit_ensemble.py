# Pyramid ensemble and CNN branch against fine-tuned foundation models on the summit-centred windows.
# Columns: networks, CNN runs, ensemble, ensemble+CNN, then for each foundation model its MCC and the MCC of the average.
import glob,numpy as np,P as PP
from sklearn.metrics import matthews_corrcoef as M
def L(v,T): return [np.load(f) for x in v for f in sorted(glob.glob('results/pyr2_%s_%s_s*.npy'%(x,T)))]
V=['base','r2','k6','k6w_lr3']; S={}
for T in [l.strip() for l in open('tasks_enc.txt') if l.startswith('enc_H')]:
    y=PP.read(T,'test')[1]; p=L(V,T); c=L(['cnn'],T)
    pe=np.mean(p,0); pc=(pe+np.mean(c,0))/2; r=[len(p),len(c),M(y,pe.argmax(1)),M(y,pc.argmax(1))]
    for m in ['dnabert2','ntv2_250']:
        f=np.load('results/fmft_%s_%s_s0.npy'%(m,T)); r+=[M(y,f.argmax(1)),M(y,((pc+f)/2).argmax(1))]
    S[T]=r; print(T[4:],' '.join('%.3f'%x if x<1 else '%d'%x for x in r))
print('mean',' '.join('%.3f'%x for x in np.mean(list(S.values()),0)[2:]))
