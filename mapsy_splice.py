# MaPSy test set of CAGI5 (Soemedi et al. 2017) scored with the pyramid splice-site models. usage: mapsy_splice.py [seeds=3]
# The data are distributed by CAGI to registered users and are not part of this repository. Expects the answer file in
# data/mapsy and the hg19 chromosomes in data/vex (vexseq_splice.py downloads them). Each mutation is placed in the
# genome by locating its wild-type construct next to the annotated exon, on either strand (the construct omits the middle
# of long exons, so its 2 parts are located separately); mutations whose construct is not found, whose reference allele differs, or whose exon boundaries lack AG and GT are dropped. The scoring is
# that of vexseq_splice.py. Writes results/mapsy_scores.tsv and data/mapsy/mapsy_labels.tsv for mapsy_specialized.py
# and mapsy_report.py.
import sys, os, gzip, json, time, collections, urllib.request, numpy as np, cgr_features as PP
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 3; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; t0 = time.time()
COMP = str.maketrans('ACGTN', 'TGCAN')
def rc(s): return s.translate(COMP)[::-1]
def log(*a): print('[%5.0fs]' % (time.time() - t0), *a, flush=True)
def get(u, p):
    if not os.path.exists(p): open(p, 'wb').write(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'python'}), timeout=900).read())
    return p
os.makedirs('data/mapsy', exist_ok=True)
R = [l.rstrip('\n').rstrip('\r').split('\t') for l in open('data/mapsy/MaPsyCAGI_entire_file_test_set_answers.txt') if l.strip()]
G = {}
for c in sorted(set(r[4].split(':')[0] for r in R[1:])):
    G[c] = ''.join(l.strip() for l in gzip.open('data/vex/%s.fa.gz' % c, 'rt') if l[0] != '>').upper()
log('hg19 chromosomes', len(G))
if not (os.path.exists('data/mapsy/hg19_mapsy.fa') and os.path.getsize('data/mapsy/hg19_mapsy.fa') > sum(len(v) for v in G.values())): open('data/mapsy/hg19_mapsy.fa', 'w').write(''.join('>%s\n%s\n' % (c, G[c]) for c in G))
def fl(x):
    # allelic ratios can be infinite when one read count is zero; they are clipped to 10 in absolute value
    try: v = float(x)
    except Exception: return float('nan')
    return max(-10.0, min(10.0, v))
def canon(c, sd, s1, e1):
    g = G[c]
    return (g[s1 - 3:s1 - 1] == 'AG' and g[e1:e1 + 2] == 'GT') if sd == '+' else (g[e1:e1 + 2] == 'CT' and g[s1 - 3:s1 - 1] == 'AC')
V = []; why = collections.Counter(); lab = open('data/mapsy/mapsy_labels.tsv', 'w'); lab.write('id\tvivo\tvitro\tesm\n')
for r in R[1:]:
    c = r[4].split(':')[0]; s1 = int(r[4].split(':')[1]); e1 = int(r[5].split(':')[1]); w = r[2].upper(); m = r[3].upper(); g = G[c]
    d = [i for i in range(min(len(w), len(m))) if w[i] != m[i]]
    if len(w) != len(m) or len(d) != 1: why['not one substitution'] += 1; continue
    i = d[0]; lo = max(0, s1 - 400); hi = min(len(g), e1 + 400); hit = None
    # The construct has primers at both ends, and for exons that do not fit, the middle of the exon is left out, so
    # the part before and the part after the gap are located separately and each is extended base by base.
    for sd in '+-':
        Tr = g[lo:hi] if sd == '+' else rc(g[lo:hi]); blocks = []
        for a0, b0 in ((25, 65), (140, 175), (70, 100), (110, 140)):
            k = Tr.find(w[a0:b0])
            if k < 0 or Tr.find(w[a0:b0], k + 1) >= 0: continue
            off = k - a0; x = a0
            while x > 0 and 0 <= off + x - 1 and Tr[off + x - 1] == w[x - 1]: x -= 1
            y = b0
            while y < len(w) and off + y < len(Tr) and Tr[off + y] == w[y]: y += 1
            blocks.append((x, y, off))
        use = [bl for bl in blocks if bl[0] <= i < bl[1]]
        if use and len(set(bl[2] for bl in use)) == 1: hit = (sd, use[0][2]); break
    if hit is None: why['construct not found near the exon'] += 1; continue
    sd, off = hit; t = off + i
    pos = lo + t + 1 if sd == '+' else hi - t
    ref = w[i] if sd == '+' else w[i].translate(COMP); alt = m[i] if sd == '+' else m[i].translate(COMP)
    if not (0 < pos <= len(g)) or g[pos - 1] != ref: why['reference allele differs'] += 1; continue
    cand = [(s1 + da, e1 + de) for da in (0, -1, 1) for de in (0, -1, 1) if canon(c, sd, s1 + da, e1 + de)]
    if not cand: why['no AG and GT at the exon boundaries'] += 1; continue
    x = dict(id=r[1], chrom=c, pos=pos, ref=ref, alt=alt, strand=sd, s1=cand[0][0], e1=cand[0][1], dpsi=10.0 * fl(r[14]))
    V.append(x); lab.write('%s\t%s\t%s\t%s\n' % (r[1], fl(r[14]), fl(r[15]), r[16].strip()))
lab.close()
log('kept', len(V), 'of', len(R) - 1, 'strands', dict(collections.Counter(r['strand'] for r in V)), 'dropped', dict(why))
log('inside the exon', sum(r['s1'] <= r['pos'] <= r['e1'] for r in V), 'splicing mutations', sum(1 for r in R[1:] if r[16].strip() == '1'))
class Pyr(nn.Module):
    def __init__(s, DL, h=64, p=0.3):
        super().__init__(); s.DL = DL
        s.br = nn.ModuleList([nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.ReLU(), nn.Dropout(p)) for d in DL]); s.out = nn.Linear(h * len(DL), 1)
    def forward(s, x):
        o = []; i = 0
        for d, b in zip(s.DL, s.br): o.append(b(x[:, i:i + d])); i += d
        return s.out(torch.cat(o, 1)).squeeze(1)
def pred(m, X, bs=512):
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(X), bs): o.append(m(torch.tensor(X[i:i + bs]).to(dev)).cpu().numpy())
    return np.concatenate(o)
def train(mk, X, Y, seed, ep=20, bs=128, lr=1e-3):
    torch.manual_seed(seed); rs = np.random.RandomState(seed); idx = rs.permutation(len(Y)); nv = len(Y) // 10; va, tr = idx[:nv], idx[nv:]
    m = mk().to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5); Yf = Y.astype(np.float32); bst = (-1, None)
    for e in range(ep):
        m.train()
        for b in np.array_split(rs.permutation(tr), max(1, len(tr) // bs)):
            opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(m(torch.tensor(X[b]).to(dev)), torch.tensor(Yf[b]).to(dev)).backward(); opt.step()
        a = roc_auc_score(Y[va], pred(m, X[va]))
        if a > bst[0]: bst = (a, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(bst[1]); return m, bst[0]
from maxentpy import maxent
try: m5, m3 = maxent.load_matrix5(), maxent.load_matrix3(); f5 = lambda q: maxent.score5(q, matrix=m5); f3 = lambda q: maxent.score3(q, matrix=m3)
except Exception: f5, f3 = maxent.score5, maxent.score3
for r in V: r['pyr'] = -1e9; r['mes'] = 0.0; r['motif'] = False; r['dist'] = 999
for ty, T, dn in (('D', 'splice_sites_donors', 'GT'), ('A', 'splice_sites_acceptors', 'AG')):
    S, Y = PP.read(T, 'train'); L = len(S[0]); fr = {c: np.mean([s[L // 2 - 20:L // 2 + 20].count(dn) > 0 for s, y in zip(S, Y) if y == c]) for c in set(Y.tolist())}
    pc = max(fr, key=fr.get); Y = (Y == pc).astype(int); pos = [s for s, y in zip(S, Y) if y == 1]
    off = max(range(L // 2 - 20, L // 2 + 20), key=lambda i: sum(s[i:i + 2] == dn for s in pos)); anc = off if ty == 'D' else off + 2
    X = np.stack([PP.feat(q, L) for q in S]); mu = X.mean(0); sd = X.std(0) + 1e-6; X = (X - mu) / sd; DL = PP.dims(L); M = []
    for s_ in range(NS):
        m, a = train(lambda: Pyr(DL), X, Y, s_); M.append(m); log(ty, 'seed', s_, 'validation AUC', round(a, 4))
    del X; I = []; Wr = []; Wa = []
    for i, r in enumerate(V):
        c = r['chrom']; an = (r['e1'] + 1 if r['strand'] == '+' else r['s1'] - 1) if ty == 'D' else (r['s1'] if r['strand'] == '+' else r['e1'])
        if r['strand'] == '+': a0 = an - anc; w = G[c][a0 - 1:a0 - 1 + L]; j = r['pos'] - a0; al = r['alt']
        else: e0 = an + anc; a0 = e0 - L + 1; w = rc(G[c][a0 - 1:e0]); j = e0 - r['pos']; al = r['alt'].translate(COMP)
        if len(w) != L or not (0 <= j < L) or w[off:off + 2] != dn: continue
        wa = w[:j] + al + w[j + 1:]; I.append(i); Wr.append(w); Wa.append(wa); rel = j - anc; lo, hi, f = (anc - 3, anc + 6, f5) if ty == 'D' else (anc - 20, anc + 3, f3)
        if lo <= j < hi and 'N' not in w[lo:hi]: r['mes'] = max(r['mes'], f(w[lo:hi]) - f(wa[lo:hi])); r['motif'] = True
        r['dist'] = min(r['dist'], abs(rel))
    F = (np.stack([PP.feat(q, L) for q in Wr]) - mu) / sd; FA = (np.stack([PP.feat(q, L) for q in Wa]) - mu) / sd; d = np.mean([pred(m, F.astype(np.float32)) - pred(m, FA.astype(np.float32)) for m in M], 0)
    for i, x in zip(I, d): V[i]['pyr'] = max(V[i]['pyr'], float(x))
    log(ty, 'variants scored', len(I))
V = [r for r in V if r['pyr'] > -1e8]; K = ('id', 'chrom', 'pos', 'ref', 'alt', 'strand', 's1', 'e1', 'dpsi', 'pyr', 'mes', 'motif', 'dist')
open('results/mapsy_scores.tsv', 'w').write('\t'.join(K) + '\n' + ''.join('\t'.join(str(r[k]) for k in K) + '\n' for r in V))
from scipy.stats import spearmanr
y = np.array([r['dpsi'] for r in V]); lab = (y <= -10).astype(int)
for k in ('pyr', 'mes'):
    q = np.array([r[k] for r in V]); log('VX', k, 'n', len(V), 'loss<=-10:', int(lab.sum()), 'spearman with -dPSI %.3f' % spearmanr(q, -y)[0], 'AUC %.3f' % roc_auc_score(lab, q))
log('VX_DONE')
