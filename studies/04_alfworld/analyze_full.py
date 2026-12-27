import json, sys, collections, numpy as np
from scipy.stats import beta
d = sys.argv[1]
R = [json.loads(l) for l in open(f'{d}/eval_test.jsonl')]
M = ['continue','free','periodic','threshold','greedy','fqi','bso']
# task-level means over seeds
T = collections.defaultdict(lambda: collections.defaultdict(list))
grp = {}
for r in R:
    T[r['method']][r['game']].append(r); grp[r['game']] = r['group']
games = sorted(grp)
groups = sorted(set(grp.values()))
gidx = {g: [x for x in games if grp[x] == g] for g in groups}
def arr(m, key): return np.array([np.mean([r[key] for r in T[m][g]]) for g in games])
pos = {g:i for i,g in enumerate(games)}
rng = np.random.default_rng(0); NB = 10000
boot = [np.concatenate([[pos[x] for x in gidx[groups[j]]] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(NB)]
def ci(v):
    bs = np.array([v[b].mean() for b in boot]); return v.mean(), *np.percentile(bs, [2.5, 97.5]), bs
out = {}
print(f"tasks={len(games)} groups={len(groups)} seeds=3")
for m in M:
    s = ci(arr(m,'success')); out[m] = s
    print(f"{m:10s} succ {100*s[0]:.1f} [{100*s[1]:.1f},{100*s[2]:.1f}]  C {arr(m,'C').mean():.2f}  stop {100*arr(m,'stopped').mean():.1f}  helper {arr(m,'helper_calls').mean():.2f}  steps {arr(m,'env_steps').mean():.1f}")
print("paired BSO - X (pp), two-sided bootstrap p, Holm over continue/threshold/greedy/fqi")
ps = {}
for x in ['continue','threshold','greedy','fqi','periodic','free']:
    dv = arr('bso','success') - arr(x,'success')
    bs = np.array([dv[b].mean() for b in boot])
    p = min(1, 2*min((bs<=0).mean(), (bs>=0).mean()))
    ps[x] = (100*dv.mean(), 100*np.percentile(bs,2.5), 100*np.percentile(bs,97.5), p)
conf = ['continue','threshold','greedy','fqi']
order = sorted(conf, key=lambda x: ps[x][3]); holm = {}; run = 0
for i,x in enumerate(order):
    run = max(run, min(1,(len(conf)-i)*ps[x][3])); holm[x] = run
for x,v in ps.items():
    print(f"  vs {x:9s} {v[0]:+.1f} [{v[1]:+.1f},{v[2]:+.1f}] p={v[3]:.4f}" + (f" holm={holm[x]:.4f}" if x in holm else " (descriptive)"))
# FQI vs greedy too
dv = arr('fqi','success')-arr('greedy','success'); bs=np.array([dv[b].mean() for b in boot])
print(f"  fqi-greedy {100*dv.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f},{100*np.percentile(bs,97.5):+.1f}]")
# by task type
tt = lambda g: grp[g].split('-')[0]
types = sorted(set(map(tt, games)))
print("by task type (success %):", "n", *M)
for t in types:
    gs = [g for g in games if tt(g)==t]
    print(f"  {t:28s} {len(gs):3d}", *[f"{100*np.mean([np.mean([r['success'] for r in T[m][g]]) for g in gs]):5.1f}" for m in M])
# success among non-stopped episodes, and stop timing
for m in ['free','greedy','fqi','bso']:
    rs = [r for r in R if r['method']==m]
    ns = [r for r in rs if not r['stopped']]
    print(f"  {m}: succ|not stopped {100*np.mean([r['success'] for r in ns]):.1f} (n={len(ns)}); mean env steps at stop {np.mean([r['env_steps'] for r in rs if r['stopped']] or [0]):.1f}")
# continue-only success on games where bso stopped
st = [(r['game'],r['seed']) for r in R if r['method']=='bso' and r['stopped']]
cont = {(r['game'],r['seed']):r['success'] for r in R if r['method']=='continue'}
print(f"  continue-only success on (game,seed) where bso stopped: {100*np.mean([cont[k] for k in st]):.1f}% (n={len(st)})")
# calib
C = [json.loads(l) for l in open(f'{d}/eval_calib.jsonl')]
print("calib (n, k succ, CP 95% interval, stop, C)")
for m in ['greedy','fqi','bso']:
    rs=[r for r in C if r['method']==m]; n=len(rs); k=int(sum(r['success'] for r in rs))
    lo = beta.ppf(0.025,k,n-k+1) if k>0 else 0; hi = beta.ppf(0.975,k+1,n-k) if k<n else 1
    print(f"  {m} n={n} k={k} {100*k/n:.1f} [{100*lo:.1f},{100*hi:.1f}] stop {100*np.mean([r['stopped'] for r in rs]):.1f} C {np.mean([r['C'] for r in rs]):.2f}")
# training data stats
D=[json.loads(l) for l in open(f'{d}/train.jsonl')]
print("train transitions", len(D), "branch rows", sum(r['branch']>0 for r in D), "actions", collections.Counter(r['a'] for r in D))
print("behaviour-episode win rate", np.mean([r['won'] for r in D if r['branch']==0 and r['terminal']]))
