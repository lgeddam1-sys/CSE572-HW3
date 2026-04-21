"""
Task 1: K-Means Clustering from Scratch
Three distance metrics: Euclidean, Cosine, Jaccard
"""

import numpy as np
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from scipy.spatial.distance import cdist

# ─────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────
print("Loading data...", flush=True)
data   = np.loadtxt('data.csv', delimiter=',').astype(np.float32)
labels = np.loadtxt('label.csv').astype(int)
K = len(np.unique(labels))   # 10
print(f"Data shape: {data.shape}, K={K}", flush=True)

# ─────────────────────────────────────────────
# Distance functions  (n x k matrix)
# ─────────────────────────────────────────────
def euclidean_dist(X, C):
    return cdist(X, C, metric='euclidean')

def cosine_dist(X, C):
    return cdist(X, C, metric='cosine')

def jaccard_dist(X, C):
    """Generalized Jaccard: 1 - sum(min)/sum(max), chunked for memory."""
    n, k = X.shape[0], C.shape[0]
    D    = np.empty((n, k), dtype=np.float32)
    chunk = 500
    for s in range(0, n, chunk):
        xc = X[s:s+chunk, np.newaxis, :]  # (c,1,d)
        cc = C[np.newaxis, :, :]           # (1,k,d)
        mins = np.minimum(xc, cc)
        maxs = np.maximum(xc, cc)
        D[s:s+chunk] = 1.0 - mins.sum(-1) / (maxs.sum(-1) + 1e-10)
    return D

DIST_FUNCS = {'Euclidean': euclidean_dist, 'Cosine': cosine_dist, 'Jaccard': jaccard_dist}

def compute_sse(X, C, asgn):
    return sum(float(((X[asgn==j]-C[j])**2).sum()) for j in range(len(C)) if (asgn==j).sum())

def update_centroids(X, asgn, C, k):
    return np.array([X[asgn==j].mean(0) if (asgn==j).sum()>0 else C[j] for j in range(k)])

# ─────────────────────────────────────────────
# K-Means  (combined criteria for Q1/Q2/Q3)
# ─────────────────────────────────────────────
def kmeans(X, k, dist_fn, max_iter=500, seed=42):
    rng = np.random.default_rng(seed)
    C   = X[rng.choice(len(X), k, replace=False)].copy()
    sse_hist = []
    t0 = time.time()
    for it in range(1, max_iter+1):
        asgn  = np.argmin(dist_fn(X, C), axis=1)
        sse   = compute_sse(X, C, asgn)
        sse_hist.append(sse)
        new_C = update_centroids(X, asgn, C, k)
        nc    = np.allclose(new_C, C, atol=1e-4)
        su    = len(sse_hist) > 1 and sse > sse_hist[-2]
        C     = new_C
        if nc or su: break
    return C, asgn, sse_hist, it, time.time()-t0

def cluster_accuracy(labels, asgn, k):
    pred = np.zeros_like(labels)
    for j in range(k):
        m = asgn==j
        if m.sum(): pred[m] = Counter(labels[m]).most_common(1)[0][0]
    return (pred==labels).mean()

# ─────────────────────────────────────────────
# Q1/Q2/Q3
# ─────────────────────────────────────────────
print("\n=== Running K-Means (max_iter=500) ===", flush=True)
results = {}
for name, fn in DIST_FUNCS.items():
    print(f"  {name} ...", flush=True)
    C, asgn, sse_hist, n_iter, elapsed = kmeans(data, K, fn, max_iter=500)
    acc = cluster_accuracy(labels, asgn, K)
    results[name] = dict(sse_hist=sse_hist, final_sse=sse_hist[-1],
                         accuracy=acc, n_iters=n_iter, elapsed=elapsed)
    print(f"    SSE={sse_hist[-1]:.0f}  Acc={acc:.4f}  Iters={n_iter}  Time={elapsed:.1f}s", flush=True)

names  = list(results.keys())
colors = ['#4C72B0','#DD8452','#55A868']

def bar_chart(vals, ylabel, title, fname, ylim=None):
    fig, ax = plt.subplots(figsize=(7,4))
    ax.bar(names, vals, color=colors)
    ax.set_ylabel(ylabel); ax.set_title(title)
    if ylim: ax.set_ylim(ylim)
    for i,v in enumerate(vals): ax.text(i, v*(1.02 if not ylim else 1)+0.005, f'{v:.4g}', ha='center', fontsize=9)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()

bar_chart([results[n]['final_sse'] for n in names], 'Final SSE', 'Q1: Final SSE by Distance Metric', 'q1_sse_comparison.png')
bar_chart([results[n]['accuracy']  for n in names], 'Accuracy',  'Q2: Clustering Accuracy',           'q2_accuracy_comparison.png', ylim=(0,1))

fig, axes = plt.subplots(1,2,figsize=(10,4))
for ax, vals, lbl in zip(axes, [[results[n]['n_iters'] for n in names],[results[n]['elapsed'] for n in names]], ['Iterations','Time (s)']):
    ax.bar(names, vals, color=colors); ax.set_ylabel(lbl)
    for i,v in enumerate(vals): ax.text(i, v+0.1, f'{v:.4g}', ha='center', fontsize=9)
plt.suptitle('Q3: Iterations & Time'); plt.tight_layout(); plt.savefig('q3_iter_time.png',dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8,4))
for n,c in zip(names,colors): ax.plot(results[n]['sse_hist'], label=n, color=c)
ax.set_xlabel('Iteration'); ax.set_ylabel('SSE'); ax.set_title('Q3: SSE Convergence Curves'); ax.legend()
plt.tight_layout(); plt.savefig('q3_sse_curves.png',dpi=150); plt.close()
print("Saved Q1-Q3 plots", flush=True)

# ─────────────────────────────────────────────
# Q4 – individual stopping criteria
# ─────────────────────────────────────────────
def run_stop(X, k, dist_fn, stop, max_iter=100, seed=42):
    rng = np.random.default_rng(seed)
    C   = X[rng.choice(len(X), k, replace=False)].copy()
    prev_sse = np.inf
    final_it = max_iter
    for it in range(1, max_iter+1):
        asgn  = np.argmin(dist_fn(X, C), axis=1)
        new_C = update_centroids(X, asgn, C, k)
        sse   = compute_sse(X, new_C, asgn)
        if stop == 'no_change' and np.allclose(new_C, C, atol=1e-4): C=new_C; final_it=it; break
        if stop == 'sse_up'    and sse >= prev_sse:                              final_it=it; break
        C = new_C; prev_sse = sse
    return compute_sse(X, C, np.argmin(dist_fn(X,C),axis=1)), final_it

print("\n=== Q4: Three stopping criteria ===", flush=True)
stop_keys   = ['no_change','sse_up','max_iter']
stop_labels = ['No centroid change','SSE increases','Max 100 iters']
q4 = {n:[] for n in names}
for name,fn in DIST_FUNCS.items():
    for sk in stop_keys:
        s,i = run_stop(data, K, fn, sk, max_iter=100)
        q4[name].append(s)
        print(f"  {name}/{sk}: SSE={s:.0f} ({i} iters)", flush=True)

x,w = np.arange(len(stop_labels)), 0.25
fig,ax = plt.subplots(figsize=(9,5))
for i,(n,c) in enumerate(zip(names,colors)): ax.bar(x+i*w, q4[n], w, label=n, color=c)
ax.set_xticks(x+w); ax.set_xticklabels(stop_labels)
ax.set_ylabel('Final SSE'); ax.set_title('Q4: SSE under Three Stopping Criteria'); ax.legend()
plt.tight_layout(); plt.savefig('q4_sse_stopping.png',dpi=150); plt.close()
print("Saved q4_sse_stopping.png", flush=True)

print("\n=== Summary ===")
print(f"{'Metric':<12}{'SSE':>14}{'Accuracy':>10}{'Iters':>7}{'Time(s)':>9}")
print("-"*55)
for n in names:
    r=results[n]; print(f"{n:<12}{r['final_sse']:>14.0f}{r['accuracy']:>10.4f}{r['n_iters']:>7}{r['elapsed']:>9.1f}")
print("\nDone.", flush=True)
