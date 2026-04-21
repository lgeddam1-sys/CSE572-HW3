"""
Task 2: Recommender Systems – MovieLens Dataset
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')

from surprise import Dataset, Reader, SVD, KNNBasic
from surprise.model_selection import cross_validate, KFold
from surprise import accuracy as sacc

# ─────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────
print("Loading ratings_small.csv ...", flush=True)
df = pd.read_csv('ratings_small.csv')
print(f"Shape: {df.shape}, columns: {df.columns.tolist()}", flush=True)

reader  = Reader(rating_scale=(df['rating'].min(), df['rating'].max()))
dataset = Dataset.load_from_df(df[['userId','movieId','rating']], reader)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
FOLDS = KFold(n_splits=5, random_state=42, shuffle=True)

def cv_scores(algo_factory):
    maes, rmses = [], []
    for trainset, testset in FOLDS.split(dataset):
        algo = algo_factory()
        algo.fit(trainset)
        preds = algo.test(testset)
        maes.append(sacc.mae(preds, verbose=False))
        rmses.append(sacc.rmse(preds, verbose=False))
    return np.mean(maes), np.mean(rmses)

def user_cf(sim_name='cosine', k=40):
    return KNNBasic(k=k, sim_options={'name':sim_name,'user_based':True})

def item_cf(sim_name='cosine', k=40):
    return KNNBasic(k=k, sim_options={'name':sim_name,'user_based':False})

def pmf():
    return SVD(n_factors=20, n_epochs=20, biased=False, random_state=42)

# ─────────────────────────────────────────────
# c/d – PMF vs UserCF vs ItemCF  (5-fold CV)
# ─────────────────────────────────────────────
print("\n=== 2c/d: 5-fold CV for PMF, UserCF, ItemCF ===", flush=True)
models = {
    'PMF':    pmf,
    'UserCF': lambda: user_cf('cosine', 40),
    'ItemCF': lambda: item_cf('cosine', 40),
}
cd_results = {}
for name, factory in models.items():
    print(f"  {name} ...", flush=True)
    mae, rmse = cv_scores(factory)
    cd_results[name] = {'MAE': mae, 'RMSE': rmse}
    print(f"    MAE={mae:.4f}  RMSE={rmse:.4f}", flush=True)

model_names = list(cd_results.keys())
fig, axes = plt.subplots(1,2,figsize=(10,4))
colors = ['#4C72B0','#DD8452','#55A868']
for ax, metric in zip(axes, ['MAE','RMSE']):
    vals = [cd_results[n][metric] for n in model_names]
    ax.bar(model_names, vals, color=colors)
    ax.set_ylabel(metric); ax.set_title(f'2c/d: {metric} by Model')
    ax.set_ylim(0, max(vals)*1.2)
    for i,v in enumerate(vals): ax.text(i, v+0.002, f'{v:.4f}', ha='center', fontsize=9)
plt.suptitle('Average MAE and RMSE (5-fold CV)')
plt.tight_layout(); plt.savefig('task2_cd_comparison.png', dpi=150); plt.close()
print("Saved task2_cd_comparison.png", flush=True)

# ─────────────────────────────────────────────
# e – Similarity metric impact (cosine, MSD, pearson)
# ─────────────────────────────────────────────
print("\n=== 2e: Similarity metric impact ===", flush=True)
sim_metrics = ['cosine','msd','pearson']
e_results = {'UserCF':{'MAE':[],'RMSE':[]}, 'ItemCF':{'MAE':[],'RMSE':[]}}

for sim in sim_metrics:
    print(f"  sim={sim}", flush=True)
    mae_u, rmse_u = cv_scores(lambda s=sim: user_cf(s, 40))
    mae_i, rmse_i = cv_scores(lambda s=sim: item_cf(s, 40))
    e_results['UserCF']['MAE'].append(mae_u);  e_results['UserCF']['RMSE'].append(rmse_u)
    e_results['ItemCF']['MAE'].append(mae_i);  e_results['ItemCF']['RMSE'].append(rmse_i)
    print(f"    UserCF MAE={mae_u:.4f} RMSE={rmse_u:.4f} | ItemCF MAE={mae_i:.4f} RMSE={rmse_i:.4f}", flush=True)

x, w = np.arange(len(sim_metrics)), 0.35
fig, axes = plt.subplots(1,2,figsize=(11,4))
c2 = ['#4C72B0','#DD8452']
for ax, metric in zip(axes, ['MAE','RMSE']):
    for i,(cf,col) in enumerate(zip(['UserCF','ItemCF'],c2)):
        ax.bar(x+i*w, e_results[cf][metric], w, label=cf, color=col)
    ax.set_xticks(x+w/2); ax.set_xticklabels(sim_metrics)
    ax.set_ylabel(metric); ax.set_title(f'2e: {metric} by Similarity Metric'); ax.legend()
plt.suptitle('Impact of Similarity Metric on UserCF vs ItemCF')
plt.tight_layout(); plt.savefig('task2_e_similarity.png', dpi=150); plt.close()
print("Saved task2_e_similarity.png", flush=True)

# ─────────────────────────────────────────────
# f/g – Number of neighbors impact
# ─────────────────────────────────────────────
print("\n=== 2f/g: Number of neighbors impact ===", flush=True)
k_values = [5, 10, 20, 30, 40, 60, 80, 100]
fg_results = {'UserCF':{'MAE':[],'RMSE':[]}, 'ItemCF':{'MAE':[],'RMSE':[]}}

for k in k_values:
    print(f"  k={k}", flush=True)
    mae_u, rmse_u = cv_scores(lambda kk=k: user_cf('cosine', kk))
    mae_i, rmse_i = cv_scores(lambda kk=k: item_cf('cosine', kk))
    fg_results['UserCF']['MAE'].append(mae_u);  fg_results['UserCF']['RMSE'].append(rmse_u)
    fg_results['ItemCF']['MAE'].append(mae_i);  fg_results['ItemCF']['RMSE'].append(rmse_i)
    print(f"    UserCF RMSE={rmse_u:.4f} | ItemCF RMSE={rmse_i:.4f}", flush=True)

fig, axes = plt.subplots(1,2,figsize=(12,4))
for ax, metric in zip(axes, ['MAE','RMSE']):
    for cf,col,ls in zip(['UserCF','ItemCF'],['#4C72B0','#DD8452'],['-o','-s']):
        ax.plot(k_values, fg_results[cf][metric], ls, label=cf, color=col)
    ax.set_xlabel('Number of Neighbors (K)')
    ax.set_ylabel(metric); ax.set_title(f'2f: {metric} vs K'); ax.legend()
plt.suptitle('Impact of Number of Neighbors on UserCF and ItemCF')
plt.tight_layout(); plt.savefig('task2_fg_neighbors.png', dpi=150); plt.close()

# Best K by RMSE
best_k_user = k_values[np.argmin(fg_results['UserCF']['RMSE'])]
best_k_item = k_values[np.argmin(fg_results['ItemCF']['RMSE'])]
print(f"\n  Best K (UserCF) by RMSE: K={best_k_user}  (RMSE={min(fg_results['UserCF']['RMSE']):.4f})")
print(f"  Best K (ItemCF) by RMSE: K={best_k_item}  (RMSE={min(fg_results['ItemCF']['RMSE']):.4f})")
print("Saved task2_fg_neighbors.png", flush=True)

# ─────────────────────────────────────────────
# Final summary
# ─────────────────────────────────────────────
print("\n=== Task 2 Summary ===")
print(f"{'Model':<10}{'MAE':>8}{'RMSE':>8}")
print("-"*28)
for n in model_names:
    print(f"{n:<10}{cd_results[n]['MAE']:>8.4f}{cd_results[n]['RMSE']:>8.4f}")
best_model = min(cd_results, key=lambda n: cd_results[n]['RMSE'])
print(f"\nBest model (lowest RMSE): {best_model}")
print(f"Best K for UserCF: {best_k_user}")
print(f"Best K for ItemCF: {best_k_item}")
print(f"Same best K? {'Yes' if best_k_user == best_k_item else 'No'}")
print("\nDone.", flush=True)
