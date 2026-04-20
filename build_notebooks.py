"""Build the five NeuroConnect-SZ notebooks from in-memory cell specs.

Run once from repo root; writes notebooks/01..05.ipynb. This script is kept in
the repo so notebook regeneration is deterministic — if you want to tweak a
cell, edit here, rerun, then re-execute the notebooks.
"""
from __future__ import annotations

import json
from pathlib import Path


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (.venv)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)


# ----------------------------------------------------------------------------
# 01 — Data exploration
# ----------------------------------------------------------------------------
nb01 = notebook([
    md("""# Session 1a — COBRE data exploration

Goal: fetch the preprocessed COBRE resting-state fMRI dataset, inspect its
phenotypic table, and confirm the class balance we will work with.

Dataset: **COBRE** (Center for Biomedical Research Excellence) — resting-state
fMRI from schizophrenia patients and healthy controls, preprocessed by the
nilearn maintainers. ~147 subjects, roughly balanced.
"""),
    code("""import sys, os
sys.path.insert(0, os.path.abspath('..'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.data import fetch_cobre_dataset, build_phenotype_frame, class_balance
"""),
    md("## Fetch dataset\n\nFirst call downloads ~1.2GB into `~/nilearn_data/`. Subsequent calls are instant."),
    code("""dataset = fetch_cobre_dataset()
print('n_func_files:', len(dataset.func))
print('attrs:', sorted(vars(dataset).keys()))
print(dataset.description)
"""),
    md("## Phenotype cleaning"),
    code("""pheno = build_phenotype_frame(dataset)
print(pheno.shape)
pheno.head()
"""),
    code("""bal = class_balance(pheno)
print('class balance:', bal)
"""),
    md("## Class balance figure"),
    code("""fig, ax = plt.subplots(figsize=(4, 3))
labels = ['Controls (HC)', 'Schizophrenia (SZ)']
counts = [bal['control'], bal['schizophrenia']]
ax.bar(labels, counts, color=['#4C72B0', '#C44E52'])
for i, v in enumerate(counts):
    ax.text(i, v + 1, str(v), ha='center')
ax.set_ylabel('n subjects'); ax.set_title('COBRE class balance')
fig.tight_layout()
fig.savefig('../figures/class_balance.png', dpi=150, bbox_inches='tight')
plt.show()
"""),
    md("""## Takeaways

- 147 usable subjects in COBRE, ~balanced across SZ and HC.
- Small n means ROC AUC and cross-validated error bars will matter more than
  any single-fold accuracy number.
- All feature computation happens in notebook 02; classification in 03 onward.
"""),
])

# ----------------------------------------------------------------------------
# 02 — Connectivity features
# ----------------------------------------------------------------------------
nb02 = notebook([
    md("""# Session 1b — Functional connectivity features

For each subject we:

1. Extract region-wise time series using the **MSDL** probabilistic atlas
   (39 functional regions covering major cortical/subcortical networks).
2. Compute a 39x39 Pearson correlation matrix (Fisher-z transformed).
3. Vectorize the upper triangle to a 741-dim feature vector per subject.
4. Save `results/fc_features.npz` with `X, y, subject_ids`.

This is the expensive part of the pipeline (~minutes per subject). The
expensive work is cached; sessions 2-4 just load the `.npz`.
"""),
    code("""import sys, os
sys.path.insert(0, os.path.abspath('..'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.data import fetch_cobre_dataset, build_phenotype_frame
from src.connectivity import (
    get_msdl_atlas, make_masker, extract_time_series,
    compute_fc_matrices, fisher_z, upper_triangle,
)
"""),
    code("""dataset = fetch_cobre_dataset()
pheno = build_phenotype_frame(dataset)
atlas = get_msdl_atlas()
print('MSDL regions:', len(atlas.labels))
"""),
    md("## Extract region time series\n\nThis is where most of the Session 1 time budget goes. We use nilearn's `NiftiMapsMasker` with standard resting-state denoising (detrend, bandpass 0.01-0.1 Hz, confound regression)."),
    code("""masker = make_masker(atlas)
ts_list = extract_time_series(
    pheno['func_path'].tolist(),
    pheno['confounds_path'].tolist(),
    masker,
)
valid_mask = np.array([ts is not None for ts in ts_list])
print(f'extracted {valid_mask.sum()} / {len(ts_list)} subjects')
"""),
    md("## FC matrices + Fisher-z"),
    code("""fc_raw = compute_fc_matrices([ts for ts, ok in zip(ts_list, valid_mask) if ok], kind='correlation')
fc = fisher_z(fc_raw)
print('FC tensor shape:', fc.shape)
"""),
    md("## Flatten upper triangle and save"),
    code("""X = upper_triangle(fc)
pheno_valid = pheno.loc[valid_mask].reset_index(drop=True)
y = pheno_valid['y'].to_numpy().astype(int)
subject_ids = pheno_valid.get('current_id', pd.Series(np.arange(len(pheno_valid)))).to_numpy()

print('X:', X.shape, 'y:', y.shape, 'positives (SZ):', int(y.sum()))
np.savez_compressed(
    '../results/fc_features.npz',
    X=X, y=y, subject_ids=subject_ids,
    region_labels=np.array(atlas.labels),
    region_coords=np.array(atlas.region_coords),
    fc=fc,
)
print('saved results/fc_features.npz')
"""),
    md("## Sanity plot: 6 example FC matrices"),
    code("""fig, axes = plt.subplots(2, 3, figsize=(10, 7))
rng = np.random.RandomState(0)
pick = rng.choice(len(fc), size=6, replace=False)
for ax, idx in zip(axes.flat, pick):
    im = ax.imshow(fc[idx], cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_title(f"subj {idx} - {'SZ' if y[idx]==1 else 'HC'}")
    ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label='Fisher-z')
fig.suptitle('Example subject FC matrices (MSDL, 39x39)')
fig.savefig('../figures/fc_example_grid.png', dpi=150, bbox_inches='tight')
plt.show()
"""),
    md("## Mean FC: SZ vs HC side-by-side"),
    code("""mean_sz = fc[y == 1].mean(axis=0)
mean_hc = fc[y == 0].mean(axis=0)
diff = mean_sz - mean_hc

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, m, title in zip(axes, [mean_hc, mean_sz, diff], ['mean HC', 'mean SZ', 'SZ - HC']):
    vmax = np.abs(m).max()
    im = ax.imshow(m, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, shrink=0.75)
fig.savefig('../figures/fc_group_contrast.png', dpi=150, bbox_inches='tight')
plt.show()
"""),
])

# ----------------------------------------------------------------------------
# 03 — Classical ML baseline
# ----------------------------------------------------------------------------
nb03 = notebook([
    md("""# Session 2 — Classical ML baseline

5-fold stratified CV over four classical models:

- Logistic Regression (L2, C=1.0)
- SVM with RBF kernel (probability=True so ROC AUC works)
- Random Forest (500 trees)
- XGBoost

**Rigor invariant:** every preprocessing step lives inside a `sklearn.pipeline.Pipeline` — scaler and PCA are fit on each fold's training indices only. Leakage protection is structural, not disciplinary.
"""),
    code("""import sys, os
sys.path.insert(0, os.path.abspath('..'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.train import cross_validate_sklearn
from src.evaluate import results_table, pretty_table, plot_model_comparison, summed_confusion, plot_confusion
"""),
    code("""data = np.load('../results/fc_features.npz', allow_pickle=True)
X, y = data['X'], data['y']
print('X:', X.shape, 'y:', y.shape, 'SZ prevalence:', y.mean())
"""),
    md("## Pipeline factories"),
    code("""SEED = 42

def make_logreg():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95, random_state=SEED)),
        ('clf', LogisticRegression(penalty='l2', C=1.0, max_iter=2000, random_state=SEED)),
    ])

def make_svm():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95, random_state=SEED)),
        ('clf', SVC(kernel='rbf', C=1.0, probability=True, random_state=SEED)),
    ])

def make_rf():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)),
    ])

def make_xgb():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            eval_metric='logloss', random_state=SEED, n_jobs=-1,
        )),
    ])
"""),
    md("## Run 5-fold stratified CV"),
    code("""cv_logreg = cross_validate_sklearn(make_logreg, X, y, 'Logistic Regression (L2)')
cv_svm    = cross_validate_sklearn(make_svm,    X, y, 'SVM (RBF)')
cv_rf     = cross_validate_sklearn(make_rf,     X, y, 'Random Forest')
cv_xgb    = cross_validate_sklearn(make_xgb,    X, y, 'XGBoost')

all_classical = [cv_logreg, cv_svm, cv_rf, cv_xgb]
df = results_table(all_classical)
pretty_table(df)
"""),
    md("## Save per-model CV records for later comparison"),
    code("""import pickle
with open('../results/classical_cv.pkl', 'wb') as f:
    pickle.dump({r.model_name: r for r in all_classical}, f)
print('saved results/classical_cv.pkl')
"""),
    md("## Model comparison figure"),
    code("""fig = plot_model_comparison(df, save_path='../figures/classical_comparison.png')
plt.show()
"""),
    md("## Aggregated confusion matrices"),
    code("""fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for ax, cv in zip(axes, all_classical):
    cm = summed_confusion(cv)
    import seaborn as sns
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                xticklabels=['HC', 'SZ'], yticklabels=['HC', 'SZ'])
    ax.set_title(cv.model_name)
    ax.set_xlabel('predicted'); ax.set_ylabel('true')
fig.tight_layout()
fig.savefig('../figures/classical_confusions.png', dpi=150, bbox_inches='tight')
plt.show()
"""),
    md("""## Interpretation notes

Any honest take on these numbers needs to acknowledge:

- n=147 means standard deviations across 5 folds will look large relative to the effect. A 3-5 point CV std band is normal.
- If RF/XGBoost beat Logistic Regression by <5 points, that's within noise. Do not oversell.
- Accuracy near chance with AUC clearly above 0.5 means the model is ranking well but calibration is off — we would need a threshold sweep.

Session 3 adds the MLP. Session 4 picks the best model by mean AUC and runs SHAP.
"""),
])

# ----------------------------------------------------------------------------
# 04 — PyTorch MLP
# ----------------------------------------------------------------------------
nb04 = notebook([
    md("""# Session 3 - PyTorch MLP

A small MLP on the 741-dim upper-triangle FC feature vector:

`input (741) -> 256 (ReLU + dropout 0.3) -> 64 (ReLU + dropout 0.3) -> 1 logit`

Training: Adam, lr=1e-3, 50 epochs, BCE-with-logits, early stopping on an
internal validation split held out of each fold's training set. **Scaler is
fit on the fold's training indices only** (no leakage).
"""),
    code("""import sys, os
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, pickle, torch
import matplotlib.pyplot as plt

from src.models import FC_MLP, count_params
from src.train import cross_validate_mlp
from src.evaluate import results_table, pretty_table, plot_model_comparison

torch.manual_seed(42)
np.random.seed(42)
print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())
"""),
    code("""data = np.load('../results/fc_features.npz', allow_pickle=True)
X, y = data['X'], data['y']
print('X:', X.shape, 'params:', count_params(FC_MLP(X.shape[1])))
"""),
    md("## Train MLP with 5-fold CV"),
    code("""def mlp_factory(in_dim):
    return FC_MLP(in_dim=in_dim, hidden1=256, hidden2=64, p_drop=0.3)

cv_mlp = cross_validate_mlp(
    X, y, mlp_factory,
    n_splits=5, random_state=42,
    epochs=50, batch_size=32, lr=1e-3, weight_decay=1e-4, patience=10,
)

with open('../results/mlp_cv.pkl', 'wb') as f:
    pickle.dump(cv_mlp, f)

pretty_table(results_table([cv_mlp]))
"""),
    md("## Head-to-head: classical vs MLP"),
    code("""with open('../results/classical_cv.pkl', 'rb') as f:
    classical = pickle.load(f)

all_cv = list(classical.values()) + [cv_mlp]
df_all = results_table(all_cv)
pretty_table(df_all)
"""),
    code("""fig = plot_model_comparison(df_all, save_path='../figures/all_models_comparison.png')
plt.show()
"""),
    code("""df_all.to_csv('../results/all_models_metrics.csv')
print('saved results/all_models_metrics.csv')
"""),
    md("""## Honest reporting

On 147 subjects, it is common for simple linear models to match or beat a 3-layer MLP. If that happens here, report it explicitly in REPORT.md: the MLP has more capacity than the data can support, and L2-regularized logistic regression is a strong baseline under a small-n tabular feature regime. Mature judgment beats leaderboard inflation.
"""),
])

# ----------------------------------------------------------------------------
# 05 — SHAP + interpretability
# ----------------------------------------------------------------------------
nb05 = notebook([
    md("""# Session 4 - SHAP interpretability + glass-brain figure

Pick the winning model (by mean AUC across folds), compute SHAP values on the
FC edges, rank them, and visualize the top 20 most discriminating connections
on a glass-brain view using `nilearn.plotting.plot_connectome`.
"""),
    code("""import sys, os
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, pickle
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

from src.interpret import rank_edges_by_shap, top_edge_matrix, plot_top_connectome, plot_top_edges_bar
from src.evaluate import results_table, pretty_table
"""),
    code("""data = np.load('../results/fc_features.npz', allow_pickle=True)
X, y = data['X'], data['y']
region_labels = list(data['region_labels'])
region_coords = data['region_coords']
print('X:', X.shape, 'regions:', len(region_labels))

with open('../results/classical_cv.pkl', 'rb') as f:
    classical = pickle.load(f)
with open('../results/mlp_cv.pkl', 'rb') as f:
    cv_mlp = pickle.load(f)

all_cv = list(classical.values()) + [cv_mlp]
df = results_table(all_cv)
winner = df['roc_auc_mean'].idxmax()
print('winner by mean AUC:', winner, 'AUC=', df.loc[winner, 'roc_auc_mean'])
"""),
    md("""## Compute SHAP on a single train/test split

We refit the winning estimator family on a held-out 80/20 stratified split
(inside the same pipeline) and explain its predictions with SHAP. Using a
held-out split (not the full dataset) avoids circularity.
"""),
    code("""from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print('train:', Xtr.shape, 'test:', Xte.shape)
"""),
    code("""SEED = 42
if winner == 'XGBoost':
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            eval_metric='logloss', random_state=SEED, n_jobs=-1,
        )),
    ])
    pipe.fit(Xtr, ytr)
    Xte_s = pipe.named_steps['scaler'].transform(Xte)
    explainer = shap.TreeExplainer(pipe.named_steps['clf'])
    sv = explainer.shap_values(Xte_s)
    if isinstance(sv, list):
        sv = sv[1]
    shap_vals = np.asarray(sv)
elif winner == 'Random Forest':
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)),
    ])
    pipe.fit(Xtr, ytr)
    Xte_s = pipe.named_steps['scaler'].transform(Xte)
    explainer = shap.TreeExplainer(pipe.named_steps['clf'])
    sv = explainer.shap_values(Xte_s)
    shap_vals = np.asarray(sv[1]) if isinstance(sv, list) else np.asarray(sv)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[..., 1]
elif winner == 'MLP (PyTorch)':
    import torch
    from src.models import FC_MLP
    from sklearn.preprocessing import StandardScaler as SS
    scaler = SS().fit(Xtr)
    Xtr_s = scaler.transform(Xtr).astype(np.float32)
    Xte_s = scaler.transform(Xte).astype(np.float32)
    model = FC_MLP(in_dim=Xtr_s.shape[1])
    # quick fit
    import torch.nn as nn, torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(SEED)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    ds = TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr.astype(np.float32)))
    dl = DataLoader(ds, batch_size=32, shuffle=True)
    model.train()
    for epoch in range(40):
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
    model.eval()
    def f(x):
        with torch.no_grad():
            logits = model(torch.from_numpy(x.astype(np.float32))).numpy()
        return 1.0 / (1.0 + np.exp(-logits))
    bg = shap.sample(Xtr_s, 50, random_state=SEED)
    explainer = shap.KernelExplainer(f, bg)
    shap_vals = explainer.shap_values(Xte_s[:30], nsamples=200, l1_reg='num_features(50)')
    shap_vals = np.asarray(shap_vals)
else:  # Logistic Regression / SVM -> use LinearExplainer or KernelExplainer
    if winner == 'Logistic Regression (L2)':
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=0.95, random_state=SEED)),
            ('clf', LogisticRegression(penalty='l2', C=1.0, max_iter=2000, random_state=SEED)),
        ])
    else:
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=0.95, random_state=SEED)),
            ('clf', SVC(kernel='rbf', C=1.0, probability=True, random_state=SEED)),
        ])
    pipe.fit(Xtr, ytr)
    # SHAP in original feature space via KernelExplainer wrapping the pipeline
    f = lambda x: pipe.predict_proba(x)[:, 1]
    bg = shap.sample(Xtr, 50, random_state=SEED)
    explainer = shap.KernelExplainer(f, bg)
    shap_vals = explainer.shap_values(Xte[:30], nsamples=200, l1_reg='num_features(50)')
    shap_vals = np.asarray(shap_vals)

print('shap_vals shape:', shap_vals.shape)
"""),
    md("## Rank edges by mean |SHAP|"),
    code("""mean_abs = np.mean(np.abs(shap_vals), axis=0)
ranked = rank_edges_by_shap(mean_abs, region_labels)
ranked.head(20)
"""),
    code("""ranked.to_csv('../results/top_edges_shap.csv', index=False)
print('saved results/top_edges_shap.csv')
"""),
    md("## Hero figure - top 20 edges on glass-brain"),
    code("""top_mat = top_edge_matrix(ranked, n_regions=len(region_labels), top_k=20)
display = plot_top_connectome(
    top_mat, region_coords,
    title='Top 20 discriminating FC edges (SHAP)',
    save_path='../figures/top20_connectome.png',
)
"""),
    md("## Supporting figure - top 20 edges bar chart"),
    code("""fig = plot_top_edges_bar(ranked, top_k=20, save_path='../figures/top20_edges_bar.png')
plt.show()
"""),
    md("""## Interpretation

- Top edges cluster is what a neuroscientist would examine for consistency with
  prior SZ-FC literature (default-mode, salience, fronto-parietal abnormalities
  are frequently reported).
- With n=147 the ranking is noisy - results are illustrative, not confirmatory.
  A rigorous study would bootstrap the SHAP ranking and report stability.
"""),
])


def dump(name: str, nb: dict) -> None:
    path = NB / name
    path.write_text(json.dumps(nb, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")


dump("01_data_exploration.ipynb", nb01)
dump("02_connectivity_features.ipynb", nb02)
dump("03_classical_ml.ipynb", nb03)
dump("04_deep_learning.ipynb", nb04)
dump("05_interpretability.ipynb", nb05)
