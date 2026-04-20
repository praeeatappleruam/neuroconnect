"""End-to-end driver: data -> FC -> classical + MLP -> SHAP.

This script is what `notebooks/*.ipynb` execute cell-by-cell. It also serves as
a CI-friendly smoke test: `python run_pipeline.py --subjects 20 --epochs 10`
runs the full pipeline on a tiny subset in a couple of minutes.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.connectivity import (  # noqa: E402
    compute_fc_matrices,
    extract_time_series,
    fisher_z,
    get_msdl_atlas,
    make_masker,
    upper_triangle,
)
from src.data import build_phenotype_frame, fetch_cobre_dataset  # noqa: E402
from src.evaluate import plot_model_comparison, results_table  # noqa: E402


def _stage_features(n_subjects: int | None, features_path: Path, force: bool) -> None:
    if features_path.exists() and not force:
        print(f"[features] {features_path.name} exists; skipping extraction.")
        return

    print("[features] fetching COBRE dataset...")
    ds = fetch_cobre_dataset(n_subjects=n_subjects)
    pheno = build_phenotype_frame(ds)
    print(f"[features] pheno: {pheno.shape}, SZ={int(pheno['y'].sum())}, HC={int((pheno['y']==0).sum())}")

    atlas = get_msdl_atlas()
    masker = make_masker(atlas)
    print(f"[features] extracting time series for {len(pheno)} subjects...")
    t0 = time.time()
    ts = extract_time_series(pheno["func_path"].tolist(), pheno["confounds_path"].tolist(), masker)
    print(f"[features] extraction: {time.time()-t0:.1f}s")

    valid = np.array([x is not None and x.shape[0] > 1 for x in ts])
    fc = fisher_z(compute_fc_matrices([x for x, ok in zip(ts, valid) if ok]))
    X = upper_triangle(fc)
    pheno_v = pheno.loc[valid].reset_index(drop=True)
    y = pheno_v["y"].to_numpy().astype(int)

    features_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        features_path,
        X=X, y=y,
        subject_ids=pheno_v["current_id"].to_numpy() if "current_id" in pheno_v.columns else np.arange(len(pheno_v)),
        region_labels=np.array(atlas.labels),
        region_coords=np.array(atlas.region_coords),
        fc=fc,
    )
    print(f"[features] saved {features_path} X={X.shape} y={y.shape} prev={y.mean():.3f}")


def _classical(X: np.ndarray, y: np.ndarray, seed: int, cv_folds: int) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from xgboost import XGBClassifier

    from src.train import cross_validate_sklearn

    def logreg():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=seed)),
            ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=2000, random_state=seed)),
        ])

    def svm():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=seed)),
            ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=seed)),
        ])

    def rf():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)),
        ])

    def xgb():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=400, max_depth=3, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                eval_metric="logloss", random_state=seed, n_jobs=-1,
            )),
        ])

    models = {
        "Logistic Regression (L2)": logreg,
        "SVM (RBF)": svm,
        "Random Forest": rf,
        "XGBoost": xgb,
    }
    results: dict = {}
    for name, factory in models.items():
        t0 = time.time()
        cv = cross_validate_sklearn(factory, X, y, name, n_splits=cv_folds, random_state=seed)
        agg = cv.aggregate()
        print(f"  {name:30s} AUC={agg['roc_auc_mean']:.3f}+-{agg['roc_auc_std']:.3f}  "
              f"acc={agg['accuracy_mean']:.3f}  ({time.time()-t0:.1f}s)")
        results[name] = cv
    return results


def _mlp(X: np.ndarray, y: np.ndarray, seed: int, cv_folds: int, epochs: int):
    from src.models import FC_MLP
    from src.train import cross_validate_mlp

    def factory(in_dim):
        return FC_MLP(in_dim=in_dim, hidden1=256, hidden2=64, p_drop=0.3)

    t0 = time.time()
    cv = cross_validate_mlp(
        X, y, factory,
        n_splits=cv_folds, random_state=seed,
        epochs=epochs, batch_size=32, lr=1e-3, weight_decay=1e-4, patience=10,
        verbose=True,
    )
    agg = cv.aggregate()
    print(f"  MLP (PyTorch)                 AUC={agg['roc_auc_mean']:.3f}+-{agg['roc_auc_std']:.3f}  "
          f"acc={agg['accuracy_mean']:.3f}  ({time.time()-t0:.1f}s)")
    return cv


def _shap(X, y, region_labels, region_coords, winner_name, classical_results, seed: int):
    import shap
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from xgboost import XGBClassifier

    from src.interpret import plot_top_connectome, plot_top_edges_bar, rank_edges_by_shap, top_edge_matrix

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    print(f"[shap] winner={winner_name} train={Xtr.shape} test={Xte.shape}")

    if winner_name == "XGBoost":
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=400, max_depth=3, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                eval_metric="logloss", random_state=seed, n_jobs=-1,
            )),
        ])
        pipe.fit(Xtr, ytr)
        Xte_s = pipe.named_steps["scaler"].transform(Xte)
        sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xte_s)
        shap_vals = np.asarray(sv[1]) if isinstance(sv, list) else np.asarray(sv)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[..., 1]
    elif winner_name == "Random Forest":
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1))])
        pipe.fit(Xtr, ytr)
        Xte_s = pipe.named_steps["scaler"].transform(Xte)
        sv = shap.TreeExplainer(pipe.named_steps["clf"]).shap_values(Xte_s)
        shap_vals = np.asarray(sv[1]) if isinstance(sv, list) else np.asarray(sv)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[..., 1]
    elif winner_name == "MLP (PyTorch)":
        import torch
        from src.models import FC_MLP
        scaler = StandardScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr).astype(np.float32)
        Xte_s = scaler.transform(Xte).astype(np.float32)
        model = FC_MLP(in_dim=Xtr_s.shape[1])
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        torch.manual_seed(seed)
        opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        dl = DataLoader(TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr.astype(np.float32))), batch_size=32, shuffle=True)
        model.train()
        for _ in range(40):
            for xb, yb in dl:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
        model.eval()
        def f(x):
            import torch
            with torch.no_grad():
                logits = model(torch.from_numpy(x.astype(np.float32))).numpy()
            return 1.0 / (1.0 + np.exp(-logits))
        bg = shap.sample(Xtr_s, 50, random_state=seed)
        shap_vals = np.asarray(shap.KernelExplainer(f, bg).shap_values(Xte_s[:30], nsamples=200, l1_reg="num_features(50)"))
    else:
        if winner_name == "Logistic Regression (L2)":
            pipe = Pipeline([("scaler", StandardScaler()), ("pca", PCA(0.95, random_state=seed)), ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=2000, random_state=seed))])
        else:
            pipe = Pipeline([("scaler", StandardScaler()), ("pca", PCA(0.95, random_state=seed)), ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=seed))])
        pipe.fit(Xtr, ytr)
        f = lambda x: pipe.predict_proba(x)[:, 1]
        bg = shap.sample(Xtr, 50, random_state=seed)
        shap_vals = np.asarray(shap.KernelExplainer(f, bg).shap_values(Xte[:30], nsamples=200, l1_reg="num_features(50)"))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    ranked = rank_edges_by_shap(mean_abs, list(region_labels))
    ranked.to_csv(ROOT / "results/top_edges_shap.csv", index=False)

    top_mat = top_edge_matrix(ranked, n_regions=len(region_labels), top_k=20)
    plot_top_connectome(top_mat, np.asarray(region_coords),
                        title="Top 20 discriminating FC edges (SHAP)",
                        save_path=str(ROOT / "figures/top20_connectome.png"))
    plot_top_edges_bar(ranked, top_k=20, save_path=str(ROOT / "figures/top20_edges_bar.png"))
    return ranked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=None, help="limit n_subjects for fast iteration")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-features", action="store_true", help="re-extract FC features even if cached")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)

    features_path = ROOT / "results/fc_features.npz"
    _stage_features(args.subjects, features_path, force=args.force_features)

    data = np.load(features_path, allow_pickle=True)
    X, y = data["X"], data["y"]
    print(f"\n[load] X={X.shape}  y={y.shape}  SZ prevalence={y.mean():.3f}")
    if len(np.unique(y)) < 2:
        print("[load] only one class present; aborting")
        return

    print("\n=== Classical ML ===")
    classical = _classical(X, y, seed=args.seed, cv_folds=args.cv_folds)
    with open(ROOT / "results/classical_cv.pkl", "wb") as f:
        pickle.dump(classical, f)

    print("\n=== MLP ===")
    cv_mlp = _mlp(X, y, seed=args.seed, cv_folds=args.cv_folds, epochs=args.epochs)
    with open(ROOT / "results/mlp_cv.pkl", "wb") as f:
        pickle.dump(cv_mlp, f)

    all_cv = list(classical.values()) + [cv_mlp]
    df = results_table(all_cv)
    df.to_csv(ROOT / "results/all_models_metrics.csv")
    plot_model_comparison(df, save_path=str(ROOT / "figures/all_models_comparison.png"))

    print("\n=== Results ===")
    print(df.round(3).to_string())

    winner = df["roc_auc_mean"].idxmax()
    print(f"\nwinner by mean AUC: {winner}")

    print("\n=== SHAP ===")
    _shap(X, y, data["region_labels"], data["region_coords"], winner, classical, seed=args.seed)

    print("\nDONE.")


if __name__ == "__main__":
    main()
