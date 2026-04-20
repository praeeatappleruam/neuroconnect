"""Cross-validation loop helpers for classical and deep models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class FoldResult:
    fold: int
    accuracy: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    cm: np.ndarray
    y_true: np.ndarray
    y_prob: np.ndarray
    y_pred: np.ndarray


@dataclass
class CVResult:
    model_name: str
    folds: list[FoldResult] = field(default_factory=list)

    def aggregate(self) -> dict:
        def ms(key: str) -> tuple[float, float]:
            xs = [getattr(f, key) for f in self.folds]
            return float(np.mean(xs)), float(np.std(xs))

        acc_m, acc_s = ms("accuracy")
        auc_m, auc_s = ms("roc_auc")
        p_m, p_s = ms("precision")
        r_m, r_s = ms("recall")
        f_m, f_s = ms("f1")
        return {
            "model": self.model_name,
            "accuracy_mean": acc_m, "accuracy_std": acc_s,
            "roc_auc_mean": auc_m, "roc_auc_std": auc_s,
            "precision_mean": p_m, "precision_std": p_s,
            "recall_mean": r_m, "recall_std": r_s,
            "f1_mean": f_m, "f1_std": f_s,
        }


def _score(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "cm": confusion_matrix(y_true, y_pred),
    }


def cross_validate_sklearn(
    estimator_factory: Callable,
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> CVResult:
    """Run StratifiedKFold CV where estimator_factory() returns a fresh sklearn Pipeline.

    estimator_factory MUST return a Pipeline so any scaler/PCA is fit inside the fold.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    result = CVResult(model_name=model_name)
    for fold_idx, (tr, te) in enumerate(skf.split(X, y)):
        est = estimator_factory()
        est.fit(X[tr], y[tr])
        if hasattr(est, "predict_proba"):
            y_prob = est.predict_proba(X[te])[:, 1]
        elif hasattr(est, "decision_function"):
            scores = est.decision_function(X[te])
            y_prob = 1.0 / (1.0 + np.exp(-scores))
        else:
            y_prob = est.predict(X[te]).astype(float)
        y_pred = (y_prob >= 0.5).astype(int)
        sc = _score(y[te], y_pred, y_prob)
        result.folds.append(FoldResult(
            fold=fold_idx,
            accuracy=sc["accuracy"], roc_auc=sc["roc_auc"],
            precision=sc["precision"], recall=sc["recall"], f1=sc["f1"],
            cm=sc["cm"], y_true=y[te], y_prob=y_prob, y_pred=y_pred,
        ))
    return result


def cross_validate_mlp(
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable,
    n_splits: int = 5,
    random_state: int = 42,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    val_frac: float = 0.15,
    device: str | None = None,
    verbose: bool = True,
) -> CVResult:
    """Train an MLP per fold with internal train/val split for early stopping.

    Scaler is fit on the fold's train indices ONLY (no leakage).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    result = CVResult(model_name="MLP (PyTorch)")

    for fold_idx, (tr_all, te) in enumerate(skf.split(X, y)):
        rng = np.random.RandomState(random_state + fold_idx)
        n_val = max(2, int(len(tr_all) * val_frac))
        perm = rng.permutation(tr_all)
        val_idx, tr = perm[:n_val], perm[n_val:]

        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr]).astype(np.float32)
        Xv = scaler.transform(X[val_idx]).astype(np.float32)
        Xte = scaler.transform(X[te]).astype(np.float32)
        ytr, yv, yte = y[tr].astype(np.float32), y[val_idx].astype(np.float32), y[te]

        torch.manual_seed(random_state + fold_idx)
        model = model_factory(Xtr.shape[1]).to(device)
        opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        ds_tr = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
        Xv_t = torch.from_numpy(Xv).to(device)
        yv_t = torch.from_numpy(yv).to(device)

        best_val = float("inf")
        best_state = None
        bad = 0
        for epoch in range(epochs):
            model.train()
            for xb, yb in dl_tr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(Xv_t), yv_t).item()
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(Xte).to(device)).cpu().numpy()
        y_prob = 1.0 / (1.0 + np.exp(-logits))
        y_pred = (y_prob >= 0.5).astype(int)
        sc = _score(yte, y_pred, y_prob)
        result.folds.append(FoldResult(
            fold=fold_idx,
            accuracy=sc["accuracy"], roc_auc=sc["roc_auc"],
            precision=sc["precision"], recall=sc["recall"], f1=sc["f1"],
            cm=sc["cm"], y_true=yte, y_prob=y_prob, y_pred=y_pred,
        ))
        if verbose:
            print(f"  fold {fold_idx}: acc={sc['accuracy']:.3f} auc={sc['roc_auc']:.3f}")
    return result
