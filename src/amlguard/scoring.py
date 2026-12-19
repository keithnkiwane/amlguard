"""Risk model: ranks alerts by the probability that they are real. Evaluated on a time-based split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import FEATURES, NETWORK

MODEL_VERSION = "hgb-2026.12"


def time_split(alerts: pd.DataFrame, train_q: float = 0.60, valid_q: float = 0.75):
    """Train on the oldest alerts, tune thresholds on the next slice, test on the newest."""
    d = alerts.alert_day
    a, b = d.quantile(train_q), d.quantile(valid_q)
    return (d <= a).to_numpy(), ((d > a) & (d <= b)).to_numpy(), (d > b).to_numpy()


def train(X: pd.DataFrame, y: np.ndarray, features=FEATURES, seed: int = 0) -> HistGradientBoostingClassifier:
    m = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.06, max_leaf_nodes=12,
                                       l2_regularization=1.0, min_samples_leaf=20, random_state=seed)
    return m.fit(X[features], y)


def score(model, X: pd.DataFrame, features=FEATURES) -> np.ndarray:
    return model.predict_proba(X[features])[:, 1]


def recall_at_top(y: np.ndarray, s: np.ndarray, frac: float) -> float:
    k = max(1, int(round(len(y) * frac)))
    return float(y[np.argsort(-s, kind="stable")[:k]].sum() / max(1, y.sum()))


def evaluate(y: np.ndarray, s: np.ndarray) -> dict:
    return {
        "alerts": int(len(y)), "real": int(y.sum()), "base_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
        "recall_in_top_10pct": recall_at_top(y, s, 0.10), "recall_in_top_20pct": recall_at_top(y, s, 0.20),
    }


def network_ablation(X, y, tr, te, seed: int = 0) -> dict:
    """How much do the network features add? Retrain without them and compare on the same test slice."""
    feats = [f for f in FEATURES if f not in NETWORK]
    m = train(X[tr], y[tr], feats, seed)
    s = score(m, X[te], feats)
    return {"roc_auc_without_network": float(roc_auc_score(y[te], s)),
            "pr_auc_without_network": float(average_precision_score(y[te], s))}
