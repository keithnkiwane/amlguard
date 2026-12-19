"""Triage policy: turns a score into AUTO_CLEAR, REVIEW or ESCALATE.

The model never clears an alert on its own. A cleared alert must be below the clear threshold AND
carry none of the guard flags below. Guards send risky customers to a human regardless of score.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

AUTO_CLEAR, REVIEW, ESCALATE = "AUTO_CLEAR", "REVIEW", "ESCALATE"


@dataclass(frozen=True)
class Thresholds:
    clear: float
    escalate: float
    target_recall: float

    def as_dict(self):
        return asdict(self)


def fit_thresholds(y: np.ndarray, s: np.ndarray, target_recall: float = 0.99) -> Thresholds:
    """Pick thresholds on a validation slice (never on the test slice).

    clear:    alerts scoring below it may be auto-cleared. Set so at most (1 - target_recall) of the
              validation true positives fall below it.
    escalate: the score that maximises F1 on the validation slice.
    """
    pos = np.sort(s[y == 1])
    k = int(np.floor((1 - target_recall) * len(pos)))
    clear = float(pos[min(k, len(pos) - 1)]) if len(pos) else 0.0
    order = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[order])
    n = np.arange(1, len(y) + 1)
    f1 = 2 * tp / (n + max(1, y.sum()))
    esc = float(s[order][int(np.argmax(f1))]) if len(y) else 0.5
    return Thresholds(clear=clear, escalate=max(esc, clear), target_recall=target_recall)


def guards(X: pd.DataFrame) -> pd.Series:
    """List of guard flags per alert. Any flag blocks auto-clear."""
    flags = {
        "PEP": X.pep > 0,
        "HIGH_RISK_TIER": X.risk_tier >= 2,
        "KYC_PENDING": X.kyc_pending > 0,
        "HIGH_RISK_GEO": X.hr_geo_share > 0,
        "RING": X.net_ring_size >= 3,
        "CONFIRMED_NETWORK": X.net_conf_hop1 > 0,
        "PRIOR_CONFIRMED_CASE": X.prior_tp_known > 0,
    }
    names = list(flags)
    M = np.column_stack([flags[k].to_numpy() for k in names])
    return pd.Series([[names[j] for j in np.flatnonzero(r)] for r in M], index=X.index)


def decide(s: np.ndarray, X: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    g = guards(X)
    blocked = g.map(len) > 0
    strong = g.map(lambda f: bool({"RING", "PRIOR_CONFIRMED_CASE"} & set(f)))
    action = np.where(s >= th.escalate, ESCALATE,
             np.where(strong & (s >= 0.5 * th.escalate), ESCALATE,
             np.where((s < th.clear) & ~blocked, AUTO_CLEAR, REVIEW)))
    return pd.DataFrame({"score": s, "action": action, "guards": g.values}, index=X.index)
