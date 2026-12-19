"""Feature building: alert evidence, customer profile, own history, and the network-risk layer.

Everything is computed as of the alert's day. The network layer rebuilds a 30-day transfer graph
for each alert day, so no alert ever sees transactions from its own future. Case outcomes are
treated as known only 14 days after the alert (the investigation lag), which keeps confirmed-case
exposure honest when training and testing across time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .datagen import HIGH_RISK, Dataset
from .rules import RULES

LABEL_LAG_DAYS = 14
WINDOW_DAYS = 30
RING_EDGE_MIN = 3_000.0

EVIDENCE = ["log_trigger", "n_evidence", "n_counterparties", "near_threshold_share", "hr_geo_share",
            "cash_share", "span_hours", "out_in_ratio", "log_max_amount"]
PROFILE = ["segment", "risk_tier", "pep", "kyc_pending", "log_age_days", "log_amt_vs_expected"]
HISTORY = ["prior_alerts_30d", "prior_same_rule_60d", "prior_tp_known", "log_amt_vs_baseline"]
NETWORK = ["net_in_deg", "net_out_deg", "net_flow_through", "net_ring_size", "net_pair_cycle",
           "net_hr_nb_share", "net_conf_hop1", "net_conf_hop2"]
FEATURES = [f"rule_{r}" for r in RULES] + EVIDENCE + PROFILE + HISTORY + NETWORK


def _evidence(ds: Dataset, alerts: pd.DataFrame) -> pd.DataFrame:
    tx = ds.transactions
    src, dst, amt = tx.src.to_numpy(), tx.dst.to_numpy(), tx.amount.to_numpy()
    hrs = tx.ts.to_numpy().astype("datetime64[s]").astype("int64") / 3600.0
    hr = tx.dst_country.isin(HIGH_RISK).to_numpy()
    cash = tx.channel.isin(["cash_in", "cash_out"]).to_numpy()
    near = ((tx.channel == "cash_in") & (tx.amount >= 8000) & (tx.amount < 10000)).to_numpy()
    rows = []
    for cust, ev in zip(alerts.customer_id.to_numpy(), alerts.evidence):
        i = np.asarray(ev)
        out_m, in_m = src[i] == cust, dst[i] == cust
        cp = np.where(out_m, dst[i], src[i])
        a = amt[i]
        ins, outs = a[in_m].sum(), a[out_m].sum()
        rows.append((len(set(cp[cp >= 0].tolist())), near[i].mean(), hr[i].mean(), cash[i].mean(),
                     float(hrs[i].max() - hrs[i].min()), (outs / ins) if ins > 0 else 0.0, float(np.log1p(a.max()))))
    return pd.DataFrame(rows, columns=["n_counterparties", "near_threshold_share", "hr_geo_share", "cash_share",
                                        "span_hours", "out_in_ratio", "log_max_amount"], index=alerts.index)


def _daily_volume(ds: Dataset):
    tx, n = ds.transactions, len(ds.customers)
    D = ds.days + 6
    idx_o = tx.src.to_numpy()[tx.src >= 0] * D + tx.day.to_numpy()[tx.src >= 0]
    idx_i = tx.dst.to_numpy()[tx.dst >= 0] * D + tx.day.to_numpy()[tx.dst >= 0]
    vol = np.bincount(idx_o, weights=tx.amount.to_numpy()[tx.src >= 0], minlength=n * D)
    vol += np.bincount(idx_i, weights=tx.amount.to_numpy()[tx.dst >= 0], minlength=n * D)
    cum = np.zeros((n, D + 1))
    cum[:, 1:] = np.cumsum(vol.reshape(n, D), axis=1)
    return cum


def _history(alerts: pd.DataFrame, n: int):
    """Prior alert counts and confirmed-case flags, using only what was known at the time."""
    day = alerts.alert_day.to_numpy()
    a30 = np.zeros(len(alerts)); same60 = np.zeros(len(alerts)); tp_known = np.zeros(len(alerts))
    conf_day = np.full(n, np.inf)
    tp = alerts[alerts.label == 1]
    for c, d in zip(tp.customer_id.to_numpy(), tp.alert_day.to_numpy()):
        conf_day[c] = min(conf_day[c], d + LABEL_LAG_DAYS)
    for c, g in alerts.groupby("customer_id"):
        pos = g.index.to_numpy()
        d = g.alert_day.to_numpy()
        a30[pos] = np.searchsorted(d, d, "left") - np.searchsorted(d, d - 30, "left")
        for r, gr in g.groupby("rule"):
            dr = gr.alert_day.to_numpy()
            same60[gr.index.to_numpy()] = np.searchsorted(dr, dr, "left") - np.searchsorted(dr, dr - 60, "left")
        t = g[g.label == 1].alert_day.to_numpy() + LABEL_LAG_DAYS
        if len(t):
            t = np.sort(t)
            tp_known[pos] = np.searchsorted(t, d, "right")
    return a30, same60, tp_known, conf_day


def _network(ds: Dataset, alerts: pd.DataFrame, conf_day: np.ndarray):
    tx, cust, n = ds.transactions, ds.customers, len(ds.customers)
    t = tx[(tx.channel == "transfer") & (tx.src >= 0) & (tx.dst >= 0)]
    t_day, t_src, t_dst, t_amt = (t.day.to_numpy(), t.src.to_numpy().astype(np.int64),
                                  t.dst.to_numpy().astype(np.int64), t.amount.to_numpy())
    risky = ((cust.risk_tier == "high") | cust.pep).to_numpy().astype(float)
    out = pd.DataFrame(0.0, index=alerts.index, columns=NETWORK)
    ctx: dict[int, dict] = {}
    for d, g in alerts.groupby("alert_day"):
        lo, hi = np.searchsorted(t_day, d - WINDOW_DAYS + 1, "left"), np.searchsorted(t_day, d, "right")
        s, r, a = t_src[lo:hi], t_dst[lo:hi], t_amt[lo:hi]
        if len(s) == 0:
            continue
        uniq, inv = np.unique(s * n + r, return_inverse=True)
        pa = np.bincount(inv, weights=a)
        ps, pt = uniq // n, uniq % n
        indeg, outdeg = np.bincount(pt, minlength=n), np.bincount(ps, minlength=n)
        in_amt, out_amt = np.bincount(pt, weights=pa, minlength=n), np.bincount(ps, weights=pa, minlength=n)
        ft = np.divide(np.minimum(in_amt, out_amt), in_amt, out=np.zeros(n), where=in_amt > 0)
        A = sparse.coo_matrix((np.ones(len(ps)), (ps, pt)), shape=(n, n)).tocsr()
        A = (A + A.T).tocsr()
        A.data[:] = 1.0
        deg = np.asarray(A.sum(1)).ravel()
        hr_nb = np.divide(A @ risky, deg, out=np.zeros(n), where=deg > 0)
        conf = (conf_day <= d).astype(float)
        h1 = A @ conf
        h2 = A @ h1
        big = pa >= RING_EDGE_MIN
        size = np.ones(n, dtype=int)
        lab = np.arange(n)
        if big.any():
            G = sparse.coo_matrix((np.ones(big.sum()), (ps[big], pt[big])), shape=(n, n)).tocsr()
            _, lab = connected_components(G, directed=True, connection="strong")
            size = np.bincount(lab)[lab]
        c = g.customer_id.to_numpy()
        vals = np.column_stack([indeg[c], outdeg[c], ft[c], np.where(size[c] >= 3, size[c], 0), (size[c] == 2).astype(int),
                                hr_nb[c], h1[c], h2[c]])
        out.loc[g.index, NETWORK] = vals
        for aid, cc in zip(g.alert_id.to_numpy(), c):
            info = {}
            if size[cc] >= 3:
                info["ring_members"] = np.flatnonzero(lab == lab[cc])[:8].tolist()
            if h1[cc] > 0:
                nb = A[cc].indices
                info["confirmed_neighbors"] = nb[conf[nb] > 0][:5].tolist()
            if info:
                ctx[int(aid)] = info
    return out, ctx


def build_features(ds: Dataset, alerts: pd.DataFrame):
    """Return (X, ctx). X has one row per alert and exactly the columns in FEATURES."""
    cust = ds.customers.set_index("customer_id")
    c = alerts.customer_id.to_numpy()
    X = pd.DataFrame(index=alerts.index)
    for r in RULES:
        X[f"rule_{r}"] = (alerts.rule == r).astype(int)
    X["log_trigger"] = np.log1p(alerts.trigger_amount)
    X["n_evidence"] = alerts.n_evidence
    X = X.join(_evidence(ds, alerts))
    X["segment"] = cust.segment.map({"retail": 0, "sme": 1, "agent": 2}).to_numpy()[c]
    X["risk_tier"] = cust.risk_tier.map({"low": 0, "medium": 1, "high": 2}).to_numpy()[c]
    X["pep"] = cust.pep.astype(int).to_numpy()[c]
    X["kyc_pending"] = cust.kyc_pending.astype(int).to_numpy()[c]
    X["log_age_days"] = np.log1p(cust.account_age_days.to_numpy()[c])
    X["log_amt_vs_expected"] = np.log1p(alerts.trigger_amount.to_numpy() / cust.expected_monthly_volume.to_numpy()[c])
    a30, same60, tp_known, conf_day = _history(alerts, len(cust))
    X["prior_alerts_30d"], X["prior_same_rule_60d"], X["prior_tp_known"] = a30, same60, tp_known
    cum = _daily_volume(ds)
    d = alerts.alert_day.to_numpy()
    lo = np.maximum(0, d - 30)
    span = np.maximum(d - lo, 1)
    base = (cum[c, d] - cum[c, lo]) / span
    X["log_amt_vs_baseline"] = np.log1p(alerts.trigger_amount.to_numpy() / (base + 1.0))
    net, ctx = _network(ds, alerts, conf_day)
    X = X.join(net)
    return X[FEATURES].astype(float), ctx
