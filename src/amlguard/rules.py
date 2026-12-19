"""Rule-based transaction monitoring: the noisy alert source that AMLGuard triages.

These are the kind of fixed-threshold rules a bank already runs. They catch most real cases but
raise many false alarms. Each alert lists the transaction ids that triggered it (its evidence).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .datagen import HIGH_RISK

RULES = ["LARGE_TX", "STRUCTURING", "VELOCITY", "PASS_THROUGH", "FAN_IN", "HIGH_RISK_GEO"]


@dataclass(frozen=True)
class RuleConfig:
    reporting_threshold: float = 10_000.0
    structuring_low: float = 8_000.0
    structuring_count: int = 3
    structuring_hours: float = 72.0
    velocity_min_events: int = 8
    velocity_x_baseline: float = 3.0
    velocity_min_volume: float = 30_000.0
    velocity_x_volume: float = 6.0
    passthrough_min_in: float = 3_000.0
    passthrough_band: tuple = (0.8, 1.2)
    fan_in_senders: int = 6
    geo_min_amount: float = 1_000.0
    evidence_cap: int = 40


def _events(tx: pd.DataFrame) -> pd.DataFrame:
    """One row per (customer, transaction) from the customer's point of view."""
    cols = ["tx_id", "ts", "day", "amount", "channel", "dst_country"]
    out = tx[(tx.src >= 0)][cols + ["src", "dst"]].rename(columns={"src": "customer", "dst": "cp"})
    out["direction"] = "out"
    inn = tx[(tx.dst >= 0)][cols + ["dst", "src"]].rename(columns={"dst": "customer", "src": "cp"})
    inn["direction"] = "in"
    return pd.concat([out, inn], ignore_index=True)


def _collect(ev: pd.DataFrame, keys: pd.DataFrame, by: list[str], cap: int) -> pd.Series:
    m = keys[by].merge(ev[by + ["tx_id"]], on=by)
    return m.groupby(by).tx_id.apply(lambda s: s.tolist()[:cap])


def run_rules(tx: pd.DataFrame, cfg: RuleConfig = RuleConfig()) -> pd.DataFrame:
    ev = _events(tx)
    out: list[pd.DataFrame] = []
    day_of = tx.day.to_numpy()

    def emit(rule, customers, evidence):
        out.append(pd.DataFrame({"rule": rule, "customer_id": np.asarray(customers, dtype=int), "evidence": list(evidence)}))

    # 1. one large transaction (sender side, or any cash deposit)
    big = ev[((ev.direction == "out") | (ev.channel == "cash_in")) & (ev.amount >= cfg.reporting_threshold)]
    emit("LARGE_TX", big.customer, [[t] for t in big.tx_id])

    # 2. structuring: >=3 near-threshold cash deposits inside 72h
    dep = ev[(ev.channel == "cash_in") & (ev.amount >= cfg.structuring_low) & (ev.amount < cfg.reporting_threshold)]
    dep = dep.sort_values(["customer", "ts"])
    cs, ev_s = [], []
    for c, g in dep.groupby("customer"):
        if len(g) < cfg.structuring_count:
            continue
        t = g.ts.to_numpy().astype("datetime64[s]").astype("int64") / 3600.0
        ids = g.tx_id.to_numpy()
        i = 0
        for j in range(len(g)):
            while t[j] - t[i] > cfg.structuring_hours:
                i += 1
            if j - i + 1 >= cfg.structuring_count:
                cs.append(c); ev_s.append(ids[i : j + 1].tolist())
                i = j + 1
    emit("STRUCTURING", cs, ev_s)

    # 3. velocity: a day far above the customer's own history
    d = ev.groupby(["customer", "day"]).agg(n=("tx_id", "size"), vol=("amount", "sum")).reset_index().sort_values(["customer", "day"])
    g = d.groupby("customer")
    d["base_n"] = g.n.transform(lambda s: s.shift().expanding().mean())
    d["base_v"] = g.vol.transform(lambda s: s.shift().expanding().mean())
    d["prior_days"] = g.cumcount()
    f = d[(d.prior_days >= 5) & (((d.n >= cfg.velocity_min_events) & (d.n >= cfg.velocity_x_baseline * d.base_n))
                           | ((d.vol >= cfg.velocity_min_volume) & (d.vol >= cfg.velocity_x_volume * d.base_v)))]
    emit("VELOCITY", f.customer, _collect(ev, f, ["customer", "day"], cfg.evidence_cap).reindex(pd.MultiIndex.from_frame(f[["customer", "day"]])).tolist())

    # 4. pass-through: money in and almost the same amount out on the same day
    io = ev.assign(i=np.where(ev.direction == "in", ev.amount, 0.0), o=np.where(ev.direction == "out", ev.amount, 0.0))
    io = io.groupby(["customer", "day"])[["i", "o"]].sum().reset_index()
    lo, hi = cfg.passthrough_band
    f = io[(io.i >= cfg.passthrough_min_in) & (io.o >= lo * io.i) & (io.o <= hi * io.i)]
    emit("PASS_THROUGH", f.customer, _collect(ev, f, ["customer", "day"], cfg.evidence_cap).reindex(pd.MultiIndex.from_frame(f[["customer", "day"]])).tolist())

    # 5. fan-in: many distinct senders inside a two-day bucket
    inb = ev[(ev.direction == "in") & (ev.channel == "transfer")].assign(bucket=lambda x: x.day // 2)
    k = inb.groupby(["customer", "bucket"]).cp.nunique().reset_index(name="senders")
    f = k[k.senders >= cfg.fan_in_senders]
    emit("FAN_IN", f.customer, _collect(inb, f, ["customer", "bucket"], 60).reindex(pd.MultiIndex.from_frame(f[["customer", "bucket"]])).tolist())

    # 6. large transfer to a high-risk jurisdiction
    geo = ev[(ev.direction == "out") & ev.dst_country.isin(HIGH_RISK) & (ev.amount >= cfg.geo_min_amount)]
    emit("HIGH_RISK_GEO", geo.customer, [[t] for t in geo.tx_id])

    alerts = pd.concat(out, ignore_index=True)
    alerts = alerts[alerts.evidence.map(len) > 0].reset_index(drop=True)
    amt, lab, case = tx.amount.to_numpy(), tx.is_laundering.to_numpy(), tx.case_id.to_numpy()
    alerts["alert_day"] = alerts.evidence.map(lambda e: int(day_of[e].max()))
    alerts["n_evidence"] = alerts.evidence.map(len)
    alerts["trigger_amount"] = alerts.evidence.map(lambda e: float(amt[e].sum()))
    alerts["label"] = alerts.evidence.map(lambda e: int(lab[e].max()))
    alerts["case_id"] = alerts.evidence.map(lambda e: int(case[e].max()))
    alerts = alerts.sort_values(["alert_day", "customer_id", "rule"], kind="stable").reset_index(drop=True)
    alerts.insert(0, "alert_id", np.arange(len(alerts)))
    return alerts
