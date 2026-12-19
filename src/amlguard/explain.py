"""Explanations: every reason is computed from data and cites the records it rests on.

How it works: for each alert we replace one group of features at a time with a typical value and
measure how far the score drops. Groups that push the score up become "risk reasons", groups that
pull it down become "mitigating reasons". The sentence for each reason is built from the alert's
own numbers, never from free text, and carries references (tx, customer, alert, kyc) that resolve
to real records. `check_citations` verifies that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datagen import HIGH_RISK, Dataset
from .features import FEATURES

FAMILIES = {
    "structuring": ["near_threshold_share", "cash_share"],
    "size": ["log_trigger", "log_max_amount"],
    "vs_profile": ["log_amt_vs_expected", "log_amt_vs_baseline"],
    "counterparties": ["n_counterparties", "n_evidence"],
    "speed": ["span_hours", "out_in_ratio"],
    "geo": ["hr_geo_share"],
    "kyc": ["segment", "risk_tier", "pep", "kyc_pending", "log_age_days"],
    "history": ["prior_alerts_30d", "prior_same_rule_60d"],
    "prior_case": ["prior_tp_known"],
    "ring": ["net_ring_size", "net_pair_cycle"],
    "exposure": ["net_conf_hop1", "net_conf_hop2"],
    "flow": ["net_flow_through", "net_in_deg", "net_out_deg"],
    "neighbour_risk": ["net_hr_nb_share"],
}
MIN_EFFECT = 0.35  # change in log-odds; avoids saturation near scores of 0 and 1


def baseline(X_train: pd.DataFrame) -> pd.Series:
    return X_train[FEATURES].median()


def family_effects(model, X: pd.DataFrame, base: pd.Series) -> pd.DataFrame:
    """Log-odds drop when each feature group is replaced by its typical value (positive = adds risk)."""
    s0 = model.decision_function(X[FEATURES])
    out = {}
    for fam, cols in FAMILIES.items():
        Xp = X[FEATURES].copy()
        for c in cols:
            Xp[c] = base[c]
        out[fam] = s0 - model.decision_function(Xp)
    return pd.DataFrame(out, index=X.index)


def _m(x):
    return f"{x:,.0f}"


class Explainer:
    def __init__(self, ds: Dataset, alerts: pd.DataFrame, ctx: dict):
        self.tx, self.cust, self.alerts, self.ctx = ds.transactions, ds.customers.set_index("customer_id"), alerts, ctx
        self.by_cust = {c: g for c, g in alerts.groupby("customer_id")}
        self.amt, self.dc = self.tx.amount.to_numpy(), self.tx.dst_country.to_numpy()

    def _prior(self, row, days, same_rule=False):
        g = self.by_cust.get(row.customer_id)
        if g is None:
            return []
        m = (g.alert_day < row.alert_day) & (g.alert_day >= row.alert_day - days)
        if same_rule:
            m &= g.rule == row.rule
        return g[m].alert_id.tolist()

    def _prior_case(self, row):
        g = self.by_cust.get(row.customer_id)
        if g is None:
            return []
        return g[(g.label == 1) & (g.alert_day + 14 <= row.alert_day)].alert_id.tolist()

    def reason(self, fam: str, effect: float, row, x) -> dict | None:
        up = effect > 0
        c = self.cust.loc[row.customer_id]
        ev = list(row.evidence)
        tx_refs = [{"type": "tx", "id": int(t)} for t in ev[:6]]
        text, refs = None, tx_refs
        if fam == "structuring" and up and x.near_threshold_share > 0:
            k = int(round(x.near_threshold_share * len(ev)))
            text = f"{k} cash deposits of 8,000 to 9,999 within {x.span_hours:.0f} hours, just under the 10,000 reporting line"
        elif fam == "size":
            amt = self.amt[ev]
            top = [ev[i] for i in np.argsort(-amt)[:3]]
            refs = [{"type": "tx", "id": int(t)} for t in top]
            text = (f"Total of {_m(row.trigger_amount)} across {len(ev)} transaction(s), the largest {_m(amt.max())}" if up
                    else f"Amount of {_m(row.trigger_amount)} is modest")
        elif fam == "vs_profile":
            exp = c.expected_monthly_volume
            refs = tx_refs[:3] + [{"type": "kyc", "id": int(row.customer_id), "field": "expected_monthly_volume"}]
            text = (f"Alert amount is {row.trigger_amount / exp:.1f}x this customer's expected monthly volume of {_m(exp)}" if up
                    else f"Alert amount is within the customer's normal range (expected monthly volume {_m(exp)})")
        elif fam == "counterparties" and up:
            text = f"{int(x.n_counterparties)} different counterparties inside the alert window"
        elif fam == "speed" and up:
            if x.out_in_ratio > 0.5:
                text = f"Money out was {x.out_in_ratio:.0%} of money in, all within {x.span_hours:.0f} hours"
            else:
                text = f"Activity compressed into {x.span_hours:.0f} hours"
        elif fam == "geo" and up and x.hr_geo_share > 0:
            hr = [(t, c) for t, c in zip(ev, self.dc[ev]) if c in HIGH_RISK]
            refs = [{"type": "tx", "id": int(t)} for t, _ in hr[:6]]
            text = f"Transfer to a high-risk jurisdiction ({', '.join(sorted({c for _, c in hr}))})"
        elif fam == "kyc":
            refs = [{"type": "kyc", "id": int(row.customer_id), "field": f} for f in ("risk_tier", "pep", "kyc_pending", "account_age_days")]
            if up:
                flags = []
                if c.risk_tier == "high": flags.append("high KYC risk tier")
                if c.pep: flags.append("politically exposed person")
                if c.kyc_pending: flags.append("KYC not completed")
                if c.account_age_days < 180: flags.append(f"account only {c.account_age_days} days old")
                text = ("Customer profile: " + ", ".join(flags)) if flags else None
            else:
                text = f"Established customer: account {c.account_age_days / 365:.1f} years old, {c.risk_tier} risk tier, KYC complete"
        elif fam == "history":
            ids = self._prior(row, 60, same_rule=not up) if not up else self._prior(row, 30)
            refs = [{"type": "alert", "id": int(a)} for a in ids[:5]]
            if up and ids:
                text = f"{len(ids)} other alert(s) on this customer in the last 30 days"
            elif not up and ids and not self._prior_case(row):
                text = f"The same pattern was raised {len(ids)} time(s) in the last 60 days, with no confirmed case"
        elif fam == "prior_case" and up:
            ids = self._prior_case(row)
            refs = [{"type": "alert", "id": int(a)} for a in ids[:3]]
            text = f"Customer already has {len(ids)} confirmed case alert(s) on record" if ids else None
        elif fam == "ring":
            mem = self.ctx.get(int(row.alert_id), {}).get("ring_members", [])
            if up and mem:
                refs = [{"type": "customer", "id": int(m)} for m in mem]
                text = f"Part of a circular money flow among {len(mem)} accounts in the last 30 days"
            elif not up:
                refs, text = [{"type": "customer", "id": int(row.customer_id)}], "No circular money flow involving this customer in the last 30 days"
        elif fam == "exposure":
            nb = self.ctx.get(int(row.alert_id), {}).get("confirmed_neighbors", [])
            if up and nb:
                refs = [{"type": "customer", "id": int(m)} for m in nb]
                text = f"Directly linked to {len(nb)} account(s) from confirmed cases"
            elif up:
                refs, text = [{"type": "customer", "id": int(row.customer_id)}], "Two steps away from accounts in confirmed cases"
            else:
                refs, text = [{"type": "customer", "id": int(row.customer_id)}], "No links to accounts from confirmed cases"
        elif fam == "flow" and up and x.net_flow_through > 0.5:
            refs = [{"type": "customer", "id": int(row.customer_id)}]
            text = f"{x.net_flow_through:.0%} of money received in the last 30 days was sent onward"
        elif fam == "neighbour_risk" and up and x.net_hr_nb_share > 0:
            refs = [{"type": "customer", "id": int(row.customer_id)}]
            text = f"{x.net_hr_nb_share:.0%} of this customer's counterparties are high-risk or PEP customers"
        if text is None:
            return None
        return {"family": fam, "effect": "raises risk" if up else "lowers risk", "weight": round(float(abs(effect)), 2),
                "text": text, "refs": refs}

    def explain(self, alert_pos: int, X: pd.DataFrame, eff: pd.DataFrame, top_up: int = 3, top_down: int = 2) -> dict:
        row, x, e = self.alerts.loc[alert_pos], X.loc[alert_pos], eff.loc[alert_pos]
        ups = [self.reason(f, v, row, x) for f, v in e.sort_values(ascending=False).items() if v >= MIN_EFFECT]
        downs = [self.reason(f, v, row, x) for f, v in e.sort_values().items() if v <= -MIN_EFFECT]
        ups, downs = [r for r in ups if r][:top_up], [r for r in downs if r][:top_down]
        lead = ups[0]["text"] if ups else (downs[0]["text"] if downs else f"Rule {row.rule} fired with no strong supporting signals")
        return {"headline": lead, "risk_reasons": ups, "mitigating_reasons": downs}


def check_citations(expl: dict, ds: Dataset, alerts: pd.DataFrame) -> list[str]:
    """Return a list of problems; empty means every cited record exists."""
    problems = []
    n_tx, n_c, n_a = len(ds.transactions), len(ds.customers), len(alerts)
    for r in expl["risk_reasons"] + expl["mitigating_reasons"]:
        if not r["refs"]:
            problems.append(f"{r['family']}: no references")
        for ref in r["refs"]:
            ok = {"tx": 0 <= ref["id"] < n_tx, "customer": 0 <= ref["id"] < n_c, "kyc": 0 <= ref["id"] < n_c,
                  "alert": 0 <= ref["id"] < n_a}.get(ref["type"], False)
            if not ok:
                problems.append(f"{r['family']}: bad reference {ref}")
    return problems
