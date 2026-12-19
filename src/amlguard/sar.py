"""Draft a suspicious activity report narrative from the case evidence.

The draft is built from facts in the case store. It is always marked as a draft: a named analyst
must verify it and approve it before anything is filed. An optional `narrator` callable (for
example an LLM wrapper) can rewrite the text, but the evidence table and the draft marking stay.
"""
from __future__ import annotations

import pandas as pd

from .datagen import START

TYPOLOGY = {
    "STRUCTURING": "structuring of cash deposits below the reporting threshold",
    "PASS_THROUGH": "rapid movement of funds with little retained balance",
    "FAN_IN": "collection of funds from many senders (possible mule account)",
    "HIGH_RISK_GEO": "transfers to a high-risk jurisdiction",
    "LARGE_TX": "large transaction out of line with the customer profile",
    "VELOCITY": "sudden spike in activity against the customer's own history",
}


def draft_sar(rec: dict, narrator=None) -> str:
    """`rec` is the dict returned by CaseStore.get(alert_id)."""
    ev = rec["evidence_detail"]
    if not ev or not rec["customer"]:
        raise ValueError("this store was loaded without evidence details; reload with ds=")
    c = rec["customer"]
    day = (START + pd.Timedelta(days=int(rec["alert_day"]))).date()
    total = sum(t["amount"] for t in ev)
    times = sorted(t["ts"] for t in ev)
    lines = [
        "DRAFT SUSPICIOUS ACTIVITY REPORT - NOT FILED - REQUIRES ANALYST APPROVAL",
        f"Alert {rec['alert_id']} | rule {rec['rule']} | alert date {day} | risk score {rec['score']:.3f}",
        f"Subject: customer {rec['customer_id']} ({c['segment']}, {c['home_country']}, KYC risk tier {c['risk_tier']}"
        f"{', PEP' if c['pep'] else ''}{', KYC pending' if c['kyc_pending'] else ''}, account age {c['account_age_days']} days)",
        "",
        "Summary of activity",
        f"{len(ev)} transaction(s) totalling {total:,.2f} between {times[0][:16]} and {times[-1][:16]}.",
        f"Pattern consistent with {TYPOLOGY[rec['rule']]}.",
        "",
        "Indicators",
    ]
    for r in (rec["explanation"] or {}).get("risk_reasons", []):
        refs = ", ".join(f"{x['type']} {x['id']}" for x in r["refs"][:4])
        lines.append(f"- {r['text']} [{refs}]")
    if rec["guards"]:
        lines.append("- Policy flags: " + ", ".join(rec["guards"]))
    lines += ["", "Evidence", "tx_id | time | amount | channel | from | to"]
    for t in ev[:15]:
        lines.append(f"{t['tx_id']} | {t['ts'][:16]} | {t['amount']:,.2f} | {t['channel']} | {t['src']} | {t['dst']}")
    if len(ev) > 15:
        lines.append(f"... and {len(ev) - 15} more transaction(s) in the case file")
    lines += ["", "Analyst: ____________   Decision: ____________   Date: ____________"]
    text = "\n".join(lines)
    return narrator(text) if narrator else text
