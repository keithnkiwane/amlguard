"""End-to-end run: data -> rules -> features -> model -> policy -> explanations -> case store -> report."""
from __future__ import annotations

import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from . import POLICY_VERSION
from .datagen import Dataset, generate
from .explain import Explainer, baseline, check_citations, family_effects
from .features import FEATURES, build_features
from .policy import AUTO_CLEAR, ESCALATE, REVIEW, decide, fit_thresholds
from .rules import run_rules
from .scoring import MODEL_VERSION, evaluate, network_ablation, score, time_split, train
from .store import CaseStore

CAVEATS = [
    "All data is synthetic. Numbers show how the system behaves on a generated world, not on a real bank.",
    "The test slice holds the newest 25% of alerts and a small number of cases, so single-run results are noisy. Use `amlguard bench` for ranges across seeds.",
    "Rules in this demo miss some real cases (stealthy ones). Triage cannot recover cases no rule alerted on.",
    "Production use needs validation on the institution's own labelled alerts, model-risk sign-off and load testing.",
]


def _policy_report(a_te: pd.DataFrame, dec: pd.DataFrame) -> dict:
    y = a_te.label.to_numpy()
    act = dec.action.to_numpy()
    out = {"alerts": int(len(y)), "real_alerts": int(y.sum())}
    for name in (AUTO_CLEAR, REVIEW, ESCALATE):
        m = act == name
        out[name.lower()] = {"alerts": int(m.sum()), "real": int(y[m].sum()), "precision": float(y[m].mean()) if m.any() else 0.0}
    cl = act == AUTO_CLEAR
    neg = (1 - y).sum()
    out["share_of_alerts_needing_a_human"] = float(1 - cl.mean())
    out["false_alarms_auto_cleared"] = float(((1 - y)[cl].sum()) / neg) if neg else 0.0
    out["real_alerts_auto_cleared"] = int(y[cl].sum())
    cases = set(a_te[a_te.label == 1].case_id)
    kept = set(a_te[(~cl) & (a_te.label == 1)].case_id)
    out["cases_in_test"] = len(cases)
    out["cases_missed_by_autoclear"] = len(cases - kept)
    return out


def run(out_dir: str | None = "out", n_customers=30_000, n_tx=900_000, days=180, seed=7,
        explain: str = "all", dashboard: bool = True, ds: Dataset | None = None, verbose: bool = True) -> dict:
    T = {}
    log = (lambda m: print(m, flush=True)) if verbose else (lambda m: None)
    t0 = time.time()

    def tick(name):
        T[name] = round(time.time() - t0 - sum(T.values()), 2)
        log(f"  {name}: {T[name]}s")

    ds = ds or generate(n_customers, n_tx, days, seed)
    tick("generate_data")
    alerts = run_rules(ds.transactions)
    tick("rules")
    X, ctx = build_features(ds, alerts)
    tick("features")
    y = alerts.label.to_numpy()
    tr, va, te = time_split(alerts)
    model = train(X[tr], y[tr], seed=seed)
    s = score(model, X)
    tick("train_and_score")
    th = fit_thresholds(y[va], s[va], target_recall=0.99)
    a_te, X_te = alerts[te], X[te]
    dec = decide(s[te], X_te, th)
    tick("policy")

    base = baseline(X[tr])
    eff = family_effects(model, X_te, base)
    ex = Explainer(ds, alerts, ctx)
    keep = dec.index if explain == "all" else dec.index[dec.action != AUTO_CLEAR].union(dec.index[dec.action == AUTO_CLEAR][:300])
    expl = {int(p): ex.explain(int(p), X_te, eff) for p in keep}
    problems = [pr for e in expl.values() for pr in check_citations(e, ds, alerts)]
    tick("explain")

    cases = ds.cases
    caught = set(alerts[alerts.label == 1].case_id)
    cases = cases.assign(caught=cases.case_id.isin(caught))
    metrics = {
        "dataset": {"customers": len(ds.customers), "transactions": len(ds.transactions), "days": ds.days,
                    "laundering_cases": len(cases), "alerts": len(alerts), "real_alert_share": float(y.mean()),
                    "rules_case_recall": float(cases.caught.mean()),
                    "rules_case_recall_stealthy": float(cases[cases.stealth].caught.mean()) if cases.stealth.any() else None},
        "model": {"version": MODEL_VERSION, "test": evaluate(y[te], s[te]), **network_ablation(X, y, tr, te, seed)},
        "thresholds": th.as_dict(),
        "policy_version": POLICY_VERSION,
        "triage_on_test_slice": _policy_report(a_te, dec),
        "explanations": {"explained": len(expl), "citation_problems": len(problems)},
        "timing_seconds": T,
        "caveats": CAVEATS,
    }
    feats = {int(p): {k: float(v) for k, v in X.loc[p].items()} for p in dec.index}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        db = os.path.join(out_dir, "amlguard.db")
        if os.path.exists(db):
            os.remove(db)
        store = CaseStore(db)
        store.load(alerts, dec, expl, feats, th, MODEL_VERSION, POLICY_VERSION, ds=ds)
        store.db.close()
        with open(os.path.join(out_dir, "model.pkl"), "wb") as f:
            pickle.dump({"model": model, "features": FEATURES, "baseline": base, "thresholds": th.as_dict()}, f)
        q = dec[dec.action != AUTO_CLEAR].join(alerts[["alert_id", "rule", "customer_id", "alert_day", "trigger_amount"]])
        q["headline"] = [expl[int(p)]["headline"] for p in q.index]
        q.sort_values("score", ascending=False).drop(columns="guards").to_csv(os.path.join(out_dir, "queue.csv"), index=False)
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        if dashboard:
            from .dashboard import build_dashboard
            build_dashboard(os.path.join(out_dir, "dashboard.html"), metrics, ds, alerts, dec, expl, ctx)
    tick("write_outputs")
    metrics["timing_seconds"] = T
    metrics["_objects"] = {"ds": ds, "alerts": alerts, "X": X, "ctx": ctx, "model": model, "dec": dec, "expl": expl, "th": th, "te": te}
    return metrics
