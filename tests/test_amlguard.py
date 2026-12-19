import json
import pickle

import numpy as np
import pandas as pd
import pytest

from amlguard.datagen import Dataset, generate
from amlguard.explain import check_citations
from amlguard.features import LABEL_LAG_DAYS, _history, _network
from amlguard.policy import AUTO_CLEAR, ESCALATE, REVIEW, Thresholds, decide
from amlguard.rules import RULES, run_rules
from amlguard.store import CaseStore


def test_datagen_is_deterministic_and_has_every_typology():
    a = generate(1500, 40_000, 100, seed=5, case_rate=0.02)
    b = generate(1500, 40_000, 100, seed=5, case_rate=0.02)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    assert set(a.cases.typology) == {"structuring", "ring", "mule", "passthrough"}
    assert a.transactions.is_laundering.sum() > 0
    assert (a.transactions.tx_id.to_numpy() == np.arange(len(a.transactions))).all()


def test_rule_alerts_reference_real_transactions_and_labels_match_ground_truth(small_ds):
    alerts = run_rules(small_ds.transactions)
    assert set(alerts.rule) <= set(RULES) and len(alerts) > 100
    lab = small_ds.transactions.is_laundering.to_numpy()
    assert all(max(e) < len(small_ds.transactions) for e in alerts.evidence)
    assert (alerts.label.to_numpy() == [lab[e].max() for e in alerts.evidence]).all()
    assert 0 < alerts.label.mean() < 0.5  # most alerts are false alarms, some are real


def test_network_features_do_not_use_transactions_after_the_alert_day(small_ds):
    alerts = run_rules(small_ds.transactions)
    _, _, _, conf_day = _history(alerts, len(small_ds.customers))
    day = int(alerts.alert_day.quantile(0.7))
    sub = alerts[alerts.alert_day == day]
    full, _ = _network(small_ds, sub, conf_day)
    cut = Dataset(small_ds.customers, small_ds.transactions[small_ds.transactions.day <= day], small_ds.cases, small_ds.days)
    trunc, _ = _network(cut, sub, conf_day)
    pd.testing.assert_frame_equal(full, trunc)


def test_confirmed_case_history_respects_the_investigation_lag(small_ds):
    alerts = run_rules(small_ds.transactions)
    _, _, tp_known, _ = _history(alerts, len(small_ds.customers))
    tp = alerts[alerts.label == 1]
    for i in np.flatnonzero(tp_known)[:200]:
        a = alerts.iloc[i]
        earlier = tp[(tp.customer_id == a.customer_id) & (tp.alert_day + LABEL_LAG_DAYS <= a.alert_day)]
        assert len(earlier) >= 1


def test_end_to_end_outputs_and_sane_metrics(small_run):
    m, out = small_run
    for f in ["amlguard.db", "dashboard.html", "queue.csv", "metrics.json", "model.pkl"]:
        assert (out / f).exists(), f
    assert m["model"]["test"]["roc_auc"] > 0.75
    t = m["triage_on_test_slice"]
    assert t["auto_clear"]["alerts"] > 0 and t["escalate"]["precision"] > t["auto_clear"]["precision"]
    assert "<script" not in (out / "dashboard.html").read_text()


def test_every_explanation_cites_records_that_exist(small_run):
    m, _ = small_run
    o = m["_objects"]
    assert m["explanations"]["citation_problems"] == 0
    bad = {"headline": "x", "risk_reasons": [{"family": "size", "refs": [{"type": "tx", "id": 10**9}]}], "mitigating_reasons": []}
    assert check_citations(bad, o["ds"], o["alerts"])


def test_auto_clear_is_blocked_by_guards():
    X = pd.DataFrame({"pep": [1, 0, 0], "risk_tier": [0, 0, 0], "kyc_pending": [0, 0, 0], "hr_geo_share": [0, 0, 0],
                      "net_ring_size": [0, 0, 0], "net_conf_hop1": [0, 0, 0], "prior_tp_known": [0, 0, 1]})
    d = decide(np.array([0.001, 0.001, 0.001]), X, Thresholds(clear=0.01, escalate=0.4, target_recall=0.99))
    assert d.action.iloc[0] == REVIEW        # a PEP is never auto-cleared, whatever the score
    assert d.action.iloc[1] == AUTO_CLEAR    # no guards and a low score
    assert d.action.iloc[2] != AUTO_CLEAR    # prior confirmed case is never auto-cleared


def test_audit_log_detects_tampering_and_enforces_analyst_rules(db_copy):
    path, _ = db_copy
    store = CaseStore(str(path))
    assert store.verify_chain() == (True, None)
    q = store.queue(1)[0]["alert_id"]
    with pytest.raises(ValueError):
        store.decide(q, "", "CONFIRM", "x")
    with pytest.raises(ValueError):
        store.decide(q, "Ana", "CONFIRM", "")
    store.decide(q, "Ana", "CONFIRM", "pattern matches")
    with pytest.raises(ValueError):
        store.decide(q, "Ana", "DISMISS", "again")
    assert store.verify_chain()[0]
    store.db.execute("UPDATE audit_log SET payload_json='{}' WHERE seq=3")
    ok, bad = store.verify_chain()
    assert not ok and bad == 3


def test_auto_cleared_alerts_can_be_reopened_and_replayed(db_copy):
    path, out = db_copy
    store = CaseStore(str(path))
    cleared = store.db.execute("SELECT alert_id FROM decisions WHERE status='CLEARED_AUTO' LIMIT 1").fetchone()[0]
    store.reopen(cleared, "Ana", "second look")
    assert store.get(cleared)["status"] == "OPEN"
    pk = pickle.load(open(out / "model.pkl", "rb"))
    r = store.replay(store.queue(1)[0]["alert_id"], pk["model"], pk["features"])
    assert r["match"] and r["input_hash_ok"]


def test_sar_draft_is_marked_as_draft_and_lists_evidence(db_copy):
    from amlguard.sar import draft_sar
    path, _ = db_copy
    store = CaseStore(str(path))
    text = draft_sar(store.get(store.queue(1, "ESCALATE")[0]["alert_id"]))
    assert text.startswith("DRAFT SUSPICIOUS ACTIVITY REPORT - NOT FILED")
    assert "Evidence" in text and "Analyst:" in text
