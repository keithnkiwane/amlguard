"""Case store: SQLite tables for alerts, triage decisions and analyst outcomes, plus an audit log.

The audit log is append-only and hash-chained: each entry's hash covers the previous entry's hash,
so editing or deleting any row breaks verification from that point on. Every decision stores the
exact feature values, thresholds, model and policy versions it used, so any alert can be replayed.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts(
  alert_id INTEGER PRIMARY KEY, rule TEXT, customer_id INTEGER, alert_day INTEGER,
  trigger_amount REAL, evidence_json TEXT, customer_json TEXT, detail_json TEXT);
CREATE TABLE IF NOT EXISTS decisions(
  alert_id INTEGER PRIMARY KEY, score REAL, action TEXT, guards_json TEXT, explanation_json TEXT,
  features_json TEXT, thresholds_json TEXT, model_version TEXT, policy_version TEXT, input_hash TEXT,
  status TEXT, final_outcome TEXT, final_by TEXT, final_note TEXT, final_at TEXT);
CREATE TABLE IF NOT EXISTS audit_log(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, actor TEXT, event TEXT, alert_id INTEGER,
  payload_json TEXT, prev_hash TEXT, hash TEXT);
"""
OUTCOMES = ("CONFIRM", "DISMISS", "ESCALATE_TO_MLRO")
GENESIS = "0" * 64


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(prev: str, ts: str, actor: str, event: str, alert_id, payload: str) -> str:
    body = json.dumps([prev, ts, actor, event, alert_id, payload], separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def input_hash(features: dict, thresholds: dict, model_version: str, policy_version: str) -> str:
    body = json.dumps([features, thresholds, model_version, policy_version], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


class CaseStore:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---- audit log -------------------------------------------------------------------------
    def _last_hash(self) -> str:
        r = self.db.execute("SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        return r["hash"] if r else GENESIS

    def audit(self, actor: str, event: str, alert_id: int | None, payload: dict, commit: bool = True) -> str:
        ts, prev, body = _now(), self._last_hash(), json.dumps(payload, sort_keys=True, default=str)
        h = _hash(prev, ts, actor, event, alert_id, body)
        self.db.execute("INSERT INTO audit_log(ts,actor,event,alert_id,payload_json,prev_hash,hash) VALUES(?,?,?,?,?,?,?)",
                        (ts, actor, event, alert_id, body, prev, h))
        if commit:
            self.db.commit()
        return h

    def verify_chain(self) -> tuple[bool, int | None]:
        prev = GENESIS
        for r in self.db.execute("SELECT * FROM audit_log ORDER BY seq"):
            if r["prev_hash"] != prev or r["hash"] != _hash(prev, r["ts"], r["actor"], r["event"], r["alert_id"], r["payload_json"]):
                return False, r["seq"]
            prev = r["hash"]
        return True, None

    # ---- loading ---------------------------------------------------------------------------
    def load(self, alerts, decisions, explanations, features, thresholds, model_version, policy_version, ds=None):
        """alerts/decisions: DataFrames indexed alike. explanations/features: dict alert_pos -> dict.
        ds (optional) lets the store keep the customer profile and evidence rows needed for SAR drafts."""
        th = thresholds.as_dict()
        cust = ds.customers.set_index("customer_id") if ds is not None else None
        for pos, d in decisions.iterrows():
            a = alerts.loc[pos]
            aid = int(a.alert_id)
            cj = dj = None
            if ds is not None:
                cj = json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in cust.loc[a.customer_id].items()})
                t = ds.transactions.loc[list(a.evidence)[:40], ["tx_id", "ts", "src", "dst", "amount", "channel"]]
                dj = json.dumps([{**r, "ts": str(r["ts"]), "tx_id": int(r["tx_id"]), "src": int(r["src"]), "dst": int(r["dst"])} for r in t.to_dict("records")])
            self.db.execute("INSERT OR REPLACE INTO alerts VALUES(?,?,?,?,?,?,?,?)",
                            (aid, a.rule, int(a.customer_id), int(a.alert_day), float(a.trigger_amount), json.dumps([int(t) for t in a.evidence]), cj, dj))
            f = features[pos]
            cleared = d.action == "AUTO_CLEAR"
            self.db.execute("INSERT OR REPLACE INTO decisions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (aid, float(d.score), d.action, json.dumps(list(d.guards)), json.dumps(explanations.get(pos)),
                             json.dumps(f), json.dumps(th), model_version, policy_version,
                             input_hash(f, th, model_version, policy_version),
                             "CLEARED_AUTO" if cleared else "OPEN", None, None, None, None))
            self.audit("amlguard", "AUTO_CLEARED" if cleared else "TRIAGED", aid,
                       {"score": round(float(d.score), 6), "action": d.action, "guards": list(d.guards)}, commit=False)
        self.db.commit()

    # ---- analyst workflow ------------------------------------------------------------------
    def queue(self, limit: int = 20, action: str | None = None):
        q = "SELECT d.alert_id,d.score,d.action,a.rule,a.customer_id,a.alert_day,a.trigger_amount FROM decisions d JOIN alerts a USING(alert_id) WHERE d.status='OPEN'"
        args: list = []
        if action:
            q += " AND d.action=?"
            args.append(action)
        q += " ORDER BY d.score DESC LIMIT ?"
        return [dict(r) for r in self.db.execute(q, args + [limit])]

    def get(self, alert_id: int) -> dict | None:
        r = self.db.execute("SELECT d.*, a.rule, a.customer_id, a.alert_day, a.trigger_amount, a.evidence_json, a.customer_json, a.detail_json FROM decisions d JOIN alerts a USING(alert_id) WHERE alert_id=?", (alert_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["explanation"] = json.loads(d["explanation_json"]) if d["explanation_json"] else None
        d["guards"] = json.loads(d["guards_json"])
        d["customer"] = json.loads(d["customer_json"]) if d["customer_json"] else None
        d["evidence_detail"] = json.loads(d["detail_json"]) if d["detail_json"] else []
        return d

    def decide(self, alert_id: int, analyst: str, outcome: str, note: str) -> None:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        if not analyst.strip() or not note.strip():
            raise ValueError("analyst name and a written note are required")
        cur = self.get(alert_id)
        if cur is None:
            raise KeyError(alert_id)
        if cur["status"] == "CLOSED":
            raise ValueError("alert already closed")
        self.db.execute("UPDATE decisions SET status='CLOSED', final_outcome=?, final_by=?, final_note=?, final_at=? WHERE alert_id=?",
                        (outcome, analyst, note, _now(), alert_id))
        self.audit(analyst, "ANALYST_" + outcome, alert_id, {"note": note, "model_action": cur["action"], "score": cur["score"]})

    def reopen(self, alert_id: int, analyst: str, note: str) -> None:
        """A human can pull any auto-cleared alert back into the queue."""
        cur = self.get(alert_id)
        if cur is None or cur["status"] != "CLEARED_AUTO":
            raise ValueError("only auto-cleared alerts can be reopened")
        self.db.execute("UPDATE decisions SET status='OPEN', action='REVIEW' WHERE alert_id=?", (alert_id,))
        self.audit(analyst, "REOPENED", alert_id, {"note": note})

    def replay(self, alert_id: int, model, features) -> dict:
        """Re-score from the stored feature values. A match shows the stored decision is reproducible."""
        import pandas as pd
        cur = self.get(alert_id)
        f = json.loads(cur["features_json"])
        s = float(model.predict_proba(pd.DataFrame([f])[features])[:, 1][0])
        th = json.loads(cur["thresholds_json"])
        same_hash = input_hash(f, th, cur["model_version"], cur["policy_version"]) == cur["input_hash"]
        return {"stored_score": cur["score"], "replayed_score": s, "match": abs(s - cur["score"]) < 1e-9, "input_hash_ok": same_hash}
