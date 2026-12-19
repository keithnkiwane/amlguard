"""Command line: run the pipeline, work the queue, draft SARs, verify the audit log, benchmark."""
from __future__ import annotations

import argparse
import json
import pickle
import sys

import numpy as np

from .store import OUTCOMES, CaseStore


def _db(p):
    return CaseStore(p.db)


def cmd_run(a):
    from .pipeline import run
    m = run(a.out, a.customers, a.transactions, a.days, a.seed, dashboard=not a.no_dashboard)
    m.pop("_objects", None)
    t, d = m["triage_on_test_slice"], m["dataset"]
    print(f"\nAlerts: {d['alerts']:,} ({d['real_alert_share']:.1%} real). Rules caught {d['rules_case_recall']:.0%} of laundering cases.")
    print(f"Test slice: {t['alerts']:,} alerts, ROC-AUC {m['model']['test']['roc_auc']:.3f}")
    print(f"Auto-cleared {t['false_alarms_auto_cleared']:.0%} of false alarms; {t['real_alerts_auto_cleared']} real alerts auto-cleared; "
          f"cases missed {t['cases_missed_by_autoclear']} of {t['cases_in_test']}.")
    print(f"Outputs in {a.out}/ (amlguard.db, dashboard.html, queue.csv, metrics.json, model.pkl)")


def cmd_bench(a):
    from .pipeline import run
    rows = []
    for i in range(a.seeds):
        seed = a.seed + i
        m = run(None, a.customers, a.transactions, a.days, seed, explain="queue", dashboard=False, verbose=False)
        o = m.pop("_objects")
        t, mdl = m["triage_on_test_slice"], m["model"]
        rows.append({"seed": seed, "tx": m["dataset"]["transactions"], "alerts": m["dataset"]["alerts"],
                     "roc_auc": mdl["test"]["roc_auc"], "roc_auc_no_network": mdl["roc_auc_without_network"],
                     "pr_auc": mdl["test"]["pr_auc"], "top10_recall": mdl["test"]["recall_in_top_10pct"],
                     "false_alarms_cleared": t["false_alarms_auto_cleared"], "real_alerts_cleared": t["real_alerts_auto_cleared"],
                     "real_alerts": t["real_alerts"], "cases": t["cases_in_test"], "cases_missed": t["cases_missed_by_autoclear"],
                     "seconds": sum(m["timing_seconds"].values())})
        print(rows[-1], flush=True)
    keys = ["roc_auc", "roc_auc_no_network", "pr_auc", "top10_recall", "false_alarms_cleared", "seconds"]
    summ = {k: {"mean": float(np.mean([r[k] for r in rows])), "min": float(np.min([r[k] for r in rows])), "max": float(np.max([r[k] for r in rows]))} for k in keys}
    summ["real_alerts_cleared_total"] = int(sum(r["real_alerts_cleared"] for r in rows))
    summ["real_alerts_total"] = int(sum(r["real_alerts"] for r in rows))
    summ["cases_missed_total"] = int(sum(r["cases_missed"] for r in rows))
    summ["cases_total"] = int(sum(r["cases"] for r in rows))
    print(json.dumps(summ, indent=2))
    if a.out:
        json.dump({"runs": rows, "summary": summ}, open(a.out, "w"), indent=2)


def cmd_queue(a):
    for r in _db(a).queue(a.limit, a.action):
        print(f"#{r['alert_id']:<6} {r['action']:<9} score {r['score']:.3f}  {r['rule']:<13} customer {r['customer_id']:<6} amount {r['trigger_amount']:>12,.0f}")


def cmd_show(a):
    d = _db(a).get(a.alert)
    if not d:
        sys.exit("no such alert")
    print(f"Alert #{d['alert_id']}  {d['rule']}  score {d['score']:.3f}  action {d['action']}  status {d['status']}")
    print(f"Policy flags: {', '.join(d['guards']) or 'none'}")
    e = d["explanation"]
    if e:
        print("Why it is risky:")
        for r in e["risk_reasons"]:
            print(f"  + {r['text']}  [{', '.join(x['type'] + ' ' + str(x['id']) for x in r['refs'][:4])}]")
        print("What lowers the risk:")
        for r in e["mitigating_reasons"]:
            print(f"  - {r['text']}")
    print(f"Model {d['model_version']} | policy {d['policy_version']} | input hash {d['input_hash'][:16]}")


def cmd_decide(a):
    s = _db(a)
    s.decide(a.alert, a.analyst, a.outcome, a.note)
    print(f"Recorded {a.outcome} on alert #{a.alert} by {a.analyst}.")


def cmd_reopen(a):
    _db(a).reopen(a.alert, a.analyst, a.note)
    print(f"Alert #{a.alert} returned to the queue.")


def cmd_sar(a):
    from .sar import draft_sar
    print(draft_sar(_db(a).get(a.alert)))


def cmd_verify(a):
    ok, bad = _db(a).verify_chain()
    print("Audit log intact." if ok else f"Audit log BROKEN at entry {bad}.")
    sys.exit(0 if ok else 1)


def cmd_replay(a):
    pk = pickle.load(open(a.model, "rb"))  # only load model files you created yourself
    print(json.dumps(_db(a).replay(a.alert, pk["model"], pk["features"]), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="amlguard", description="AML and fraud alert triage")
    sub = p.add_subparsers(dest="cmd", required=True)

    def data_args(s):
        s.add_argument("--customers", type=int, default=30_000)
        s.add_argument("--transactions", type=int, default=900_000)
        s.add_argument("--days", type=int, default=180)
        s.add_argument("--seed", type=int, default=7)

    s = sub.add_parser("run", help="generate data, triage alerts, write outputs"); data_args(s)
    s.add_argument("--out", default="out"); s.add_argument("--no-dashboard", action="store_true"); s.set_defaults(f=cmd_run)
    s = sub.add_parser("bench", help="repeat the run over several seeds"); data_args(s)
    s.add_argument("--seeds", type=int, default=3); s.add_argument("--out", default=None); s.set_defaults(f=cmd_bench)
    for name, fn, extra in [("queue", cmd_queue, "q"), ("show", cmd_show, "a"), ("decide", cmd_decide, "d"), ("reopen", cmd_reopen, "r"),
                            ("sar", cmd_sar, "a"), ("verify-audit", cmd_verify, ""), ("replay", cmd_replay, "m")]:
        s = sub.add_parser(name); s.add_argument("--db", default="out/amlguard.db"); s.set_defaults(f=fn)
        if extra == "q":
            s.add_argument("--limit", type=int, default=20); s.add_argument("--action", choices=["REVIEW", "ESCALATE"])
        if extra in "adrm" and extra:
            s.add_argument("--alert", type=int, required=True)
        if extra and extra in "dr":
            s.add_argument("--analyst", required=True); s.add_argument("--note", required=True)
        if extra == "d":
            s.add_argument("--outcome", choices=OUTCOMES, required=True)
        if extra == "m":
            s.add_argument("--model", default="out/model.pkl")
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
