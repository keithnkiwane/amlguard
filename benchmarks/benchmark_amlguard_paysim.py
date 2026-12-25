"""AMLGuard alert triage on the public PaySim mobile-money dataset (labeled fraud transactions).

Source : PaySim (Lopez-Rojas et al.), public mirror on Hugging Face
         https://huggingface.co/datasets/theman10/paysim (paysim.csv, MIT licence)
Slice  : a seeded random sample (seed 20261219) of SAMPLE_ACCOUNTS originating accounts, keeping EVERY
         transaction over the full simulation (steps 1..743, about 31 days) in which a sampled account is the
         sender or the receiver, plus the accounts on the other side. Fraud is labeled per transaction (isFraud), so a sampled account keeps
         its own fraud labels. The sample keeps the run lean; the file itself is the full public PaySim file.

Mapping onto AMLGuard's two input tables (unchanged pipeline: rules -> features -> model -> policy):
  nameOrig / nameDest  -> dense integer customer ids (merchants 'M...' are accounts too)
  step (hour)          -> ts = 2026-01-01 + step hours; day = (step - 1) // 24
  type TRANSFER        -> channel 'transfer'
  type CASH_IN         -> channel 'cash_in'
  type CASH_OUT        -> channel 'cash_out'
  type PAYMENT / DEBIT -> channel 'payment' (kept, but not counted as cash or as a transfer edge)
  dst_country          -> '' (PaySim has no country; the high-risk-geography rule therefore never fires)
  isFraud              -> is_laundering label; case_id = fraud transactions grouped by originating account
  customers            -> PaySim has no KYC profile, so every account gets the same neutral profile
                          (segment retail, risk_tier low, pep 0, kyc_pending 0, account_age_days 365,
                          expected_monthly_volume = median for retail in the generator, 600).
                          Profile-based guards (PEP, high tier, KYC pending) therefore cannot fire.
Rule thresholds, model settings and policy are the repository defaults; nothing is tuned.

Run from the repository root (after `bash benchmarks/download_data.sh`):
  python benchmarks/benchmark_amlguard_paysim.py

Reads `benchmarks/data/paysim.csv` (generated, not committed). Writes generated outputs to
`benchmarks/results/` (not committed). The committed snapshot is `benchmarks/amlguard_paysim_results.json`.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE  # benchmarks/data/ and benchmarks/results/ live next to this script
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from amlguard.datagen import Dataset  # noqa: E402
from amlguard.pipeline import run  # noqa: E402

SAMPLE_ACCOUNTS = 40000
SEED = 20261219
SRC = "https://huggingface.co/datasets/theman10/paysim"
CHANNEL = {"TRANSFER": "transfer", "CASH_IN": "cash_in", "CASH_OUT": "cash_out", "PAYMENT": "payment", "DEBIT": "payment"}


def load():
    d = pd.read_csv(ROOT / "data" / "paysim.csv")
    file_rows = len(d)
    origs = np.sort(d.nameOrig.unique())
    chosen = set(np.random.default_rng(SEED).choice(origs, SAMPLE_ACCOUNTS, replace=False).tolist())
    d = d[d.nameOrig.isin(chosen) | d.nameDest.isin(chosen)].reset_index(drop=True)
    names = pd.Index(pd.unique(pd.concat([d.nameOrig, d.nameDest], ignore_index=True)))
    ids = pd.Series(np.arange(len(names)), index=names)
    tx = pd.DataFrame({
        "ts": pd.Timestamp("2026-01-01") + pd.to_timedelta(d.step - 1, unit="h"),
        "src": d.nameOrig.map(ids).astype(int), "dst": d.nameDest.map(ids).astype(int),
        "amount": d.amount.astype(float), "channel": d.type.map(CHANNEL),
        "dst_country": "",
    })
    tx["is_laundering"] = d.isFraud.astype(int)
    fraud_orig = d.nameOrig.where(d.isFraud == 1)
    case_codes = pd.Series(-1, index=d.index)
    fo = fraud_orig.dropna()
    codes, _ = pd.factorize(fo)
    case_codes.loc[fo.index] = codes
    tx["case_id"] = case_codes.astype(int)
    tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)
    tx.insert(0, "tx_id", np.arange(len(tx)))
    tx["day"] = ((tx.ts - pd.Timestamp("2026-01-01")).dt.total_seconds() // 86400).astype(int)
    cust = pd.DataFrame({"customer_id": np.arange(len(names)), "segment": "retail", "home_country": "", "risk_tier": "low",
                         "pep": False, "kyc_pending": False, "account_age_days": 365, "expected_monthly_volume": 600.0,
                         "cash_heavy": False})
    cases = tx[tx.is_laundering == 1].groupby("case_id").day.min().reset_index().rename(columns={"day": "start_day"})
    cases["typology"] = "paysim_fraud"
    cases["stealth"] = False
    cases["subjects"] = [[] for _ in range(len(cases))]
    days = int(tx.day.max()) + 1
    meta = {"file_rows": int(file_rows), "slice_rows": int(len(d)), "accounts": int(len(names)),
            "fraud_transactions": int(d.isFraud.sum()), "fraud_cases_by_origin_account": int(len(cases)), "days": days,
            "type_counts": {k: int(v) for k, v in d.type.value_counts().items()}}
    return Dataset(cust, tx, cases, days), meta


def main():
    t0 = time.time()
    ds, meta = load()
    out = HERE / "results"
    m = run(out_dir=str(out / "run"), seed=7, explain="none", dashboard=False, ds=ds, verbose=True)
    objs = m.pop("_objects")
    alerts = objs["alerts"]
    summary = {
        "engine": "AMLGuard (default rules, model and policy)",
        "engine_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "dataset": {"name": "PaySim synthetic mobile-money transactions (public, labeled isFraud)", "source_url": SRC,
                    "slice": f"all transactions sent or received by {SAMPLE_ACCOUNTS} seeded-random accounts (seed {SEED}), full simulation period", **meta},
        "alerts": {"total": int(len(alerts)), "fraud_labeled": int(alerts.label.sum()),
                   "by_rule": {k: {"alerts": int(len(g)), "fraud_labeled": int(g.label.sum())} for k, g in alerts.groupby("rule")},
                   "fraud_transactions_covered_by_any_alert": None},
        "rules_case_recall": m["dataset"]["rules_case_recall"],
        "model_test_slice": m["model"],
        "thresholds": m["thresholds"],
        "triage_on_test_slice": m["triage_on_test_slice"],
        "pipeline_timing_seconds": m["timing_seconds"],
        "runtime_seconds": round(time.time() - t0, 2),
    }
    ev = set(t for e, lab in zip(alerts.evidence, alerts.label) for t in e)
    fr = ds.transactions[ds.transactions.is_laundering == 1].tx_id
    summary["alerts"]["fraud_transactions_covered_by_any_alert"] = int(fr.isin(ev).sum())
    (out / "amlguard_paysim_results.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
