# AMLGuard

Alert triage for banks, mobile money operators, telcos and fintechs. Rule-based monitoring raises thousands of alerts and almost all are false alarms. AMLGuard scores every alert, explains the score with cited evidence, sees the network around each customer, clears only the safest alerts, and keeps a tamper-evident record of every decision.

**Live analyst queue:** https://amlguard-keith-442e.vercel.app (synthetic data)

Part of a family with LeakGuard (revenue leakage) and KYCGuard (customer onboarding). AMLGuard picks up after KYC: it reads the customer's risk profile and watches what they do next.

> All data in this repository is synthetic. Results show how the system behaves on a generated world with known answers. They are not a claim about performance at any real institution.

## What it does

1. **Takes alerts** from existing monitoring rules (six sample rules are included: large transaction, structuring, velocity, pass-through, fan-in, high-risk geography).
2. **Builds features** from the alert evidence, the customer's KYC profile, their own history, and a 30-day transfer network.
3. **Scores and ranks** each alert with a gradient-boosted model, evaluated on a time-based split (train on the past, test on the newest alerts).
4. **Applies a triage policy:** `AUTO_CLEAR`, `REVIEW` or `ESCALATE`. The model never clears an alert alone. Guards (PEP, high KYC tier, KYC pending, high-risk geography, circular flow, links to confirmed cases, prior confirmed case) always send an alert to a human.
5. **Explains every decision** in plain sentences. Each sentence is built from the alert's own numbers and cites the records behind it (transactions, customers, alerts, KYC fields). A test fails if any citation points to a record that does not exist.
6. **Records everything** in SQLite with a hash-chained audit log. Any alert can be replayed from its stored feature values to reproduce the same score.
7. **Drafts the suspicious activity report** from the evidence. It is always marked as a draft and needs a named analyst to approve it.

## Network risk

A transfer graph is rebuilt for each alert day from the previous 30 days only. It gives each customer:

- unique senders and receivers, and the share of inbound money that left again
- membership of a circular flow among 3 or more accounts (strongly connected group of large transfers)
- share of counterparties that are high-risk or PEP customers
- direct and two-step links to accounts from confirmed cases

Case outcomes count as known only 14 days after the alert, so exposure to confirmed cases is not leaked from the future. A test checks that truncating the data at the alert day leaves the network features unchanged.

## Quick start

```bash
pip install -e ".[dev]"
amlguard run --out out            # about 30 seconds for 1M transactions
amlguard queue --limit 10
amlguard show --alert <id>
amlguard sar --alert <id>
amlguard decide --alert <id> --analyst "Name" --outcome CONFIRM --note "why"
amlguard verify-audit
amlguard replay --alert <id>
amlguard bench --seeds 4          # repeat over several data seeds
pytest
```

`out/dashboard.html` is a single file you can open in any browser. If you have not installed the package, use `PYTHONPATH=src python -m amlguard.cli ...`.

## Results (synthetic data)

Four seeds, about 1M transactions and 27,000 alerts each, scored on the newest 25% of alerts:

| Measure | Mean | Range |
|---|---|---|
| Alerts that are real | 3.1% | |
| Model ROC-AUC | 0.954 | 0.923 to 0.984 |
| ROC-AUC without the network features | 0.923 | 0.892 to 0.952 |
| Real alerts found in the top 10% of the queue | 84% | 76% to 93% |
| False alarms auto-cleared | 31% | 21% to 34% |
| Real alerts auto-cleared | 4 of 582 | |
| Laundering cases with every alert cleared | 0 of 81 | |

Reading these honestly:

- The largest gain is **ranking**. Analysts working top-down reach most real alerts early.
- Auto-clear is **conservative on purpose**. About a third of false alarms go, and a small number of real alerts (0.7%) were cleared, though no case lost all its alerts. Tune the target recall in `policy.fit_thresholds` to trade volume for safety.
- The network layer adds about 0.03 ROC-AUC.
- The rules themselves miss about 10% of cases, mostly the stealthy ones built to stay under thresholds. Triage cannot recover a case that no rule flagged.

Scale check, one run: 90,000 customers, 2.97M transactions, 81,949 alerts. Rules, features, model and policy took about 90 seconds on 2 CPU cores with about 2 GB of memory. ROC-AUC 0.98, zero real alerts auto-cleared. This is a single-machine batch run, not a streaming deployment.

## What the synthetic world contains

Four laundering typologies (structuring, circular rings, mule accounts, pass-through), a share of them stealthy, plus organizer accounts that reappear across cases. Benign look-alikes are included on purpose: payroll runs, cash-heavy shops depositing just under the threshold, rotating savings groups (fan-in then pay-out), payment agents moving float, intra-group settlement circles, and rent-and-refund pairs. Without them the problem is too easy. Country codes XA, XB and XC are placeholder high-risk jurisdictions.

## Connecting your own data

The pipeline works on two tables. `customers` needs: `customer_id`, `segment`, `home_country`, `risk_tier` (low, medium, high), `pep`, `kyc_pending`, `account_age_days`, `expected_monthly_volume`. Map these from KYCGuard's output. `transactions` needs: `tx_id`, `ts`, `src`, `dst` (-1 for cash), `amount`, `channel` (transfer, cash_in, cash_out), `dst_country`.

Not built yet: a loader for real files, and training on real analyst-labelled alert history. Both are needed before any live use.

## Limits you should know

- Synthetic data only. Validate on real labelled alerts before relying on any number here.
- Test slices hold about 20 cases, so one run is noisy. Use `bench`.
- The explanation method measures how much each group of features moves the model's log-odds against a typical value. It is a sound approximation, not an exact attribution.
- The SAR draft is a template built from evidence. An optional `narrator` hook can wrap an LLM, but the draft marking and evidence table stay.
- `model.pkl` is a Python pickle. Only load model files you created yourself.
- Regulators expect model-risk governance, monitoring for drift, and human accountability for filings. This project supports those habits but does not replace them.

## Layout

```
src/amlguard/
  datagen.py    synthetic customers and transactions with typologies and benign look-alikes
  rules.py      six sample monitoring rules that produce the alerts
  features.py   evidence, profile, history and network features
  scoring.py    model, time split, metrics, network ablation
  policy.py     thresholds, guards, AUTO_CLEAR / REVIEW / ESCALATE
  explain.py    cited reasons and the citation checker
  store.py      SQLite case store, analyst actions, hash-chained audit log, replay
  sar.py        draft suspicious activity report
  dashboard.py  static analyst dashboard
  pipeline.py   end-to-end run
  cli.py        command line
tests/          10 tests: leakage, citations, audit tampering, guards, replay, end to end
results/        dashboard.html and metrics.json from one run (seed 7, which cleared 46% of false alarms, a good seed), bench.json from the four-seed benchmark
```

## Real Public Data Benchmark

AMLGuard's unchanged pipeline (default rules, model and policy) was run on the public PaySim dataset (https://huggingface.co/datasets/theman10/paysim): all transactions sent or received by 40,000 seeded-random accounts, 40,128 transactions, 46 labeled fraud transactions.

| Measure | Value |
|---|---|
| Alerts | 40,520, of which 44 fraud-labeled |
| Fraud transactions covered by any alert | 44 of 46 |
| Test-slice ROC-AUC | 0.882 (0.819 without network features) |
| Real alerts in the top 10% of the queue | 77.3% |
| Real alerts auto-cleared | 0 |

PaySim amounts are far above the default 10,000 large-transaction threshold, so almost every transaction was alerted and nothing was auto-cleared. Details: [benchmarks/REPORT.md](benchmarks/REPORT.md).
