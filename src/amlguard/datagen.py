"""Synthetic customers and transactions with injected money-laundering typologies.

Nothing here is real data. Amounts are USD-equivalent. Country codes XA/XB/XC are placeholder
high-risk jurisdictions. Ground truth (`is_laundering`, `case_id`) is used only to build labels
for training and evaluation, never as a model feature.

Typologies injected:
  structuring   many cash deposits just under the 10,000 reporting threshold, then a wire out
  ring          funds cycled through 3-6 accounts and returned to the start
  mule          many small inbound payments, forwarded onward within a day
  passthrough   one large inbound payment forwarded almost whole within hours
A share of each typology is "stealthy" (below rule thresholds), so the rules miss some real cases.
Benign look-alikes are included on purpose: payroll runs, cash-heavy shops depositing just under
the threshold, popular merchants with high fan-in, and rent-and-refund pairs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

START = pd.Timestamp("2026-01-01")
HOME = ["LR", "ZW", "ZA", "NG", "GH", "KE"]
HIGH_RISK = ["XA", "XB", "XC"]
SEGMENTS = ["retail", "sme", "agent"]
TIERS = ["low", "medium", "high"]
TYPOLOGIES = ["structuring", "ring", "mule", "passthrough"]


@dataclass
class Dataset:
    customers: pd.DataFrame
    transactions: pd.DataFrame
    cases: pd.DataFrame
    days: int


def _customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    seg = rng.choice(SEGMENTS, n, p=[0.82, 0.14, 0.04])
    med = pd.Series(seg).map({"retail": 600, "sme": 8000, "agent": 30000}).to_numpy()
    cust = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "segment": seg,
            "home_country": rng.choice(HOME, n, p=[0.3, 0.2, 0.2, 0.12, 0.1, 0.08]),
            "risk_tier": rng.choice(TIERS, n, p=[0.82, 0.15, 0.03]),
            "pep": rng.random(n) < 0.01,
            "kyc_pending": rng.random(n) < 0.04,
            "account_age_days": rng.integers(10, 3650, n),
            "expected_monthly_volume": np.round(med * rng.lognormal(0, 0.6, n), 2),
        }
    )
    cust["cash_heavy"] = (cust.segment != "retail") & (rng.random(n) < 0.12)
    return cust


def _background(rng, cust: pd.DataFrame, n_tx: int, days: int) -> pd.DataFrame:
    n = len(cust)
    mult = cust.segment.map({"retail": 1.0, "sme": 6.0, "agent": 15.0}).to_numpy()
    w = mult * rng.lognormal(0, 0.6, n)
    p_src = w / w.sum()
    pop = w**0.8
    pop /= pop.sum()
    contacts = rng.choice(n, size=(n, 6), p=pop)

    owner = rng.choice(n, n_tx, p=p_src)
    channel = rng.choice(["transfer", "cash_in", "cash_out"], n_tx, p=[0.70, 0.18, 0.12])
    use_contact = rng.random(n_tx) < 0.75
    other = np.where(use_contact, contacts[owner, rng.integers(0, 6, n_tx)], rng.choice(n, n_tx, p=pop))
    other = np.where(other == owner, (other + 1) % n, other)

    src = np.where(channel == "cash_in", -1, owner)
    dst = np.where(channel == "transfer", other, np.where(channel == "cash_in", owner, -1))

    seg_owner = cust.segment.to_numpy()[owner]
    med = pd.Series(seg_owner).map({"retail": 60, "sme": 500, "agent": 900}).to_numpy()
    sig = pd.Series(seg_owner).map({"retail": 1.0, "sme": 1.0, "agent": 1.1}).to_numpy()
    amount = np.clip(np.round(med * rng.lognormal(0, 1, n_tx) ** sig, 2), 1, None)

    day = rng.integers(0, days, n_tx)
    ts = START + pd.to_timedelta(day * 86400 + rng.integers(0, 86400, n_tx), unit="s")
    cross = (channel == "transfer") & (rng.random(n_tx) < 0.04)
    p_c = np.array([0.1633] * len(HOME) + [0.0067] * len(HIGH_RISK))
    country = rng.choice(HOME + HIGH_RISK, n_tx, p=p_c / p_c.sum())
    home = cust.home_country.to_numpy()
    dst_country = np.where(channel == "transfer", np.where(cross, country, home[np.clip(dst, 0, n - 1)]), "")
    base = pd.DataFrame(
        {"ts": ts, "src": src, "dst": dst, "amount": amount, "channel": channel, "dst_country": dst_country}
    )
    parts = [base, _payroll(rng, cust, days), _cash_heavy(rng, cust, days), _refund_pairs(rng, cust, days),
             _chama(rng, cust, days), _aggregators(rng, cust, days), _intragroup(rng, cust, days)]
    out = pd.concat(parts, ignore_index=True)
    out["is_laundering"] = 0
    out["case_id"] = -1
    return out


def _mk(ts, src, dst, amount, channel, country, home, n):
    d = np.clip(np.asarray(dst), 0, n - 1)
    cc = np.where(np.asarray(channel) == "transfer", np.where(country == "", home[d], country), "")
    return pd.DataFrame({"ts": ts, "src": src, "dst": dst, "amount": amount, "channel": channel, "dst_country": cc})


def _payroll(rng, cust, days):
    """Benign: some SMEs pay the same employees on the 25th of each month."""
    n = len(cust)
    home = cust.home_country.to_numpy()
    smes = cust.index[(cust.segment == "sme") & (rng.random(n) < 0.12)].to_numpy()
    rows = []
    for s in smes:
        emp = rng.choice(n, rng.integers(10, 30), replace=False)
        emp = emp[emp != s]
        sal = np.round(rng.uniform(200, 900, len(emp)), 2)
        for d in range(24, days, 30):
            ts = START + pd.to_timedelta(d * 86400 + rng.integers(36000, 43200, len(emp)), unit="s")
            rows.append(_mk(ts, np.full(len(emp), s), emp, sal, np.full(len(emp), "transfer"), np.full(len(emp), ""), home, n))
    return pd.concat(rows, ignore_index=True) if rows else _mk([], [], [], [], [], np.array([]), home, n)


def _cash_heavy(rng, cust, days):
    """Benign: cash-heavy shops that deposit just under the threshold, sometimes in clusters."""
    n = len(cust)
    home = cust.home_country.to_numpy()
    rows = []
    for c in cust.index[cust.cash_heavy].to_numpy():
        k = rng.poisson(days / 12)
        d = rng.integers(0, days, k)
        if k and rng.random() < 0.5:
            d = np.concatenate([d, d[0] + rng.integers(0, 3, 3)])
        d = np.clip(d, 0, days - 1)
        ts = START + pd.to_timedelta(d * 86400 + rng.integers(32400, 64800, len(d)), unit="s")
        rows.append(_mk(ts, np.full(len(d), -1), np.full(len(d), c), np.round(rng.uniform(8200, 9900, len(d)), 2),
                        np.full(len(d), "cash_in"), np.full(len(d), ""), home, n))
    return pd.concat(rows, ignore_index=True) if rows else _mk([], [], [], [], [], np.array([]), home, n)


def _refund_pairs(rng, cust, days):
    """Benign: a payment and its refund a few days later (looks like a two-account cycle)."""
    n = len(cust)
    home = cust.home_country.to_numpy()
    m = int(n * 0.02)
    a = rng.integers(0, n, m)
    b = (a + rng.integers(1, n - 1, m)) % n
    amt = np.round(rng.uniform(2000, 6000, m), 2)
    d = rng.integers(0, days - 6, m)
    t1 = START + pd.to_timedelta(d * 86400 + rng.integers(0, 86400, m), unit="s")
    t2 = t1 + pd.to_timedelta(rng.integers(1, 5, m) * 86400, unit="s")
    t = np.full(m, "transfer")
    e = np.full(m, "")
    return pd.concat([_mk(t1, a, b, amt, t, e, home, n), _mk(t2, b, a, amt, t, e, home, n)], ignore_index=True)


def _tr(ts, src, dst, amt, home, n):
    m = len(ts)
    return _mk(ts, np.asarray(src), np.asarray(dst), np.round(np.asarray(amt, float), 2), np.full(m, "transfer"), np.full(m, ""), home, n)


def _chama(rng, cust, days):
    """Benign: rotating savings groups. Members pay one leader, who forwards the pot within a day.
    This looks like a mule collecting money (fan-in plus pass-through)."""
    n, home = len(cust), cust.home_country.to_numpy()
    rows = []
    for _ in range(max(3, int(n * 0.004))):
        members = rng.choice(n, int(rng.integers(8, 21)), replace=False)
        leader, others = members[0], members[1:]
        amt = float(rng.uniform(100, 1500))
        for m, d in enumerate(range(int(rng.integers(0, 28)), days - 2, 30)):
            ts_in = START + pd.to_timedelta(d * 86400 + rng.integers(0, 129600, len(others)), unit="s")
            rows.append(_tr(ts_in, others, np.full(len(others), leader), np.full(len(others), amt), home, n))
            t_out = START + pd.to_timedelta([d * 86400 + 129600 + int(rng.integers(3600, 72000))], unit="s")
            rows.append(_tr(t_out, [leader], [others[m % len(others)]], [amt * len(others) * 0.99], home, n))
    return pd.concat(rows, ignore_index=True)


def _aggregators(rng, cust, days):
    """Benign: payment agents moving float. Large money in, almost all out within hours."""
    n, home = len(cust), cust.home_country.to_numpy()
    ag = cust.index[cust.segment == "agent"].to_numpy()
    ag = ag[rng.random(len(ag)) < 0.4]
    rows = []
    for a in ag:
        k = int(rng.poisson(6))
        if k == 0:
            continue
        d = rng.integers(0, days - 1, k)
        amt = rng.uniform(8000, 60000, k)
        t_in = START + pd.to_timedelta(d * 86400 + rng.integers(32400, 50400, k), unit="s")
        t_out = t_in + pd.to_timedelta(rng.integers(3600, 36000, k), unit="s")
        a_s, a_r = rng.integers(0, n, k), rng.integers(0, n, k)
        rows.append(_tr(t_in, a_s, np.full(k, a), amt, home, n))
        rows.append(_tr(t_out, np.full(k, a), a_r, amt * rng.uniform(0.96, 0.995, k), home, n))
    return pd.concat(rows, ignore_index=True)


def _intragroup(rng, cust, days):
    """Benign: monthly settlement between companies of one group, passed around a circle."""
    n, home = len(cust), cust.home_country.to_numpy()
    sm = cust.index[cust.segment == "sme"].to_numpy()
    rows = []
    for _ in range(max(3, int(n * 0.0013))):
        mem = rng.choice(sm, int(rng.integers(3, 6)), replace=False)
        for d in range(int(rng.integers(0, 28)), days - 2, 30):
            a, t = float(rng.uniform(5000, 30000)), 9.0
            hours, src, dst, amts = [], [], [], []
            for i in range(len(mem)):
                hours.append(t); src.append(mem[i]); dst.append(mem[(i + 1) % len(mem)]); amts.append(a)
                t += rng.uniform(1, 5); a *= rng.uniform(0.99, 1.0)
            ts = START + pd.to_timedelta(d * 86400 + np.asarray(hours) * 3600, unit="s")
            rows.append(_tr(ts, src, dst, amts, home, n))
    return pd.concat(rows, ignore_index=True)


def _inject(rng, cust, tx, days, n_cases):
    n = len(cust)
    home = cust.home_country.to_numpy()
    risky = 1.0 + 1.0 * (cust.account_age_days.to_numpy() < 180) + 1.0 * cust.kyc_pending.to_numpy() + 1.0 * (cust.risk_tier.to_numpy() == "high")
    risky = risky * cust.segment.map({"retail": 1.0, "sme": 4.0, "agent": 5.0}).to_numpy()  # businesses are abused too
    p_pick = risky / risky.sum()
    used: list[int] = []
    organizers = [int(x) for x in rng.choice(n, 12, replace=False)]
    rows, cases = [], []

    def pick(k):
        out = []
        for _ in range(k):
            if rng.random() < 0.2:
                out.append(int(rng.choice(organizers)))  # organizers reappear across cases
            elif used and rng.random() < 0.1:
                out.append(int(rng.choice(used)))  # repeat offender
            else:
                out.append(int(rng.choice(n, p=p_pick)))
        used.extend(out)
        return out

    def add(cid, typ, ts, src, dst, amt, channel, country=""):
        m = len(ts)
        df = _mk(pd.DatetimeIndex(ts), np.asarray(src), np.asarray(dst), np.round(np.asarray(amt, float), 2),
                 np.full(m, channel) if isinstance(channel, str) else np.asarray(channel),
                 np.full(m, country) if isinstance(country, str) else np.asarray(country), home, n)
        df["is_laundering"] = 1
        df["case_id"] = cid
        rows.append(df)

    def at(day, hours):
        return START + pd.to_timedelta(day * 86400 + np.asarray(hours) * 3600, unit="s")

    for cid in range(n_cases):
        typ = rng.choice(TYPOLOGIES, p=[0.30, 0.20, 0.30, 0.20])
        stealth = rng.random() < 0.2
        d0 = int(rng.integers(5, days - 14))
        if typ == "structuring":
            (c,) = pick(1)
            ben = int(rng.choice(organizers)) if rng.random() < 0.5 else int(rng.integers(0, n))
            k = int(rng.integers(2, 4)) if stealth else int(rng.integers(4, 9))
            span = rng.integers(6, 11) if stealth else rng.integers(2, 5)
            hrs = np.sort(rng.uniform(0, 24 * span, k)) + 9
            amt = rng.uniform(5000, 7900, k) if stealth else rng.uniform(8400, 9950, k)
            add(cid, typ, at(d0, hrs), np.full(k, -1), np.full(k, c), amt, "cash_in")
            total = amt.sum() * 0.93
            parts = int(np.ceil(total / 9000)) if stealth else 1
            cc = "" if stealth else (rng.choice(HIGH_RISK) if rng.random() < 0.3 else "")
            out_t = at(d0, hrs[-1] + rng.uniform(12, 70) + 30 * np.arange(parts))
            add(cid, typ, out_t, np.full(parts, c), np.full(parts, ben if ben != c else (c + 1) % n),
                np.full(parts, total / parts), "transfer", cc)
            members = [c]
        elif typ == "ring":
            kk = int(rng.integers(3, 7))
            members = pick(kk)
            members = list(dict.fromkeys(members))
            if len(members) < 3:
                members = list(dict.fromkeys(members + [int(x) for x in rng.choice(n, 3, replace=False)]))
            kk = len(members)
            base = rng.uniform(2500, 4900) if stealth else rng.uniform(6000, 40000)
            rounds = int(rng.integers(2, 4))
            hours, srcs, dsts, amts = [], [], [], []
            t, a = 8.0, base
            for _ in range(rounds):
                for i in range(kk):
                    hours.append(t); srcs.append(members[i]); dsts.append(members[(i + 1) % kk]); amts.append(a)
                    t += rng.uniform(1, 6); a *= rng.uniform(0.985, 1.0)
            add(cid, typ, at(d0, hours), srcs, dsts, amts, "transfer")
        elif typ == "mule":
            (mule,) = pick(1)
            k = int(rng.integers(5, 8)) if stealth else int(rng.integers(10, 26))
            senders = rng.choice(n, k, replace=False)
            senders = senders[senders != mule]
            k = len(senders)
            amt = rng.uniform(150, 2400, k)
            add(cid, typ, at(d0, rng.uniform(0, 48, k)), senders, np.full(k, mule), amt, "transfer")
            ben = int(rng.choice(organizers)) if rng.random() < 0.5 else int(rng.integers(0, n))
            cc = "" if stealth else (rng.choice(HIGH_RISK) if rng.random() < 0.4 else "")
            add(cid, typ, at(d0, [48 + rng.uniform(1, 24)]), [mule], [ben if ben != mule else (mule + 1) % n],
                [amt.sum() * rng.uniform(0.88, 0.96)], "transfer", cc)
            members = [mule]
        else:
            a, b, c = (int(x) for x in rng.choice(n, 3, replace=False))
            inbound = rng.uniform(4000, 9500) if stealth else rng.uniform(15000, 80000)
            delay = rng.uniform(30, 40) if stealth else rng.uniform(1, 10)
            add(cid, typ, at(d0, [9]), [a], [b], [inbound], "transfer")
            add(cid, typ, at(d0, [9 + delay]), [b], [c], [inbound * rng.uniform(0.95, 0.995)], "transfer")
            used.append(b)
            members = [b]
        cases.append({"case_id": cid, "typology": typ, "stealth": stealth, "start_day": d0, "subjects": members})
    return pd.concat([tx] + rows, ignore_index=True), pd.DataFrame(cases)


def generate(n_customers=30_000, n_tx=900_000, days=180, seed=7, case_rate=0.004) -> Dataset:
    rng = np.random.default_rng(seed)
    cust = _customers(rng, n_customers)
    tx = _background(rng, cust, n_tx, days)
    tx, cases = _inject(rng, cust, tx, days, max(4, int(n_customers * case_rate)))
    tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)
    tx.insert(0, "tx_id", np.arange(len(tx)))
    tx["day"] = ((tx.ts - START).dt.total_seconds() // 86400).astype(int)
    tx = tx[tx.day < days + 4].reset_index(drop=True)
    tx["tx_id"] = np.arange(len(tx))
    return Dataset(cust, tx, cases, days)
