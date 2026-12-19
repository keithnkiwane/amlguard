"""Static analyst dashboard: one self-contained HTML file (no network, no scripts)."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from .datagen import START, Dataset

CSS = """
:root{--navy:#0B1F3A;--navy2:#16325C;--gold:#D9AE2F;--bg:#F5F6FA;--line:#DCE1EB;--mute:#55657E;--red:#B3261E}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--navy);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{background:var(--navy);color:#fff;padding:22px 20px;border-bottom:4px solid var(--gold)}
header h1{margin:0;font-size:1.5rem;letter-spacing:.02em}header p{margin:4px 0 0;color:#C9D3E6;font-size:.9rem}
main{max-width:1100px;margin:0 auto;padding:20px 16px 48px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:24px}
.tile{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px}
.tile b{display:block;font-size:1.7rem;line-height:1.1}.tile span{color:var(--mute);font-size:.8rem}
h2{font-size:1.1rem;margin:26px 0 10px}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:12px;overflow:hidden}
th,td{padding:9px 10px;text-align:left;border-bottom:1px solid var(--line);font-size:.88rem;vertical-align:top}
th{background:var(--navy);color:#fff;font-weight:600}
.badge{display:inline-block;padding:2px 9px;border-radius:99px;font-size:.75rem;font-weight:700}
.ESCALATE{background:var(--gold);color:var(--navy)}.REVIEW{background:#E5EAF4;color:var(--navy2)}.AUTO_CLEAR{background:#fff;border:1px solid var(--line);color:var(--mute)}
.bar{height:8px;background:var(--line);border-radius:9px;min-width:70px}.bar i{display:block;height:100%;background:var(--gold);border-radius:9px}
details{background:#fff;border:1px solid var(--line);border-radius:12px;margin:8px 0;padding:10px 14px}
summary{cursor:pointer;font-weight:600}summary small{color:var(--mute);font-weight:500;margin-left:6px}
.cols{display:grid;grid-template-columns:1fr 240px;gap:14px;margin-top:10px}
@media(max-width:700px){.cols{grid-template-columns:1fr}}
ul{margin:4px 0 10px;padding-left:18px}li{margin:3px 0}.ref{color:var(--mute);font-size:.78rem}
.up{color:var(--red);font-weight:700}.down{color:#1E6B3A;font-weight:700}
.note{color:var(--mute);font-size:.85rem}footer{margin-top:28px;color:var(--mute);font-size:.82rem}
"""


def _svg(row, ctx, tx_src, tx_dst, tx_amt) -> str:
    subj = int(row.customer_id)
    nodes: dict[int, tuple[str, str]] = {}
    for t in list(row.evidence)[:12]:
        cp = int(tx_dst[t] if tx_src[t] == subj else tx_src[t])
        if cp >= 0 and cp != subj:
            nodes.setdefault(cp, ("cp", f"{tx_amt[t]:,.0f}"))
    c = ctx.get(int(row.alert_id), {})
    for m in c.get("ring_members", []):
        if m != subj:
            nodes[int(m)] = ("ring", "ring")
    for m in c.get("confirmed_neighbors", []):
        nodes[int(m)] = ("conf", "confirmed")
    items = list(nodes.items())[:9]
    cx, cy, r = 120, 95, 68
    out = [f'<svg viewBox="0 0 240 190" width="240" height="190" role="img" aria-label="Network around customer {subj}">']
    for i, (nid, (kind, lab)) in enumerate(items):
        a = 2 * math.pi * i / max(1, len(items)) - math.pi / 2
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        out.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.0f}" y2="{y:.0f}" stroke="#9AA8C2" stroke-width="1"/>')
        fill = {"cp": "#16325C", "ring": "#23467F", "conf": "#B3261E"}[kind]
        out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="9" fill="{fill}"/>')
        out.append(f'<text x="{x:.0f}" y="{y + 22:.0f}" font-size="8" text-anchor="middle" fill="#55657E">{nid} {html.escape(lab)}</text>')
    out.append(f'<circle cx="{cx}" cy="{cy}" r="13" fill="#D9AE2F" stroke="#0B1F3A" stroke-width="2"/>')
    out.append(f'<text x="{cx}" y="{cy + 3}" font-size="8" text-anchor="middle" fill="#0B1F3A" font-weight="700">{subj}</text></svg>')
    return "".join(out)


def build_dashboard(path, metrics, ds: Dataset, alerts, dec: pd.DataFrame, expl: dict, ctx: dict, top: int = 25) -> None:
    tr = metrics["triage_on_test_slice"]
    mdl = metrics["model"]["test"]
    tx = ds.transactions
    src, dst, amt = tx.src.to_numpy(), tx.dst.to_numpy(), tx.amount.to_numpy()
    tiles = [
        (f"{tr['alerts']:,}", "alerts in the test period"),
        (f"{tr['false_alarms_auto_cleared']:.0%}", "of false alarms auto-cleared"),
        (f"{tr['share_of_alerts_needing_a_human']:.0%}", "of alerts still need a human"),
        (f"{tr['cases_in_test'] - tr['cases_missed_by_autoclear']} of {tr['cases_in_test']}", "real cases kept in the queue"),
        (f"{mdl['roc_auc']:.2f}", "model ROC-AUC (time-split test)"),
    ]
    rows, details = [], []
    q = dec[dec.action != "AUTO_CLEAR"].sort_values("score", ascending=False).head(top)
    for pos, d in q.iterrows():
        a = alerts.loc[pos]
        day = (START + pd.Timedelta(days=int(a.alert_day))).date()
        e = expl.get(int(pos))
        head = html.escape(e["headline"]) if e else ""
        rows.append(f"<tr><td><div class='bar'><i style='width:{min(100, d.score * 100):.0f}%'></i></div>{d.score:.2f}</td>"
                    f"<td>#{int(a.alert_id)}<br><span class='note'>{a.rule}</span></td><td>{int(a.customer_id)}</td>"
                    f"<td>{a.trigger_amount:,.0f}</td><td><span class='badge {d.action}'>{d.action}</span></td><td>{head}</td></tr>")
        if e:
            def li(items, cls, sign):
                return "".join(f"<li><span class='{cls}'>{sign}</span> {html.escape(r['text'])} <span class='ref'>["
                               + ", ".join(f"{x['type']} {x['id']}" for x in r['refs'][:4]) + "]</span></li>" for r in items)
            g = (f"<p class='note'>Policy flags: {', '.join(d.guards)}</p>" if len(d.guards) else "")
            details.append(
                f"<details><summary>Alert #{int(a.alert_id)} <small>{a.rule} · customer {int(a.customer_id)} · {day} · score {d.score:.2f}</small></summary>"
                f"<div class='cols'><div><b>Why it is risky</b><ul>{li(e['risk_reasons'], 'up', '+') or '<li>No strong risk signals</li>'}</ul>"
                f"<b>What lowers the risk</b><ul>{li(e['mitigating_reasons'], 'down', '-') or '<li>None found</li>'}</ul>{g}</div>"
                f"<div>{_svg(a, ctx, src, dst, amt)}<div class='note'>Gold: customer. Navy: counterparties and ring members. Red: confirmed-case accounts.</div></div></div></details>")
    caveats = "".join(f"<li>{html.escape(c)}</li>" for c in metrics["caveats"])
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AMLGuard analyst queue</title><style>{CSS}</style></head><body>
<header><h1>AMLGuard</h1><p>Alert triage with explainable scores, network risk and an audit trail. Synthetic data.</p></header><main>
<div class="tiles">{''.join(f"<div class='tile'><b>{v}</b><span>{k}</span></div>" for v, k in tiles)}</div>
<h2>Top of the analyst queue</h2>
<table><thead><tr><th>Score</th><th>Alert</th><th>Customer</th><th>Amount</th><th>Action</th><th>Main reason</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Why each alert ranks where it does</h2>{''.join(details)}
<footer><b>Read this first</b><ul>{caveats}</ul></footer></main></body></html>"""
    with open(path, "w") as f:
        f.write(page)
