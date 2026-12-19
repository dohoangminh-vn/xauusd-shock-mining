"""Build a self-contained, offline interactive HTML timeline demo from locked Test predictions.

Usage:
    python demo/build_demo.py

Output:
    demo/shock_timeline_demo.html (open directly in any browser — zero server needed)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR, RESULTS_METRICS_DIR

DEMO_HTML_PATH = PROJECT_ROOT / "demo" / "shock_timeline_demo.html"


def build_demo_html() -> Path:
    pred_path = DATA_PROCESSED_DIR / "test_predictions.csv"
    ladder_path = RESULTS_METRICS_DIR / "test_final_ladder.csv"
    cases_path = RESULTS_METRICS_DIR / "error_analysis_cases.json"
    cfg_path = RESULTS_METRICS_DIR / "experiment_config_frozen.json"

    pred_df = pd.read_csv(pred_path)
    ladder_df = pd.read_csv(ladder_path)
    cases_meta = json.loads(cases_path.read_text(encoding="utf-8"))
    exp_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Package 4 canonical case windows (+/- 24 bars = 12h each) + 2 recent full active weeks
    windows = []
    for c in cases_meta["cases"]:
        idx = int(c["test_row_index"])
        lo = max(0, idx - 24)
        hi = min(len(pred_df), idx + 25)
        sub = pred_df.iloc[lo:hi].copy()
        windows.append(
            {
                "id": c["case_id"],
                "title": c["title"],
                "focus_ts": c["timestamp_utc"][:16] + " UTC",
                "cluster": c["cluster_name"],
                "summary": (
                    f"Session: {c['session']} | Cal. Prob: {c['prob_champ_cal']:.3f} | "
                    f"Fwd Mag: {c['fwd_magnitude_atr']:.2f} ATR | Eff: {c['fwd_efficiency']:.2f} | "
                    f"True Shock: {c['y_shock']} | L4 Alert: {c['alert_l4']}"
                ),
                "bars": [
                    {
                        "ts": str(r["timestamp_utc"])[:16],
                        "o": round(float(r["open"]), 2),
                        "h": round(float(r["high"]), 2),
                        "l": round(float(r["low"]), 2),
                        "c": round(float(r["close"]), 2),
                        "v": round(float(r["volume"]), 0),
                        "p": round(float(r["prob_champ_cal"]), 4),
                        "y": int(r["y_shock"]),
                        "a3": int(r["alert_l3"]),
                        "a4": int(r["alert_l4"]),
                        "sess": str(r["session"]),
                    }
                    for _, r in sub.iterrows()
                ],
            }
        )

    # Add a 200-bar recent Test timeline slice (last 200 bars of Test ~2 trading days)
    tail_sub = pred_df.iloc[-200:].copy()
    windows.append(
        {
            "id": "recent_200_bars",
            "title": "Latest Test Window (200 M15 Bars — Feb 2026)",
            "focus_ts": str(tail_sub["timestamp_utc"].iloc[0])[:16] + " → " + str(tail_sub["timestamp_utc"].iloc[-1])[:16],
            "cluster": "Full Stream",
            "summary": f"200 consecutive Test M15 candles | True shock bars: {int(tail_sub['y_shock'].sum())} | L4 alerts: {int(tail_sub['alert_l4'].sum())}",
            "bars": [
                {
                    "ts": str(r["timestamp_utc"])[:16],
                    "o": round(float(r["open"]), 2),
                    "h": round(float(r["high"]), 2),
                    "l": round(float(r["low"]), 2),
                    "c": round(float(r["close"]), 2),
                    "v": round(float(r["volume"]), 0),
                    "p": round(float(r["prob_champ_cal"]), 4),
                    "y": int(r["y_shock"]),
                    "a3": int(r["alert_l3"]),
                    "a4": int(r["alert_l4"]),
                    "sess": str(r["session"]),
                }
                for _, r in tail_sub.iterrows()
            ],
        }
    )

    champ_l3_key = exp_cfg["champion_l3_key"]
    l3_row = ladder_df.loc[ladder_df["model_key"] == champ_l3_key].iloc[0].to_dict()
    l4_row = ladder_df.loc[ladder_df["model_key"] == "L4_Best_PostProcessed"].iloc[0].to_dict()

    payload = {
        "theta_star": round(float(exp_cfg["theta_star_f2"]), 4),
        "l4_high": round(float(exp_cfg["l4_threshold_high"]), 4),
        "l3_metrics": {
            "pr_auc": l3_row["pr_auc"],
            "f2": l3_row["f2"],
            "event_recall": l3_row["event_recall"],
            "fa_week": l3_row["false_alarms_per_week"],
            "lead_min": l3_row["median_lead_time_min"],
        },
        "l4_metrics": {
            "pr_auc": l4_row["pr_auc"],
            "f2": l4_row["f2"],
            "event_recall": l4_row["event_recall"],
            "fa_week": l4_row["false_alarms_per_week"],
            "lead_min": l4_row["median_lead_time_min"],
        },
        "windows": windows,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>XAUUSD Shock Early-Warning Timeline Demo (Locked Test 2025–2026)</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --blue: #38bdf8; --green: #10b981; --red: #ef4444; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); padding: 20px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin-bottom: 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; color: var(--blue); }}
  .kpi .note {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }}
  select, input[type=range] {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 13px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .case-meta {{ font-size: 13px; color: var(--muted); margin-bottom: 10px; }}
  canvas {{ width: 100%; display: block; background: #0b1220; border-radius: 8px; cursor: crosshair; }}
  .legend {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-top: 10px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  #tooltip {{ margin-top: 10px; padding: 10px 12px; background: #0b1220; border: 1px solid var(--border); border-radius: 8px; font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: #cbd5e1; }}
  @media (max-width: 820px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <h1>XAUUSD M15 Price Shock Early-Warning Replay (Locked Test 2025–2026)</h1>
  <div class="sub">Interactive offline audit built programmatically from frozen {exp_cfg['champion_family']} ({exp_cfg['champion_strategy']} + {exp_cfg['champion_calibration']}) calibrated predictions &amp; Level 4 hysteresis post-processing.</div>

  <div class="kpis" id="kpiRow"></div>

  <div class="controls">
    <label for="winSel" style="font-size:13px;color:var(--muted)">Select Replay Window:</label>
    <select id="winSel"></select>
    <label for="thSlider" style="font-size:13px;color:var(--muted);margin-left:10px">Interactive Threshold Line: <strong id="thVal" style="color:var(--amber)"></strong></label>
    <input id="thSlider" type="range" min="0.02" max="0.40" step="0.005" />
  </div>

  <div class="card">
    <div class="case-meta" id="caseMeta"></div>
    <canvas id="priceCanvas" height="300"></canvas>
    <div style="height:10px"></div>
    <canvas id="probCanvas" height="150"></canvas>
    <div class="legend">
      <span><i class="dot" style="background:#10b981"></i>Bullish M15 Candle</span>
      <span><i class="dot" style="background:#ef4444"></i>Bearish M15 Candle</span>
      <span><i class="dot" style="background:rgba(245,158,11,0.28)"></i>True Sustained Shock Bar (y=1)</span>
      <span><i class="dot" style="background:#38bdf8"></i>Calibrated Shock Probability</span>
      <span><i class="dot" style="background:#f59e0b;border-radius:50%"></i>Level 4 Event Alert Fired</span>
    </div>
    <div id="tooltip">Hover over any candle to inspect exact OHLCV, UTC timestamp, session, shock probability, and alert flags.</div>
  </div>
</div>

<script>
const DATA = {json.dumps(payload)};

const kpiEl = document.getElementById('kpiRow');
const kpis = [
  ['Locked Test PR-AUC', DATA.l3_metrics.pr_auc.toFixed(4), 'LightGBM Calibrated (L3/L4)'],
  ['L3 / L4 F2-Score', `${{DATA.l3_metrics.f2.toFixed(3)}} / ${{DATA.l4_metrics.f2.toFixed(3)}}`, 'Recall-weighted (beta=2)'],
  ['Event Recall (L3 → L4)', `${{(DATA.l3_metrics.event_recall*100).toFixed(1)}}% → ${{(DATA.l4_metrics.event_recall*100).toFixed(1)}}%`, '425 distinct Test events'],
  ['False Alarms / Week', `${{DATA.l3_metrics.fa_week.toFixed(1)}} → ${{DATA.l4_metrics.fa_week.toFixed(1)}}`, 'L4 cooldown + confirmation'],
  ['Median Lead Time', `${{DATA.l4_metrics.lead_min.toFixed(0)}} min`, 'Before peak excursion (L4)']
];
kpiEl.innerHTML = kpis.map(([l, v, n]) => `<div class="kpi"><div class="lbl">${{l}}</div><div class="val">${{v}}</div><div class="note">${{n}}</div></div>`).join('');

const sel = document.getElementById('winSel');
DATA.windows.forEach((w, i) => {{
  const opt = document.createElement('option');
  opt.value = i; opt.textContent = `${{w.title}} (${{w.focus_ts}})`;
  sel.appendChild(opt);
}});

const slider = document.getElementById('thSlider');
const thVal = document.getElementById('thVal');
slider.value = DATA.theta_star;
thVal.textContent = Number(slider.value).toFixed(3);

const pCanvas = document.getElementById('priceCanvas');
const rCanvas = document.getElementById('probCanvas');
const tip = document.getElementById('tooltip');
let hoverIdx = -1;

function render() {{
  const win = DATA.windows[Number(sel.value)];
  const th = Number(slider.value);
  thVal.textContent = th.toFixed(3);
  document.getElementById('caseMeta').textContent = `${{win.title}} — ${{win.summary}}`;

  const bars = win.bars;
  const W = pCanvas.parentElement.clientWidth - 32;
  pCanvas.width = W; rCanvas.width = W;
  const padL = 62, padR = 18, padT = 18, padB = 24;
  const plotW = W - padL - padR;
  const step = plotW / bars.length;

  // --- Price Canvas ---
  const ctx = pCanvas.getContext('2d');
  ctx.clearRect(0, 0, W, pCanvas.height);
  const lo = Math.min(...bars.map(b => b.l));
  const hi = Math.max(...bars.map(b => b.h));
  const rng = Math.max(hi - lo, 0.5);
  const yP = v => padT + (hi - v) / rng * (pCanvas.height - padT - padB);

  // Horizontal grid
  ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1; ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
  for (let g = 0; g <= 4; g++) {{
    const val = lo + (rng * g / 4);
    const yy = yP(val);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.fillText('$' + val.toFixed(1), 6, yy + 4);
  }}

  bars.forEach((b, i) => {{
    const x = padL + (i + 0.5) * step;
    if (b.y === 1) {{
      ctx.fillStyle = 'rgba(245, 158, 11, 0.20)';
      ctx.fillRect(x - step / 2, padT, step, pCanvas.height - padT - padB);
    }}
    if (i === hoverIdx) {{
      ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
      ctx.fillRect(x - step / 2, padT, step, pCanvas.height - padT - padB);
    }}
    const col = b.c >= b.o ? '#10b981' : '#ef4444';
    ctx.strokeStyle = col; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, yP(b.h)); ctx.lineTo(x, yP(b.l)); ctx.stroke();
    const bw = Math.max(2, step * 0.62);
    const y1 = yP(Math.max(b.o, b.c)), y2 = yP(Math.min(b.o, b.c));
    ctx.fillStyle = col;
    ctx.fillRect(x - bw / 2, y1, bw, Math.max(1.5, y2 - y1));

    if (b.a4 === 1) {{
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath(); ctx.arc(x, Math.max(padT + 6, yP(b.h) - 8), 4.2, 0, Math.PI * 2); ctx.fill();
    }}
  }});

  // --- Prob Canvas ---
  const rctx = rCanvas.getContext('2d');
  rctx.clearRect(0, 0, W, rCanvas.height);
  const maxP = Math.max(0.35, ...bars.map(b => b.p)) * 1.1;
  const yR = v => 14 + (1 - Math.min(v, maxP) / maxP) * (rCanvas.height - 34);

  rctx.strokeStyle = '#f59e0b'; rctx.setLineDash([4, 4]); rctx.lineWidth = 1.2;
  rctx.beginPath(); rctx.moveTo(padL, yR(th)); rctx.lineTo(W - padR, yR(th)); rctx.stroke();
  rctx.setLineDash([]);
  rctx.fillStyle = '#f59e0b'; rctx.font = '11px sans-serif';
  rctx.fillText('th=' + th.toFixed(2), 6, yR(th) + 4);

  rctx.strokeStyle = '#38bdf8'; rctx.lineWidth = 1.8;
  rctx.beginPath();
  bars.forEach((b, i) => {{
    const x = padL + (i + 0.5) * step;
    if (i === 0) rctx.moveTo(x, yR(b.p)); else rctx.lineTo(x, yR(b.p));
  }});
  rctx.stroke();

  bars.forEach((b, i) => {{
    const x = padL + (i + 0.5) * step;
    if (b.p >= th) {{
      rctx.fillStyle = '#38bdf8';
      rctx.beginPath(); rctx.arc(x, yR(b.p), 2.8, 0, Math.PI * 2); rctx.fill();
    }}
    if (b.a4 === 1) {{
      rctx.fillStyle = '#f59e0b';
      rctx.beginPath(); rctx.arc(x, yR(b.p), 4.2, 0, Math.PI * 2); rctx.fill();
    }}
  }});
}}

function handleHover(ev) {{
  const rect = ev.target.getBoundingClientRect();
  const win = DATA.windows[Number(sel.value)];
  const padL = 62, padR = 18;
  const plotW = rect.width - padL - padR;
  const idx = Math.floor((ev.clientX - rect.left - padL) / (plotW / win.bars.length));
  if (idx >= 0 && idx < win.bars.length) {{
    hoverIdx = idx;
    const b = win.bars[idx];
    tip.textContent = `${{b.ts}} UTC [${{b.sess}}] | O=${{b.o}} H=${{b.h}} L=${{b.l}} C=${{b.c}} Vol=${{b.v}} | Prob=${{b.p.toFixed(4)}} | TrueShock=${{b.y}} | L3=${{b.a3}} L4=${{b.a4}}`;
    render();
  }}
}}

pCanvas.addEventListener('mousemove', handleHover);
rCanvas.addEventListener('mousemove', handleHover);
sel.addEventListener('change', () => {{ hoverIdx = -1; render(); }});
slider.addEventListener('input', render);
window.addEventListener('resize', render);
render();
</script>
</body>
</html>
"""
    DEMO_HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEMO_HTML_PATH.write_text(html, encoding="utf-8")
    print(f"[OK] Built offline interactive timeline demo: {DEMO_HTML_PATH}")
    return DEMO_HTML_PATH


if __name__ == "__main__":
    build_demo_html()
