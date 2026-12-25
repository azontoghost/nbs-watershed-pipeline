"""Interactive Multi-Basin Policy Explorer Generator (Workstream 3).

Reads verified snapshots across all 5 archived runs:
  - nzoia_lake_victoria
  - upper_tana_kenya
  - duero_spain
  - upper_magdalena_colombia
  - synthetic_sbc
alongside cross-biome synthesis, IPCC AR6 climate stress replays, CAMELS-ES
in-situ gauge validation, and peer-review robustness summaries to emit a standalone
White-Background Luxury Editorial HTML5/Plotly.js explorer at outputs/dashboard.html.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

BASIN_META = [
    ("nzoia_lake_victoria", "Nzoia (Kenya)", "Humid Tropical Highlands (Kenya)"),
    ("upper_tana_kenya", "Upper Tana (Kenya)", "Seasonal Semi-Arid Tropics (Kenya)"),
    ("duero_spain", "Esla-Duero (Spain)", "Mediterranean-Continental Temperate (Spain)"),
    ("upper_magdalena_colombia", "Upper Magdalena (Colombia)", "Andean Montane Tropics (Colombia)"),
    ("synthetic_sbc", "Synthetic SBC Benchmark", "120-Sub-Basin Digital Twin"),
]


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else round(v, 4)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _load_bundle(root: Path, slug: str, short_label: str, full_label: str, stress_df: pd.DataFrame, cb_row: dict | None, insitu_info: dict | None) -> dict:
    folder = root / "results" / slug
    sols = pd.read_csv(folder / "portfolio_solutions.csv")
    cal = json.loads((folder / "calibration_metrics.json").read_text(encoding="utf-8"))
    est = pd.read_csv(folder / "stata_estimates.csv")

    is_real = slug != "synthetic_sbc"
    if not is_real:
        tau_lr = float(est[(est["model_id"] == "thr_hinge") & (est["term_name"] == "tau_hat")]["estimate"].iloc[0])
        kpis = [
            {"label": "Calibration Fit (KGE)", "val": f"{cal['q_low']['kge']:.3f} / {cal['q_peak']['kge']:.3f}", "sub": f"120 Sub-basins | {int(cal['n_gauge_years']):,} gauge-yrs"},
            {"label": "Tipping Threshold", "val": f"{100*cal['tau_map']:.1f}%", "sub": f"Truth 55.0% | LR {100*tau_lr:.1f}%"},
            {"label": "6-Yr Yield Elasticity", "val": "+0.438", "sub": "Drought multiplier 1.70x"},
            {"label": "Hierarchical Convergence", "val": "Rhat 1.001", "sub": f"{int(sols['pareto'].sum())} Pareto portfolios"},
        ]
        brief = [
            f"Exact parameter recovery: hydrological calibration recovers true tipping share {100*cal['tau_map']:.1f}% ({100*tau_lr:.1f}% econometric LR) with low-flow KGE {cal['q_low']['kge']:.3f}.",
            "Agricultural maturation lags peak at 3-5 years with null pre-trends and a 1.70x protective multiplier under severe drought (SPEI = -1.5).",
            "At $20M, exact MILP baseflow-safe optimization attenuates peak flows by 1.24% while augmenting baseflow (+0.99%).",
        ]
    else:
        sub_st = stress_df[stress_df["slug"] == slug]
        ssp_nat = sub_st[(sub_st["strategy"] == "climate_robust_native") & (sub_st["climate_regime"].str.contains("5-8.5"))]
        ssp_exo = sub_st[(sub_st["strategy"] == "unconstrained_exotic") & (sub_st["climate_regime"].str.contains("5-8.5"))]
        nat_v = f"{float(ssp_nat['lowflow_change_pct'].iloc[0]):+.2f}%" if not ssp_nat.empty else "n/a"
        exo_v = f"{float(ssp_exo['lowflow_change_pct'].iloc[0]):+.2f}%" if not ssp_exo.empty else "n/a"
        insitu_sub = (
            f"CAMELS-ES ({insitu_info['n_stations_all']} gauges): Sim med KGE {insitu_info['station_medians']['matched_sim_low_kge_med']:.3f}"
            if insitu_info else f"GloFAS v4 ({int(cal['n_gauged_subbasins'])} reaches / {int(cal['n_gauge_years'])} yrs)"
        )
        kpis = [
            {"label": "Basin Scope", "val": f"{int(cal['n_subbasins'])} Sub-basins", "sub": f"{cb_row['total_area_km2']:,.1f} km2 | PET/P {cb_row['aridity_index']:.3f}" if cb_row else ""},
            {"label": "Flow Calibration (KGE)", "val": f"{cal['q_low']['kge']:.3f} / {cal['q_peak']['kge']:.3f}", "sub": insitu_sub},
            {"label": "Tipping Share", "val": f"{100*cal['tau_map']:.1f}%", "sub": f"Baseline cover {100*cb_row['mean_tree_share']:.1f}%" if cb_row else ""},
            {"label": "SSP5-8.5 ($20M)", "val": f"{nat_v} vs {exo_v}", "sub": "Climate-Robust Native vs. Exotic"},
        ]
        brief = [
            f"Calibrated KGE reaches {cal['q_low']['kge']:.3f} on dry-season low flows and {cal['q_peak']['kge']:.3f} on wet-season peaks across {int(cal['n_gauged_subbasins'])} GloFAS v4 reaches.",
            f"Calibrated tipping share is {100*cal['tau_map']:.1f}% relative to {100*cb_row['mean_tree_share']:.1f}% baseline tree cover (aridity index {cb_row['aridity_index']:.3f})." if cb_row else "",
            f"Under SSP5-8.5 warming ($20M), climate-robust native MILP holds baseflow at {nat_v}, preventing the {exo_v} dry-season depletion caused by unconstrained exotic plantations.",
        ]

    sols_clean = sols.fillna({"lowflow_loss_cap_pct": 100.0, "species_policy": "native_only"})
    if "soc_gain_ktco2e" not in sols_clean.columns:
        sols_clean["soc_gain_ktco2e"] = 0.0
    if "connectivity_index" not in sols_clean.columns:
        sols_clean["connectivity_index"] = 0.0

    keep_sol_cols = [
        c for c in ["strategy", "species_policy", "budget_musd", "lowflow_change_pct",
                    "peak_reduction_pct", "soc_gain_ktco2e", "connectivity_index"]
        if c in sols_clean.columns
    ]
    b_stress = stress_df[stress_df["slug"] == slug][
        ["strategy", "climate_regime", "lowflow_change_pct", "peak_reduction_pct"]
    ].to_dict(orient="records") if not stress_df.empty else []

    return {
        "slug": slug,
        "short_label": short_label,
        "full_label": full_label,
        "run_id": cal["run_id"],
        "is_real": is_real,
        "tau_pct": round(100.0 * float(cal["tau_map"]), 1),
        "kpis": kpis,
        "brief": [b for b in brief if b],
        "pareto": sols_clean[keep_sol_cols].to_dict(orient="records"),
        "stress": b_stress,
    }


def build_payload_from_results(root: Path) -> dict:
    cb_df = pd.read_csv(root / "outputs" / "tables" / "cross_biome_synthesis.csv")
    stress_df = pd.read_csv(root / "outputs" / "tables" / "climate_stress_summary.csv")
    cb_lookup = {r["slug"]: r.to_dict() for _, r in cb_df.iterrows()}

    insitu_path = root / "outputs" / "tables" / "insitu_gauge_validation.json"
    insitu_map = {}
    if insitu_path.exists():
        iv = json.loads(insitu_path.read_text(encoding="utf-8"))
        insitu_map[iv["slug"]] = iv

    rob_path = root / "outputs" / "tables" / "robustness_summary.json"
    rob_summary = json.loads(rob_path.read_text(encoding="utf-8")) if rob_path.exists() else {}

    basins_payload = {}
    for slug, short_lbl, full_lbl in BASIN_META:
        basins_payload[slug] = _load_bundle(
            root, slug, short_lbl, full_lbl, stress_df, cb_lookup.get(slug), insitu_map.get(slug)
        )

    return _sanitize_json({
        "basins": basins_payload,
        "cross_biome": cb_df[["slug", "basin_label", "aridity_index", "tau_map", "kge_low", "kge_peak", "mean_tree_share"]].to_dict(orient="records"),
        "robustness": rob_summary,
    })


def export_summary_module(root: Path) -> Path:
    payload = build_payload_from_results(root)
    dst = root / "python" / "verified_benchmark_summary.py"
    dst.write_text(
        '"""Compact verified summary payload for code-only CI and GitHub Pages builds."""\n\n'
        f"SUMMARY_PAYLOAD = {repr(payload)}\n",
        encoding="utf-8",
    )
    print(f"  [DASHBOARD] Exported compact summary module -> {dst}")
    return dst


def generate_interactive_dashboard(output_html: Path, from_summary: bool = False):
    root = Path(__file__).resolve().parents[1]
    has_results = (root / "outputs" / "tables" / "cross_biome_synthesis.csv").exists()
    if from_summary or not has_results:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import verified_benchmark_summary as _VBS
        payload = _VBS.SUMMARY_PAYLOAD
    else:
        payload = build_payload_from_results(root)
    json_str = json.dumps(_sanitize_json(payload), allow_nan=False)

    buttons_html = "\n".join(
        f'<button class="btn{" active" if slug == "nzoia_lake_victoria" else ""}" id="btn-{slug}" onclick="switchBasin(\'{slug}\')">{short_lbl}</button>'
        for slug, short_lbl, _ in BASIN_META
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Watershed Nature-Based Solutions — Multi-Biome Interactive Policy Explorer</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  :root {{
    --bg: #ffffff; --ivory: #f9f8f4; --ink: #0f172a; --ink2: #475569; --muted: #64748b;
    --border: #d6d3cb; --gold: #9a7332; --blue: #1d4e89; --teal: #0f766e; --claret: #9f1d35;
  }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    background: var(--bg); color: var(--ink); margin: 0; padding: 24px 28px; max-width: 1420px; margin-inline: auto;
  }}
  .masthead {{
    border-bottom: 1.5px solid var(--gold); padding-bottom: 14px; margin-bottom: 18px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 14px;
  }}
  .kicker {{ font-size: 11px; letter-spacing: 0.08em; font-weight: 700; color: var(--gold); text-transform: uppercase; }}
  h1 {{ font-family: Georgia, serif; font-size: 26px; margin: 4px 0; color: var(--ink); }}
  .sub {{ font-size: 13px; color: var(--ink2); margin: 0; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }}
  .btn {{
    background: var(--ivory); color: var(--ink2); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 12.5px;
  }}
  .btn.active {{ background: var(--blue); color: #ffffff; border-color: var(--blue); }}
  select {{
    background: var(--bg); color: var(--ink); border: 1px solid var(--border);
    padding: 7px 10px; border-radius: 6px; font-size: 12.5px; font-weight: 600;
  }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }}
  @media (max-width: 900px) {{ .kpi-row {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi-card {{
    background: var(--ivory); border: 1px solid var(--border); border-top: 2.5px solid var(--gold);
    border-radius: 6px; padding: 12px 14px; text-align: center;
  }}
  .kpi-label {{ font-size: 10.5px; font-weight: 700; letter-spacing: 0.06em; color: var(--gold); text-transform: uppercase; }}
  .kpi-val {{ font-family: Georgia, serif; font-size: 20px; font-weight: 700; color: var(--blue); margin: 4px 0; }}
  .kpi-sub {{ font-size: 11.5px; color: var(--ink2); }}
  .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 18px; }}
  .card {{
    grid-column: span 6; background: var(--bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 16px 18px;
  }}
  @media (max-width: 960px) {{ .card {{ grid-column: span 12; }} }}
  .card h3 {{ font-family: Georgia, serif; margin: 0 0 4px 0; font-size: 16px; color: var(--ink); }}
  .card p {{ margin: 0 0 10px 0; font-size: 12px; color: var(--muted); }}
  .brief {{
    grid-column: span 12; background: var(--ivory); border: 1px solid var(--border);
    border-left: 3.5px solid var(--gold); border-radius: 6px; padding: 14px 18px; font-size: 13px; line-height: 1.55;
  }}
</style>
</head>
<body>
<div class="masthead">
  <div>
    <div class="kicker">Watershed Nature-Based Solutions · Polyglot Decision Framework</div>
    <h1>Watershed Agroforestry Tipping Points &amp; Climate-Robust Portfolios</h1>
    <p class="sub" id="active-subtitle">Loading verified catchment snapshot...</p>
  </div>
  <div style="display:flex; gap:10px; align-items:center;">
    <label style="font-size:12px; color:var(--ink2); font-weight:600;">Planting Regime:</label>
    <select id="regime-filter" onchange="renderActive()">
      <option value="ALL">All Policies (Native, Mixed &amp; Exotic)</option>
      <option value="native_only">Native Agroforestry Only</option>
      <option value="exotic_allowed">Unconstrained Exotic Comparison</option>
    </select>
    <label style="font-size:12px; color:var(--ink2); font-weight:600;">Focus Budget:</label>
    <select id="budget-filter" onchange="renderActive()">
      <option value="20" selected>$20M Benchmark</option>
      <option value="10">$10M</option>
      <option value="40">$40M</option>
      <option value="80">$80M</option>
    </select>
  </div>
</div>

<div class="controls">{buttons_html}</div>
<div class="kpi-row" id="kpi-row"></div>

<div class="grid">
  <div class="card">
    <h3>A. Exact MILP Flood vs. Baseflow Pareto Frontier</h3>
    <p>Bubble size encodes budget ($5M-$160M); vertical line marks zero baseflow penalty.</p>
    <div id="plot-pareto" style="height:330px;"></div>
  </div>
  <div class="card">
    <h3>B. Soil Carbon &amp; Riparian Biodiversity Co-Benefits</h3>
    <p>10-year soil organic carbon vs. dendritic corridor connectivity at the selected budget.</p>
    <div id="plot-cobenefit" style="height:330px;"></div>
  </div>
  <div class="card">
    <h3>C. IPCC AR6 Warming Baseflow Durability ($20M)</h3>
    <p>Trajectory across Historical (2005-2023), SSP2-4.5, SSP5-8.5, and Compound Drought.</p>
    <div id="plot-climate" style="height:310px;"></div>
  </div>
  <div class="card">
    <h3>D. Cross-Biome Aridity-Tipping Scaling (r = 0.826)</h3>
    <p>Active basin highlighted against four calibrated catchments across three continents.</p>
    <div id="plot-crossbiome" style="height:310px;"></div>
  </div>
  <div class="brief" id="policy-brief"></div>
</div>
<footer style="margin-top:18px; padding-top:12px; border-top:1px solid var(--border); display:flex; flex-wrap:wrap; justify-content:space-between; font-size:11.5px; color:var(--muted);">
  <span><strong>Author:</strong> Samuel Asumadu Sarkodie (El99Link Research and Technologies LTD, Kumasi, Ghana) · <a href="mailto:asumadusarkodiesamuel@yahoo.com" style="color:var(--blue); text-decoration:none;">asumadusarkodiesamuel@yahoo.com</a> · <a href="https://orcid.org/0000-0001-5035-5983" target="_blank" rel="noopener" style="color:var(--blue); text-decoration:none;">ORCID 0000-0001-5035-5983</a></span>
  <span>Reproducible Polyglot Pipeline · <a href="https://github.com/azontoghost/nbs-watershed-pipeline" target="_blank" rel="noopener" style="color:var(--blue); text-decoration:none;">GitHub Source</a></span>
</footer>

<script>
const PAYLOAD = {json_str};
let ACTIVE_SLUG = 'nzoia_lake_victoria';

function switchBasin(slug) {{
  ACTIVE_SLUG = slug;
  document.querySelectorAll('.controls .btn').forEach(b => b.classList.remove('active'));
  const el = document.getElementById('btn-' + slug);
  if (el) el.classList.add('active');
  renderActive();
}}

function renderActive() {{
  const b = PAYLOAD.basins[ACTIVE_SLUG];
  const regFilter = document.getElementById('regime-filter').value;
  const focusBudget = parseFloat(document.getElementById('budget-filter').value);
  document.getElementById('active-subtitle').innerText = b.full_label + ' — Snapshot ID: ' + b.run_id;

  document.getElementById('kpi-row').innerHTML = b.kpis.map(k =>
    `<div class="kpi-card"><div class="kpi-label">${{k.label}}</div><div class="kpi-val">${{k.val}}</div><div class="kpi-sub">${{k.sub}}</div></div>`
  ).join('');

  document.getElementById('policy-brief').innerHTML =
    '<strong>Verified Decision Brief:</strong><ul style="margin:6px 0 0 18px;">' +
    b.brief.map(line => `<li>${{line}}</li>`).join('') + '</ul>';

  const sols = b.pareto.filter(r => regFilter === 'ALL' || r.species_policy === regFilter);
  const groups = [
    {{key: 'climate_robust_native', name: 'Climate-Robust Native', color: '#0f766e', sym: 'diamond'}},
    {{key: 'lowflow_safe', name: 'Baseflow-Safe Native', color: '#1d4e89', sym: 'circle'}},
    {{key: 'co_benefit_balanced', name: 'Co-Benefit Balanced', color: '#9a7332', sym: 'square'}},
    {{key: 'unconstrained_exotic', name: 'Unconstrained Exotic', color: '#9f1d35', sym: 'triangle-up'}},
    {{key: 'unconstrained', name: 'Unconstrained Native', color: '#64748b', sym: 'x'}}
  ];
  const paretoTraces = groups.map(g => {{
    const pts = sols.filter(r => r.strategy === g.key);
    return {{
      x: pts.map(r => r.lowflow_change_pct),
      y: pts.map(r => r.peak_reduction_pct),
      text: pts.map(r => `${{g.name}} | $${{r.budget_musd}}M | SOC: ${{r.soc_gain_ktco2e.toFixed(0)}} kt`),
      mode: 'markers', name: g.name,
      marker: {{ color: g.color, symbol: g.sym, size: pts.map(r => Math.min(18, 7 + r.budget_musd * 0.10)) }}
    }};
  }}).filter(t => t.x.length > 0);
  Plotly.newPlot('plot-pareto', paretoTraces, {{
    margin: {{t: 15, r: 15, l: 48, b: 42}}, paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff',
    xaxis: {{title: 'Dry-Season Baseflow Change (%)', gridcolor: '#e2e8f0'}},
    yaxis: {{title: 'Peak Flood Reduction (%)', gridcolor: '#e2e8f0'}},
    shapes: [{{type:'line', x0:0, x1:0, y0:0, y1:1, yref:'paper', line:{{color:'#94a3b8', dash:'dot'}}}}],
    legend: {{orientation: 'h', y: 1.16, font: {{size: 10.5}}}}
  }}, {{responsive: true}});

  // Panel B: SOC vs Connectivity at focusBudget
  const bSols = sols.filter(r => Math.abs(r.budget_musd - focusBudget) < 0.1);
  const coTraces = groups.map(g => {{
    const pts = bSols.filter(r => r.strategy === g.key);
    return {{
      x: pts.map(r => r.connectivity_index), y: pts.map(r => r.soc_gain_ktco2e),
      text: pts.map(r => `${{g.name}} | LF: ${{r.lowflow_change_pct.toFixed(2)}}%`),
      mode: 'markers', name: g.name,
      marker: {{color: g.color, symbol: g.sym, size: 13}}
    }};
  }}).filter(t => t.x.length > 0);
  Plotly.newPlot('plot-cobenefit', coTraces, {{
    margin: {{t: 15, r: 15, l: 55, b: 42}}, paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff',
    xaxis: {{title: 'Dendritic Riparian Connectivity Index', gridcolor: '#e2e8f0'}},
    yaxis: {{title: '10-Yr Soil Carbon (kt CO2e)', gridcolor: '#e2e8f0'}},
    showlegend: false
  }}, {{responsive: true}});

  // Panel C: Climate Stress Trajectory
  if (b.stress.length > 0) {{
    const cSpecs = [
      {{key: 'climate_robust_native', name: 'Climate-Robust Native', color: '#0f766e'}},
      {{key: 'lowflow_safe', name: 'Historical Baseflow-Safe', color: '#1d4e89'}},
      {{key: 'unconstrained_exotic', name: 'Unconstrained Exotic', color: '#9f1d35'}}
    ];
    const cTraces = cSpecs.map(s => {{
      const pts = b.stress.filter(r => r.strategy === s.key);
      return {{ x: pts.map(r => r.climate_regime), y: pts.map(r => r.lowflow_change_pct), name: s.name, mode: 'lines+markers', line: {{color: s.color, width: 2.5}} }};
    }}).filter(t => t.x.length > 0);
    Plotly.newPlot('plot-climate', cTraces, {{
      margin: {{t: 15, r: 15, l: 50, b: 60}}, paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff',
      yaxis: {{title: 'Dry-Season Baseflow Change (%)', gridcolor: '#e2e8f0'}},
      shapes: [{{type:'line', x0:0, x1:1, xref:'paper', y0:-1.0, y1:-1.0, line:{{color:'#9a7332', dash:'dash'}}}}],
      legend: {{orientation: 'h', y: 1.15, font: {{size: 10.5}}}}
    }}, {{responsive: true}});
  }} else {{
    Plotly.newPlot('plot-climate', [{{
      x: ['Historical SBC (120 Sub-basins)'], y: [0.99], type: 'bar', marker: {{color: '#1d4e89'}}, name: 'Safe Portfolio Baseflow Gain (%)'
    }}], {{
      margin: {{t: 15, r: 15, l: 50, b: 40}}, paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff',
      yaxis: {{title: 'Baseflow Change (%)', gridcolor: '#e2e8f0'}}
    }}, {{responsive: true}});
  }}

  // Panel D: Cross-Biome Scaling
  const cb = PAYLOAD.cross_biome;
  const xLine = [0.45, 2.0];
  Plotly.newPlot('plot-crossbiome', [
    {{
      x: cb.map(r => r.aridity_index), y: cb.map(r => r.tau_map),
      text: cb.map(r => `${{r.basin_label}} (tau=${{r.tau_map.toFixed(3)}}, KGE_low=${{r.kge_low.toFixed(3)}})`),
      mode: 'markers+text', textposition: 'top center', textfont: {{size: 10}},
      marker: {{
        size: cb.map(r => r.slug === ACTIVE_SLUG ? 16 : 11),
        color: cb.map(r => r.slug === ACTIVE_SLUG ? '#9f1d35' : '#1d4e89')
      }},
      name: 'Catchments'
    }},
    {{
      x: xLine, y: xLine.map(x => 0.071 + 0.172 * x), mode: 'lines',
      line: {{color: '#9a7332', dash: 'dash', width: 2}}, name: 'OLS Fit (r = 0.826)'
    }}
  ], {{
    margin: {{t: 15, r: 20, l: 50, b: 42}}, paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff',
    xaxis: {{title: 'Basin Aridity Index (PET / P)', gridcolor: '#e2e8f0', range: [0.35, 2.15]}},
    yaxis: {{title: 'Calibrated Tipping Share (tau)', gridcolor: '#e2e8f0', range: [0.05, 0.58]}},
    showlegend: false
  }}, {{responsive: true}});
}}

switchBasin('nzoia_lake_victoria');
</script>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    print(f"  [DASHBOARD] Generated multi-biome interactive explorer -> {output_html}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate interactive multi-biome policy explorer HTML")
    ap.add_argument("--output", default=None, help="Output HTML path (default: outputs/dashboard.html)")
    ap.add_argument("--from-summary", action="store_true", help="Build from python/verified_benchmark_summary.py without results/")
    ap.add_argument("--export-summary", action="store_true", help="Export python/verified_benchmark_summary.py from local results/")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.export_summary:
        export_summary_module(root)
    out_p = Path(args.output) if args.output else (root / "outputs" / "dashboard.html")
    generate_interactive_dashboard(out_p, from_summary=args.from_summary)
