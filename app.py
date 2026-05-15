"""
Power Grid Predictive Monitoring - Real-World Dashboard
File: app.py   |   Run: python -m streamlit run app.py
"""
import streamlit as st, requests, pandas as pd, plotly.graph_objects as go
import math, os, json, ast, base64, random

st.set_page_config(page_title="Power Grid Monitor", page_icon="⚡", layout="wide")

API_BASE = "http://127.0.0.1:8000"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOAD_MAP = {"Commercial": 0, "Industrial": 1, "Residential": 2}
STATUS_CLR = {"NOMINAL": "#22c55e", "WARNING": "#eab308", "CRITICAL INSTABILITY": "#ef4444"}
LOAD_ICON = {0: "🏢", 1: "🏭", 2: "🏠"}
LOAD_LABEL = {0: "Commercial", 1: "Industrial", 2: "Residential"}

# ── Realistic location names per load type ───────────────────────────────────
RES_NAMES = ["Maple Heights Apt.", "Oakwood Residency", "Sunrise Villa", "Lakeview Colony",
    "Cedar Lane Homes", "Hilltop Society", "Greenfield Estate", "River Bend Housing",
    "Palm Grove Apt.", "Silver Oak Residency", "Parkside Villas", "Rosewood Colony",
    "Meadow Brook Homes", "Pine Crest Society", "Valley View Apt.", "Willowdale Estate",
    "Harmony Heights", "Crescent Park Homes", "Sunnyside Residency", "Blue Ridge Apt."]
IND_NAMES = ["Steelworks Plant A", "Metro Auto Factory", "Bharat Chemicals Ltd.", "TechFab Mfg. Unit",
    "Apex Textiles Mill", "PowerSteel Foundry", "Continental Plastics", "National Cement Works",
    "Precision Engg. Hub", "Heavy Forge Industries", "Reliance Refinery Stn.", "Atlas Machinery Co.",
    "Pioneer Electronics", "Titan Fabrication Yd.", "IndoSteel Rolling Mill", "Quantum Pharma Plant",
    "GreenEnergy Turbines", "NexGen Assembly Line", "United Alloys Smelter", "CoreTech Data Center"]
COM_NAMES = ["Central Plaza Mall", "City Square Market", "Metro Business Park", "Grand Hyatt Hotel",
    "Westside Shopping Hub", "Fortune Towers Office", "Civic Hospital Complex", "Star Cinema Multiplex",
    "University Campus", "Railway Station Complex", "Airport Terminal Block", "Govt. Admin Building",
    "Heritage Convention Ctr", "Sunrise IT Park", "Emerald Bank HQ", "District Court Complex",
    "Sports Arena Stadium", "Lighthouse Academy", "Galaxy Retail Center", "Prestige Trade Tower"]

def get_location_name(node_id, load_type_code):
    """Assign a deterministic realistic name based on node_id and load type."""
    random.seed(node_id * 7 + load_type_code)
    if load_type_code == 2: return random.choice(RES_NAMES)
    elif load_type_code == 1: return random.choice(IND_NAMES)
    else: return random.choice(COM_NAMES)

# ── City-style node positions (spread across a city grid) ────────────────────
def generate_city_positions(node_ids, snapshot):
    """Position nodes in a city-like layout, clustered by zone."""
    random.seed(42)
    positions = {}
    for nid in node_ids:
        row = snapshot[snapshot["node_id"] == nid].iloc[0]
        lt = int(row["load_type"])
        # Industrial: outer ring / edges. Commercial: center. Residential: spread
        if lt == 1:  # Industrial - edges of city
            angle = random.uniform(0, 2 * math.pi)
            r = random.uniform(7, 10)
            positions[nid] = (r * math.cos(angle), r * math.sin(angle))
        elif lt == 0:  # Commercial - city center
            positions[nid] = (random.uniform(-4, 4), random.uniform(-4, 4))
        else:  # Residential - suburbs
            angle = random.uniform(0, 2 * math.pi)
            r = random.uniform(3, 8)
            positions[nid] = (r * math.cos(angle), r * math.sin(angle))
    return positions

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""<style>
.main .block-container{padding-top:.8rem;max-width:1500px}
.hdr{background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);border-radius:14px;
padding:1.3rem 2rem;margin-bottom:.8rem;border:1px solid rgba(255,255,255,.08)}
.hdr h1{color:#fff;font-size:1.7rem;margin:0}.hdr p{color:rgba(255,255,255,.5);font-size:.82rem;margin:.15rem 0 0}
.kpi{background:linear-gradient(145deg,#1a1a2e,#16213e);border-radius:12px;padding:1rem;
text-align:center;border:1px solid rgba(255,255,255,.06)}
.kpi h4{color:#94a3b8;font-size:.65rem;text-transform:uppercase;letter-spacing:1px;margin:0}
.kpi .v{font-size:1.8rem;font-weight:700;margin:.2rem 0 0}
.loc-card{background:linear-gradient(145deg,#1a1a2e,#16213e);border-radius:10px;
padding:1rem 1.2rem;border:1px solid rgba(255,255,255,.06);margin-bottom:.5rem}
.loc-card .icon{font-size:1.3rem}.loc-card .nm{font-weight:600;color:#e2e8f0;font-size:.9rem}
.loc-card .sub{color:#64748b;font-size:.72rem}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="hdr"><h1>⚡ Power Grid Predictive Monitor</h1>'
    '<p>City-Wide Distribution Network · Real-Time Outage Detection · 48 Monitored Locations</p></div>',
    unsafe_allow_html=True)

# ── Load data ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_latest_nodes():
    csv_files = [f for f in os.listdir(SCRIPT_DIR) if f.endswith(".csv")]
    if not csv_files: return None
    df = pd.read_csv(os.path.join(SCRIPT_DIR, csv_files[0]))
    snapshot = df[df["timestamp"] == df["timestamp"].max()].copy()
    snapshot["load_type_label"] = snapshot["load_type"]
    snapshot["load_type"] = snapshot["load_type"].map(LOAD_MAP)
    return snapshot.sort_values("node_id").reset_index(drop=True)

snapshot = load_latest_nodes()
if snapshot is None: st.error("No CSV found."); st.stop()

FEAT = ["voltage_level","active_power_kw","reactive_power_kvar","power_loss_kw",
    "resistance_ohm","load_type","switch_status","breaker_event","power_factor",
    "rolling_avg_power_kw","lag1_active_power_kw","load_gradient_kw","pca_component_1","pca_component_2"]
payload = [{"node_id": int(r["node_id"]), **{c: float(r[c]) for c in FEAT}} for _, r in snapshot.iterrows()]

try:
    resp = requests.post(f"{API_BASE}/predict_batch", json={"nodes": payload}, timeout=15)
    resp.raise_for_status(); batch = resp.json()
except requests.exceptions.ConnectionError:
    st.error("❌ Backend offline — run `python backend.py`"); st.stop()
except Exception as e:
    st.error(f"Error: {e}"); st.stop()

preds = {p["node_id"]: p for p in batch["predictions"]}

# ── KPIs ─────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
with k1: st.markdown(f'<div class="kpi"><h4>Monitored Locations</h4><div class="v" style="color:#818cf8">{batch["total_nodes"]}</div></div>', unsafe_allow_html=True)
with k2: st.markdown(f'<div class="kpi"><h4>🟢 Stable</h4><div class="v" style="color:#22c55e">{batch["nominal_count"]}</div></div>', unsafe_allow_html=True)
with k3: st.markdown(f'<div class="kpi"><h4>🟡 At Risk</h4><div class="v" style="color:#eab308">{batch["warning_count"]}</div></div>', unsafe_allow_html=True)
with k4: st.markdown(f'<div class="kpi"><h4>🔴 Outage Risk</h4><div class="v" style="color:#ef4444">{batch["critical_count"]}</div></div>', unsafe_allow_html=True)
health = batch["nominal_count"] / batch["total_nodes"] * 100
with k5: st.markdown(f'<div class="kpi"><h4>Grid Health</h4><div class="v" style="color:{"#22c55e" if health>60 else "#eab308" if health>30 else "#ef4444"}">{health:.0f}%</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ── Build city map ───────────────────────────────────────────────────────────
node_ids = snapshot["node_id"].tolist()
positions = generate_city_positions(node_ids, snapshot)

# Load background image
bg_path = os.path.join(SCRIPT_DIR, "city_map_bg.png")
bg_img = None
if os.path.exists(bg_path):
    with open(bg_path, "rb") as f:
        bg_img = base64.b64encode(f.read()).decode()

# Parse edges
edges = set()
for _, row in snapshot.iterrows():
    nid = int(row["node_id"])
    try:
        for t in ast.literal_eval(row["connected_nodes"]):
            if t in positions: edges.add((min(nid, t), max(nid, t)))
    except: pass

# Edge traces (power lines)
ex, ey = [], []
for a, b in edges:
    ex += [positions[a][0], positions[b][0], None]
    ey += [positions[a][1], positions[b][1], None]

# Node traces — grouped by status for layering
graph_col, alert_col = st.columns([3, 1])
with graph_col:
    st.markdown("#### 🗺️ City Grid — Live Outage Map")
    fig = go.Figure()

    # Background image
    if bg_img:
        fig.add_layout_image(
            dict(source=f"data:image/png;base64,{bg_img}",
                 xref="x", yref="y", x=-12, y=12, sizex=24, sizey=24,
                 sizing="stretch", opacity=0.25, layer="below"))

    # Power lines
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines",
        line=dict(width=0.6, color="rgba(100,130,180,.2)"),
        hoverinfo="none", showlegend=False))

    # Build per-node data
    symbols = {"NOMINAL": "circle", "WARNING": "diamond", "CRITICAL INSTABILITY": "star"}
    for status_key, status_label, color in [
        ("NOMINAL", "Stable", "#22c55e"),
        ("WARNING", "At Risk", "#eab308"),
        ("CRITICAL INSTABILITY", "⚠ Outage Risk", "#ef4444")]:
        nx, ny, texts, hovers, szs = [], [], [], [], []
        for nid in node_ids:
            p = preds.get(nid, {})
            if p.get("status") != status_key: continue
            row = snapshot[snapshot["node_id"] == nid].iloc[0]
            lt = int(row["load_type"])
            loc_name = get_location_name(nid, lt)
            icon = LOAD_ICON[lt]
            nx.append(positions[nid][0]); ny.append(positions[nid][1])
            texts.append(f"{icon}")
            szs.append(30 if status_key == "CRITICAL INSTABILITY" else 22 if status_key == "WARNING" else 16)
            hovers.append(
                f"<b>{icon} {loc_name}</b><br>"
                f"<b>Node {nid}</b> · {LOAD_LABEL[lt]}<br>"
                f"{'━' * 22}<br>"
                f"Status: <b style='color:{color}'>{status_key}</b><br>"
                f"Outage Risk: <b>{p.get('fault_probability_pct', 0)}%</b><br>"
                f"{'━' * 22}<br>"
                f"Voltage: {row['voltage_level']:.1f} V<br>"
                f"Active Power: {row['active_power_kw']:.1f} kW<br>"
                f"Power Loss: {row['power_loss_kw']:.1f} kW<br>"
                f"Power Factor: {row['power_factor']:.3f}<br>"
                f"Breaker: {'⚠ TRIPPED' if row['breaker_event']==1 else '✅ Normal'}")
        if nx:
            fig.add_trace(go.Scatter(x=nx, y=ny, mode="markers+text",
                text=texts, textposition="middle center",
                textfont=dict(size=11),
                marker=dict(size=szs, color=color, opacity=0.9,
                    line=dict(width=2, color="white" if status_key=="CRITICAL INSTABILITY" else "rgba(255,255,255,.3)"),
                    symbol=symbols.get(status_key, "circle")),
                hovertext=hovers, hoverinfo="text", name=status_label))

    fig.update_layout(
        plot_bgcolor="#0f172a", paper_bgcolor="#0f172a",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-12, 12]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-12, 12], scaleanchor="x"),
        margin=dict(l=5, r=5, t=5, b=5), height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="center", x=0.5,
            font=dict(color="white", size=11), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1e293b", font_size=12, font_color="white", bordercolor="rgba(255,255,255,.15)"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("🏠 Residential  ·  🏭 Industrial  ·  🏢 Commercial  |  Hover over any location for details  |  ⭐ = Outage Risk  ◆ = At Risk  ● = Stable")

# ── Alert panel ──────────────────────────────────────────────────────────────
with alert_col:
    st.markdown("#### 🚨 Outage Alerts")
    alerts = sorted([p for p in batch["predictions"] if p["status"] != "NOMINAL"],
                    key=lambda x: x["fault_probability"], reverse=True)
    if not alerts:
        st.success("✅ All locations stable.")
    else:
        for nd in alerts[:12]:  # Show top 12
            nid = nd["node_id"]
            row = snapshot[snapshot["node_id"] == nid].iloc[0]
            lt = int(row["load_type"])
            loc = get_location_name(nid, lt)
            icon = LOAD_ICON[lt]
            clr = STATUS_CLR[nd["status"]]
            tag = "OUTAGE RISK" if nd["status"] == "CRITICAL INSTABILITY" else "AT RISK"
            st.markdown(
                f'<div class="loc-card" style="border-left:3px solid {clr}">'
                f'<span class="icon">{icon}</span> <span class="nm">{loc}</span><br>'
                f'<span class="sub">Node {nid} · {LOAD_LABEL[lt]}</span><br>'
                f'<span style="color:{clr};font-weight:700;font-size:.95rem">{nd["fault_probability_pct"]}%</span>'
                f' <span style="color:{clr};font-size:.7rem;font-weight:600">{tag}</span>'
                f'</div>', unsafe_allow_html=True)
        if len(alerts) > 12:
            st.caption(f"+{len(alerts)-12} more alerts below in table")

# ── Full table ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 📋 All Monitored Locations — Detailed Status")
rows = []
for _, row in snapshot.iterrows():
    nid = int(row["node_id"]); p = preds.get(nid, {}); lt = int(row["load_type"])
    rows.append({
        "": LOAD_ICON[lt],
        "Location": get_location_name(nid, lt),
        "Node": nid, "Type": LOAD_LABEL[lt],
        "Status": p.get("status", "-"),
        "Outage Risk %": p.get("fault_probability_pct", 0),
        "Voltage (V)": round(row["voltage_level"], 1),
        "Power (kW)": round(row["active_power_kw"], 1),
        "Loss (kW)": round(row["power_loss_kw"], 1),
        "PF": round(row["power_factor"], 3),
        "Breaker": "⚠ TRIP" if row["breaker_event"] == 1 else "✅ OK",
    })
df_t = pd.DataFrame(rows)
def clr_status(v):
    c = STATUS_CLR.get(v, "#fff")
    return f"color:{c};font-weight:700"
st.dataframe(df_t.style.map(clr_status, subset=["Status"]), use_container_width=True, height=420)

# ── Manual predictor ─────────────────────────────────────────────────────────
with st.expander("🔧 Manual Location Analysis — Custom Telemetry Input", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        mv = st.slider("Voltage (V)", 200.0, 260.0, 230.0, 0.5)
        ma = st.slider("Active Power (kW)", 0.0, 500.0, 180.0, 1.0)
        mr = st.slider("Reactive Power (kVAR)", 0.0, 200.0, 70.0, 1.0)
        ml = st.slider("Power Loss (kW)", 0.0, 150.0, 15.0, 0.5)
    with c2:
        mres = st.slider("Resistance (Ω)", 0.0, 2.0, 0.55, 0.01)
        mpf = st.slider("Power Factor", 0.80, 1.00, 0.94, 0.005)
        mlt = st.selectbox("Location Type", ["Commercial", "Industrial", "Residential"], index=1)
        msw = st.selectbox("Switch", [0,1], 1, format_func=lambda x: "Closed" if x else "Open")
    with c3:
        mbr = st.selectbox("Breaker", [0,1], 0, format_func=lambda x: "Tripped" if x else "Normal")
        mra = st.slider("Rolling Avg (kW)", 0.0, 400.0, 155.0, 1.0)
        mla = st.slider("Lag-1 Power (kW)", 0.0, 400.0, 170.0, 1.0)
        mgr = st.slider("Load Gradient", -100.0, 100.0, -5.0, 0.5)
    with c4:
        mp1 = st.slider("PCA-1", -5.0, 5.0, 0.2, 0.01)
        mp2 = st.slider("PCA-2", -5.0, 5.0, -0.3, 0.01)
    if st.button("🔍 Predict Outage Risk", type="primary"):
        p = {"voltage_level":mv,"active_power_kw":ma,"reactive_power_kvar":mr,"power_loss_kw":ml,
             "resistance_ohm":mres,"load_type":LOAD_MAP[mlt],"switch_status":msw,"breaker_event":mbr,
             "power_factor":mpf,"rolling_avg_power_kw":mra,"lag1_active_power_kw":mla,
             "load_gradient_kw":mgr,"pca_component_1":mp1,"pca_component_2":mp2}
        try:
            r = requests.post(f"{API_BASE}/predict", json=p, timeout=10)
            if r.ok:
                res = r.json()
                if res["status"]=="CRITICAL INSTABILITY": st.error(f"🚨 HIGH OUTAGE RISK — {res['fault_probability_pct']}%")
                elif res["status"]=="WARNING": st.warning(f"⚠️ ELEVATED RISK — {res['fault_probability_pct']}%")
                else: st.success(f"✅ STABLE — {res['fault_probability_pct']}% outage probability")
                st.json(res)
        except Exception as e: st.error(f"Error: {e}")

st.caption("Power Grid Predictive Monitoring · PBL Semester 2 · XGBoost + FastAPI + Streamlit")
