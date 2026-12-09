"""

Dashboard: the whole project in one place, organized by the hypotheses

Pages:
    Overview = headline numbers, the crash funnel, where crashes happen, and the verdict for H1 to H5
    Crash replay = find any detected crash, watch the backup grow and clear (heatmap, map, animation)
    H1 Detection = when sensors see crashes, how long and how far they spread, false alarms network-wide
    H2 Spatial models = Kalman filter and 15 min forecasting results (do neighbor sensors help?)
    H3 Fragility = which 2 mile segments recover slowest after controls, on a map
    H4/H5 Impact and conditions = early impact prediction, rain and peak hours

Numbers are computed live from the project files, except the model results (H2, H4 and the H3 effects),
which are typed in from the result tables of kalman_fill.py, train_gbm.py, train_gnn.py, impact_model.py
and fragility.py

Run from the project root:
    pip install streamlit plotly
    streamlit run src/dashboard.py

Needs crash_heatmap.py (for window()). Run after fragility.py, load_weather.py and false_alarms.py
(the false alarm section is skipped if slowdown_events.csv is missing)

"""

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

from crash_heatmap import window

LABELS_FILE = "data/processed/crash_labels_weather.parquet"
STATIONS_FILE = "data/processed/graph/stations.parquet"
PROFILE_FILE = "data/processed/profile.parquet"
FRAGILITY_FILE = "data/processed/fragility.csv"
EVENTS_FILE = "data/processed/slowdown_events.csv"

FEATURED_ID = 23266811 # Dec 9 2025, 8:30 AM, I-15 S (the crash in fig9), replay opens on it
SEGMENT_MI = 2.0 # same as fragility.py
DROP_MPH = 20 # congested = at least this far below normal, same as label_incidents.py
MAP_STYLE = "carto-positron"

# colors
RED, GRAY, BLUE, GREEN, AMBER = "#c0392b", "#bdc3c7", "#2e6fb7", "#2e8b57", "#d68910"
VERDICT_COLOR = {"Supported": "green", "Partly supported": "orange", "Not supported": "red"}

# results typed in from the result tables (test set July to September)
KALMAN = pd.DataFrame([ # kalman_fill.py, error filling hidden real readings (mph)
    ("Normal profile", 3.26, 4.24, 20.66),
    ("Nearest sensor", 3.18, 3.98, 15.14),
    ("Average of neighbors", 2.93, 3.68, 14.15),
    ("Kalman filter", 2.85, 3.59, 14.14),
], columns=["Method", "All", "Peak", "During crashes"])

FORECAST = pd.DataFrame([ # train_gbm.py and train_gnn.py, 15 min ahead (mph)
    ("Normal profile", "baseline", 3.20, 17.78),
    ("Persistence (speed now)", "baseline", 2.23, 6.85),
    ("GBM, own sensor", "gradient boosting", 1.97, 6.34),
    ("GBM, 2 neighbors each way", "gradient boosting", 1.95, 6.21),
    ("GNN, no links", "graph neural network", 1.97, 6.66),
    ("GNN, plain freeway links", "graph neural network", 2.02, 6.99),
    ("GNN, directed freeway links", "graph neural network", 1.94, 6.47),
    ("GNN, directed + interchange", "graph neural network", 1.94, 6.44),
], columns=["Model", "Family", "All hours", "During crashes"])

IMPACT = pd.DataFrame([ # impact_model.py, 346 test crashes, mean absolute error
    ("Overall median", 31.9, 0.73),
    ("Median by severity and peak", 32.4, 0.73),
    ("GBM, no sensor features", 33.6, 0.77),
    ("GBM, with sensor features", 31.9, 0.59),
    ("Backup seen at 15 min (no model)", np.nan, 0.55),
], columns=["Model", "Duration error (min)", "Backup error (mi)"])

EFFECTS = pd.DataFrame([ # fragility.py, multiplier on congestion duration after controls
    ("No injury (vs injury)", 0.76, 0.0005),
    ("Peak hours", 1.00, 0.95),
    ("Rain", 0.91, 0.26),
    ("Lane drop", 0.97, 0.59),
    ("Interchange", 0.81, 0.006),
], columns=["Effect", "Multiplier", "p"])

VERDICTS = [
    ("H1", "Detection", "Partly supported",
     "23% of crashes cause a clear slowdown and 34% of those are seen before the CHP report, "
     "but only 11% of all sudden slowdowns match a CHP incident."),
    ("H2", "Spatial information", "Supported",
     "Neighbors cut crash error the most (Kalman about 30%, GBM 2.1%, directed GNN 2.9%). "
     "Plain graph averaging made it worse."),
    ("H3", "Location fragility", "Partly supported",
     "Segments differ (p < 0.001) and loosely keep their rank, but no single segment is confidently "
     "fragile. Lane drops have no effect, interchanges clear faster."),
    ("H4", "Impact prediction", "Not supported",
     "No model beats the median for duration, or the visible backup for backup length."),
    ("H5", "Conditions", "Not supported",
     "Rain doubles how often crashes happen but not how long they last. Peak-hour crashes are no longer after controls."),
]


# ---------- helpers ----------

def road_name(fwy, d):
    # 15, "S" -> "I-15 S"
    return f"{'SR' if int(fwy) in (60, 91) else 'I'}-{int(fwy)} {d}"


def severity(t):
    # CHP crash type -> injury / no injury / unknown (same as fragility.py)
    t = str(t).lower()
    if "no inj" in t:
        return "no injury"
    if "unkn" in t:
        return "unknown"
    if "inj" in t or "1141" in t or "fatal" in t:
        return "injury" # 1141 = ambulance sent
    return "unknown"


def style(fig, height=380, title=None):
    # same look for every chart
    fig.update_layout(height=height, margin=dict(t=80 if title else 30, b=10, l=10, r=10),
                      title=dict(text=title, x=0, font=dict(size=15)) if title else None,
                      legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0, title=None, font=dict(size=11)),
                      plot_bgcolor="white", font=dict(size=12))
    fig.update_xaxes(showgrid=False, linecolor="#ccc")
    fig.update_yaxes(gridcolor="#eee", linecolor="#ccc")
    return fig


def kpi(col, label, value, sub=None, help=None):
    # a number in a bordered card, with a short gray line under it
    with col.container(border=True):
        st.metric(label, value, help=help)
        st.caption(sub if sub else "\u00a0")


def note(text):
    # a short "how to read this" line under a chart
    st.caption(text)


@st.cache_data
def load():
    # crash labels (with weather), sensors, fragility ranking, normal profile and slowdowns if they exist
    lab = pd.read_parquet(LABELS_FILE)
    lab["detected"] = lab["detected"].fillna(False).astype(bool)
    lab["road"] = [road_name(f, d) for f, d in zip(lab["freeway"], lab["direction"])]
    lab["severity"] = lab["type"].map(severity)
    lab["rain"] = lab["rain"].fillna(False).astype(bool)
    stations = pd.read_parquet(STATIONS_FILE)
    stations["segment"] = (stations["fwy"].astype(str) + stations["dir"] + " mi "
                           + (stations["abs_pm"] // SEGMENT_MI * SEGMENT_MI).astype(int).astype(str))
    frag = pd.read_csv(FRAGILITY_FILE)
    prof = pd.read_parquet(PROFILE_FILE, columns=["station", "weekend", "slot", "median_speed"]) \
        if os.path.exists(PROFILE_FILE) else None
    ev = pd.read_csv(EVENTS_FILE, parse_dates=["time"]) if os.path.exists(EVENTS_FILE) else None
    return lab, stations, frag, prof, ev


@st.cache_data
def crash_window(incident_id):
    # sensors and speeds around one crash, plus the normal speed for the same cells
    lab, stations, _, prof, _ = load()
    c = lab[lab["incident_id"] == incident_id].iloc[0]
    t0, st_win, times, grid = window(c, stations)
    normal = None
    if prof is not None:
        slots = ((times - times.normalize()).total_seconds() // 300).astype(int)
        p = prof[(prof["weekend"] == bool(c["weekend"])) & prof["station"].isin(st_win["station"])]
        normal = p.pivot_table(index="station", columns="slot", values="median_speed") \
            .reindex(index=st_win["station"], columns=slots)
        normal.columns = times
    return t0, st_win, times, grid, normal


# ---------- pages ----------

def overview(lab, stations):
    st.markdown("### Can freeway sensors detect crashes, measure their impact, and find the places that recover slowest?")
    st.markdown("One year (Oct 2025 to Sep 2026) of 5 minute speed data from **991 sensors** on I-10, I-15, I-215, "
                "SR-60 and SR-91 in Caltrans District 8, matched to the **CHP incident log** and **NOAA weather**.")

    lab_ok = lab[lab["labelable"]]
    det = lab_ok[lab_ok["detected"]]
    clean = det[det["clean"]] if "clean" in det.columns else det
    m = st.columns(5)
    kpi(m[0], "Crashes with sensor data", f"{len(lab_ok):,}", help="near a sensor with real readings in at least half the slots")
    kpi(m[1], "Caused a clear slowdown", f"{len(det):,}", f"{len(det) / len(lab_ok):.0%} of them")
    kpi(m[2], "Seen before the CHP report", f"{(det['onset_vs_report_min'] < 0).mean():.0%}",
                f"median onset {det['onset_vs_report_min'].median():+.0f} min")
    kpi(m[3], "Congestion duration", f"{det['congestion_min'].median():.0f} min",
                f"90th pct {det['congestion_min'].quantile(0.9):.0f} min")
    kpi(m[4], "Backup length", f"{det['queue_mi'].median():.1f} mi",
                f"90th pct {det['queue_mi'].quantile(0.9):.1f} mi")

    left, right = st.columns([2, 3])
    with left:
        stages = pd.DataFrame({
            "stage": ["Crashes matched to a sensor", "Enough real sensor data", "Caused a clear slowdown",
                      "Not back-to-back", "Seen before CHP report"],
            "crashes": [len(lab), len(lab_ok), len(det), len(clean), int((det["onset_vs_report_min"] < 0).sum())]})
        fig = go.Figure(go.Funnel(y=stages["stage"], x=stages["crashes"], textinfo="value+percent initial",
                                  marker=dict(color=[GRAY, BLUE, RED, RED, AMBER])))
        st.plotly_chart(style(fig, 400, "From CHP crash to measured impact"), width="stretch")
        note("Each step keeps fewer crashes. Only crashes that cause a clear slowdown can be timed and measured; "
             "crashes that happen inside an existing jam are left out, since their effect cannot be separated.")
    with right:
        show = st.radio("Show", ["All crashes", "Only crashes that caused a slowdown"], horizontal=True, key="ov_map")
        pts = lab_ok if show == "All crashes" else det
        fig = px.density_map(pts.dropna(subset=["latitude", "longitude"]), lat="latitude", lon="longitude",
                             radius=7, zoom=8.2, map_style=MAP_STYLE, color_continuous_scale="YlOrRd",
                             center=dict(lat=33.98, lon=-117.35))
        fig.update_layout(height=430, margin=dict(t=0, b=0, l=0, r=0), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        note("Crash density: brighter = more crashes. Zoom and pan to see individual corridors.")

    left, right = st.columns(2)
    with left:
        h = lab_ok.assign(day=lab_ok["timestamp"].dt.day_name().str[:3], hr=lab_ok["timestamp"].dt.hour)
        grid = h.pivot_table(index="day", columns="hr", values="incident_id", aggfunc="count") \
            .reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).fillna(0)
        fig = px.imshow(grid, color_continuous_scale="Reds", aspect="auto",
                        labels=dict(x="Hour of day", y="", color="crashes"))
        st.plotly_chart(style(fig, 330, "When crashes happen"), width="stretch")
        note("Crash counts by day of week and hour (crashes with real sensor data).")
    with right:
        by = lab_ok.groupby("road").agg(crashes=("incident_id", "size"), detected=("detected", "mean")).reset_index()
        by = by.sort_values("crashes")
        fig = go.Figure(go.Bar(y=by["road"], x=by["crashes"], orientation="h", marker_color=BLUE,
                               text=[f"{d:.0%} slowed traffic" for d in by["detected"]], textposition="outside"))
        fig.update_xaxes(range=[0, by["crashes"].max() * 1.35])
        st.plotly_chart(style(fig, 330, "Crashes per freeway direction"), width="stretch")
        note("Bars count crashes with real sensor data; the label is the share that caused a clear slowdown.")

    st.markdown("#### Hypotheses and verdicts")
    cols = st.columns(5)
    for col, (h_id, name, verdict, evidence) in zip(cols, VERDICTS):
        with col.container(border=True, height=230):
            st.markdown(f"**{h_id} · {name}**")
            st.markdown(f":{VERDICT_COLOR[verdict]}-background[{verdict}]")
            st.caption(evidence)


def replay(lab, stations):
    st.markdown("### Crash replay")
    st.markdown("Pick a crash to see how the slowdown starts, how far the backup reaches, and when traffic recovers. "
                "Every number comes from real sensor readings; gray means the sensor had no real reading.")
    det = lab[lab["labelable"] & lab["detected"]].copy()

    # finder: filters, then a table to pick from
    with st.expander("Find a crash", expanded=True):
        f = st.columns(5)
        roads = ["All"] + sorted(det["road"].unique())
        feat = det[det["incident_id"] == FEATURED_ID]
        road0 = feat["road"].iloc[0] if len(feat) else "All"
        road = f[0].selectbox("Freeway", roads, index=roads.index(road0), key="rp_road")
        months = ["All"] + list(det["timestamp"].dt.to_period("M").sort_values().astype(str).unique())
        month = f[1].selectbox("Month", months, key="rp_month")
        min_backup = f[2].slider("Backup at least (mi)", 0.0, 6.0, 1.0, 0.5, key="rp_backup")
        sev = f[3].selectbox("Severity", ["All", "injury", "no injury", "unknown"], key="rp_sev")
        flags = f[4].multiselect("Only", ["seen before CHP", "rain", "peak hours", "no back-to-back"],
                                 default=["no back-to-back"], key="rp_flags")
        pick = det
        if road != "All":
            pick = pick[pick["road"] == road]
        if month != "All":
            pick = pick[pick["timestamp"].dt.to_period("M").astype(str) == month]
        if sev != "All":
            pick = pick[pick["severity"] == sev]
        pick = pick[pick["queue_mi"].fillna(0) >= min_backup]
        if "seen before CHP" in flags:
            pick = pick[pick["onset_vs_report_min"] < 0]
        if "rain" in flags:
            pick = pick[pick["rain"]]
        if "peak hours" in flags:
            pick = pick[pick["peak"]]
        if "no back-to-back" in flags and "clean" in pick.columns:
            pick = pick[pick["clean"] | (pick["incident_id"] == FEATURED_ID)]
        if pick.empty:
            st.info("no crash matches these filters")
            return
        pick = pick.sort_values("queue_mi", ascending=False).reset_index(drop=True)
        table = pd.DataFrame({
            "date": pick["timestamp"].dt.strftime("%a %b %d %Y, %I:%M %p"), "road": pick["road"],
            "near": pick["location"], "severity": pick["severity"],
            "seen vs CHP (min)": pick["onset_vs_report_min"], "congested (min)": pick["congestion_min"],
            "backup (mi)": pick["queue_mi"], "rain": pick["rain"]})
        st.caption(f"{len(pick):,} crashes match, longest backups first. Click a row to replay it.")
        sel = st.dataframe(table, hide_index=True, width="stretch", height=230,
                           on_select="rerun", selection_mode="single-row", key="rp_table")
    rows = sel.selection.rows if sel is not None and hasattr(sel, "selection") else []
    ids = pick["incident_id"].tolist()
    i = rows[0] if rows else (ids.index(FEATURED_ID) if FEATURED_ID in ids else 0)
    c = pick.iloc[i]

    try:
        t0, st_win, times, grid, normal = crash_window(c["incident_id"])
    except (IndexError, FileNotFoundError):
        st.warning("no 5 min data or sensor for this crash, pick another one")
        return

    # the crash in one sentence
    report = c["timestamp"]
    onset = c["onset_vs_report_min"]
    seen = report + pd.Timedelta(minutes=onset)
    cleared = seen + pd.Timedelta(minutes=c["congestion_min"])
    when = f"{abs(onset):.0f} min **before**" if onset < 0 else ("**at the same time as**" if onset == 0 else f"{onset:.0f} min after")
    st.markdown(f"#### {c['road']} · {report:%A %b %d %Y}")
    st.markdown(f"CHP logged a **{c['severity']}** crash near *{c['location']}* at **{report:%I:%M %p}**. "
                f"Sensors flagged the slowdown at **{seen:%I:%M %p}**, {when} the report. "
                f"The backup reached **{c['queue_mi']:.1f} miles** upstream and traffic recovered at "
                f"**{cleared:%I:%M %p}**, after **{c['congestion_min']:.0f} minutes**"
                + (" (in rain)." if c["rain"] else "."))
    m = st.columns(5)
    kpi(m[0], "CHP report", f"{report:%I:%M %p}")
    kpi(m[1], "Sensors saw it", f"{onset:+.0f} min",
        "before the CHP report" if onset < 0 else ("same 5 min slot as the report" if onset == 0 else "after the CHP report"))
    kpi(m[2], "Congested for", f"{c['congestion_min']:.0f} min")
    kpi(m[3], "Backup", f"{c['queue_mi']:.1f} mi")
    kpi(m[4], "Slowest speed", f"{c['min_speed']:.0f} mph" if pd.notna(c["min_speed"]) else "n/a")

    mins = ((times - t0).total_seconds() / 60).to_numpy()
    miles = st_win["miles_up"].to_numpy()
    speed = grid.to_numpy(dtype=float)
    drop = (normal.to_numpy(dtype=float) - speed) if normal is not None else None

    left, right = st.columns([3, 2])
    with left:
        views = ["Speed (mph)", "Below normal (mph)"] if drop is not None else ["Speed (mph)"]
        view = st.radio("Color by", views, horizontal=True, key="rp_view")
        if view == "Speed (mph)":
            z, scale, zmin, zmax, unit = speed, "RdYlGn", 0, 75, "mph"
        else:
            z, scale, zmin, zmax, unit = drop, [[0, "#f7f7f7"], [0.5, "#fdae61"], [0.5001, "#d7301f"], [1, "#67000d"]], 0, 40, "below normal"
        fig = go.Figure(go.Heatmap(
            z=z, x=mins, y=miles, zmin=zmin, zmax=zmax, colorscale=scale,
            colorbar=dict(title=unit, thickness=12),
            hovertemplate="%{x:+.0f} min, %{y:.2f} mi upstream: %{z:.0f} " + unit + "<extra></extra>"))
        rec = onset + c["congestion_min"]
        fig.add_vline(x=0, line_dash="dash", line_width=1.2)
        fig.add_vline(x=onset, line_width=2)
        fig.add_vline(x=rec, line_dash="dot", line_width=1.5)
        fig.add_hline(y=c["queue_mi"], line_dash="dot", line_width=1, line_color="#333")
        for x, text, shift in [(0, "CHP report", 34), (onset, "sensors saw it", 18), (rec, "recovered", 2)]:
            fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, yshift=shift,
                               xanchor="left", font=dict(size=11))
        fig.add_annotation(x=mins.max(), y=c["queue_mi"], text=f"backup {c['queue_mi']:.1f} mi", showarrow=False,
                           xanchor="right", yshift=-9, font=dict(size=11), bgcolor="rgba(255,255,255,0.7)")
        fig.add_hline(y=0, line_width=0.8, line_color="#333")
        fig.update_yaxes(autorange="reversed", title="Miles upstream of the crash (0 = crash)")
        fig.update_xaxes(title="Minutes from the CHP report")
        fig.update_layout(plot_bgcolor="#d9d8d4", height=450, margin=dict(t=60, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")
        note("Each row is a sensor, each column 5 minutes. The red wedge growing downward is the backup spreading "
             f"upstream. In 'below normal' view, dark red = at least {DROP_MPH} mph below normal (the congestion rule).")
    with right:
        # where the crash is, sensors colored by their worst drop while congested
        k = (mins >= onset) & (mins <= onset + c["congestion_min"])
        worst = np.nanmax(drop[:, k], axis=1) if drop is not None and k.any() and np.isfinite(drop[:, k]).any() else \
            np.nanmin(speed[:, k], axis=1) if k.any() else np.full(len(miles), np.nan)
        sw = st_win.assign(worst=worst)
        fig = go.Figure()
        fig.add_trace(go.Scattermap(lat=sw["latitude"], lon=sw["longitude"], mode="markers",
                                    marker=dict(size=13, color=sw["worst"], colorscale="Reds" if drop is not None else "RdYlGn",
                                                cmin=0, cmax=40 if drop is not None else 75, showscale=False),
                                    text=[f"{n} · {mu:+.1f} mi · worst {w:.0f}" for n, mu, w in zip(sw["name"], sw["miles_up"], sw["worst"])],
                                    hoverinfo="text", name="sensors"))
        fig.add_trace(go.Scattermap(lat=[c["latitude"]], lon=[c["longitude"]], mode="markers",
                                    marker=dict(size=20, color="black", symbol="circle"), name="crash", hoverinfo="name"))
        fig.update_layout(map=dict(style=MAP_STYLE, center=dict(lat=float(sw["latitude"].mean()), lon=float(sw["longitude"].mean())), zoom=11),
                          height=470, margin=dict(t=0, b=0, l=0, r=0), showlegend=False)
        st.plotly_chart(fig, width="stretch")
        note("Black dot = crash. Sensors are colored by how far below normal they got while congested (darker = worse).")

    # animation: speed along the road vs normal, every 5 min
    st.markdown("##### Replay along the road")
    norm = normal.to_numpy(dtype=float) if normal is not None else None
    colors = lambda k: ["#d7301f" if (norm is not None and np.isfinite(norm[j, k]) and norm[j, k] - speed[j, k] >= DROP_MPH)
                        else "#2e8b57" for j in range(len(miles))]
    def traces(k):
        tr = [go.Bar(x=miles, y=speed[:, k], marker_color=colors(k), width=0.3, name="speed now",
                     hovertemplate="%{x:.2f} mi: %{y:.0f} mph<extra></extra>")]
        if norm is not None:
            tr.append(go.Scatter(x=miles, y=norm[:, k], mode="lines", line=dict(color="#333", dash="dot"), name="normal speed"))
        return tr
    frames = [go.Frame(data=traces(k), name=f"{m:+.0f}") for k, m in enumerate(mins)]
    fig = go.Figure(data=traces(0), frames=frames)
    fig.add_vline(x=0, line_dash="dash", line_width=1, annotation_text="crash")
    fig.update_layout(
        height=400, margin=dict(t=20, b=10, l=10, r=10), plot_bgcolor="white",
        xaxis=dict(title="Miles upstream of the crash (traffic flows right to left, toward the crash)", range=[miles.min() - 0.3, miles.max() + 0.3]),
        yaxis=dict(title="Speed (mph)", range=[0, 85], gridcolor="#eee"),
        legend=dict(orientation="h", y=1.05, x=0),
        updatemenus=[dict(type="buttons", x=0, y=-0.18, xanchor="left", direction="left", buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=180, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="❚❚ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(x=0.12, y=-0.12, len=0.88, currentvalue=dict(prefix="Minutes from CHP report: "),
                      steps=[dict(label=fr.name, method="animate",
                                  args=[[fr.name], dict(frame=dict(duration=0, redraw=True), mode="immediate")]) for fr in frames])])
    st.plotly_chart(fig, width="stretch")
    note("Red bars = congested (at least 20 mph below normal). Press play: the red spreads upstream "
         "(to the right) as the backup grows, then turns green again as it clears. Missing bars = no real reading.")


def detection(lab, stations, ev):
    st.markdown("### H1 · Can sensors detect crashes?")
    st.markdown("A crash is **detected** when its area turns from free-flowing to at least 20 mph below normal within "
                "30 minutes of the CHP report. The first congested slot is the **onset**.")
    lab_ok = lab[lab["labelable"]]
    det = lab_ok[lab_ok["detected"]]

    left, right = st.columns(2)
    with left:
        o = det["onset_vs_report_min"].clip(-30, 30)
        fig = go.Figure(go.Histogram(x=o, xbins=dict(start=-32.5, end=32.5, size=5),
                                     marker_color=[AMBER] * 6 + [GRAY] + [BLUE] * 6))
        fig.add_vline(x=0, line_dash="dash", annotation_text="CHP report")
        fig.update_xaxes(title="Sensor onset minus CHP report time (min)")
        fig.update_yaxes(title="crashes")
        st.plotly_chart(style(fig, 360, f"Sensors saw {(det['onset_vs_report_min'] < 0).mean():.0%} of slowdowns before CHP logged them"), width="stretch")
        note("Orange = sensors saw the slowdown first, blue = CHP logged it first, gray = same 5 minute slot. "
             "Values beyond ±30 min are grouped at the ends.")
    with right:
        hr = lab_ok.assign(hr=lab_ok["timestamp"].dt.hour).groupby("hr").agg(
            crashes=("incident_id", "size"), rate=("detected", "mean")).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=hr["hr"], y=hr["crashes"], name="crashes", marker_color=GRAY, yaxis="y"))
        fig.add_trace(go.Scatter(x=hr["hr"], y=hr["rate"], name="share that slowed traffic", mode="lines+markers",
                                 line=dict(color=RED, width=2.5), yaxis="y2"))
        fig.update_layout(yaxis=dict(title="crashes"), yaxis2=dict(title="share detected", overlaying="y", side="right",
                                                                   tickformat=".0%", showgrid=False, rangemode="tozero"),
                          xaxis=dict(title="Hour of day"))
        st.plotly_chart(style(fig, 360, "Crashes and detection rate by hour of day"), width="stretch")
        note("Gray bars = crashes with real sensor data, red line = share that caused a clear slowdown. "
             "Crashes inside an existing jam are not counted as detected, since their effect cannot be separated.")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(det, x=det["congestion_min"].clip(upper=360), nbins=36, color_discrete_sequence=[RED])
        fig.add_vline(x=det["congestion_min"].median(), line_dash="dash",
                      annotation_text=f"median {det['congestion_min'].median():.0f} min")
        fig.update_xaxes(title="Congestion duration (min, 360+ grouped at the end)")
        fig.update_yaxes(title="crashes")
        st.plotly_chart(style(fig, 330, "How long the slowdown lasts"), width="stretch")
    with right:
        fig = px.histogram(det, x="queue_mi", nbins=24, color_discrete_sequence=[BLUE])
        fig.update_xaxes(title="Backup length (mi upstream, capped at 6)")
        fig.update_yaxes(title="crashes")
        st.plotly_chart(style(fig, 330, f"How far the backup reaches (half stay at the crash site: median {det['queue_mi'].median():.1f} mi)"), width="stretch")
    note("Detected crashes only. Duration runs from onset until the crash area stays clear for 15 minutes; "
         "backup is how far upstream sensors stay congested, up to 6 miles.")

    st.markdown("#### Can the rule find crashes on its own? (false alarms)")
    if ev is None:
        st.info("run false_alarms.py to fill this section (needs data/processed/slowdown_events.csv)")
        return
    n_days = ev["time"].dt.normalize().nunique()
    share = ev["match"].value_counts(normalize=True)
    m = st.columns(4)
    kpi(m[0], "Sudden slowdowns per day", f"{len(ev) / n_days:.0f}", help="whole network, same 20 mph rule")
    kpi(m[1], "Match a CHP crash", f"{share.get('crash', 0):.0%}")
    kpi(m[2], "Match another CHP incident", f"{share.get('other incident', 0):.0%}")
    kpi(m[3], "Nothing in the CHP log", f"{share.get('unexplained', 0):.0%}")
    left, right = st.columns([3, 2])
    with left:
        hr = ev.assign(hr=ev["time"].dt.hour).groupby(["hr", "match"]).size().rename("n").reset_index()
        hr["per day"] = hr["n"] / n_days
        fig = px.bar(hr, x="hr", y="per day", color="match",
                     color_discrete_map={"crash": RED, "other incident": AMBER, "unexplained": GRAY},
                     category_orders={"match": ["crash", "other incident", "unexplained"]},
                     labels={"hr": "Hour of day", "per day": "slowdowns per day"})
        st.plotly_chart(style(fig, 360, "Sudden slowdowns by hour and what CHP logged nearby"), width="stretch")
    with right:
        e = ev[ev["match"] == "unexplained"].merge(
            stations[["station", "latitude", "longitude"]].rename(columns={"station": "sensor"}), on="sensor", how="inner")
        fig = px.density_map(e, lat="latitude", lon="longitude", radius=8, zoom=8.2, map_style=MAP_STYLE,
                             color_continuous_scale="Greys", center=dict(lat=33.98, lon=-117.35))
        fig.update_layout(height=360, margin=dict(t=0, b=0, l=0, r=0), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        note("Where the unexplained slowdowns happen.")
    note("So the rule works as a measuring tool once CHP says where to look, but not as a detector on its own: "
         "a fixed 20 mph threshold likely also fires on ordinary heavy traffic.")


def models():
    st.markdown("### H2 · Do neighboring sensors help? (and H4 · can impact be predicted early?)")
    st.markdown("All models are trained on October to June, tuned on June, and tested on **July to September**. "
                "Errors are mean absolute error on real readings only, overall and **during crashes**.")

    st.markdown("#### Filling broken sensors (Kalman filter)")
    left, right = st.columns([3, 2])
    with left:
        k = KALMAN.melt(id_vars="Method", var_name="When", value_name="Error (mph)")
        fig = px.bar(k, x="When", y="Error (mph)", color="Method", barmode="group", text_auto=".2f",
                     color_discrete_sequence=[GRAY, "#9ecae1", "#4292c6", "#08519c"])
        st.plotly_chart(style(fig, 360, "Hiding 1.1 million real readings and filling them back in"), width="stretch")
    with right:
        st.markdown("")
        kpi(st, "Error during crashes, Kalman filter", "14.1 mph", "32% lower than the normal profile (20.7 mph)")
        st.markdown("The normal profile cannot know a crash is happening, so its error jumps during crashes. "
                    "Neighbors can see the slowdown, so every neighbor-based method does much better. "
                    "The Kalman filter is best in every column.")

    st.markdown("#### Forecasting speed 15 minutes ahead")
    left, right = st.columns([3, 2])
    with left:
        f = FORECAST[FORECAST["Model"] != "Normal profile"]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=f["Model"], x=f["During crashes"], orientation="h", name="during crashes",
                             marker_color=[RED if v == f["During crashes"].min() else "#e6a19a" for v in f["During crashes"]],
                             text=f["During crashes"], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Error during crashes (mph)", range=[5.5, 7.3])
        st.plotly_chart(style(fig, 380, "During crashes: GBM with neighbors is best"), width="stretch")
    with right:
        fig = go.Figure(go.Bar(y=f["Model"], x=f["All hours"], orientation="h", marker_color=[
            BLUE if v == f["All hours"].min() else "#a9c4e4" for v in f["All hours"]],
            text=f["All hours"], textposition="outside"))
        fig.update_yaxes(autorange="reversed", showticklabels=False)
        fig.update_xaxes(title="Error, all hours (mph)", range=[1.8, 2.35])
        st.plotly_chart(style(fig, 380, "All hours: directed GNN is best"), width="stretch")
    c = st.columns(3)
    c[0].info("**Neighbors help most during crashes.** In GBM they cut crash error 2.1% vs 1% overall; "
              "directed GNN links cut it 2.9% vs 1.5%.")
    c[1].warning("**Direction matters.** Plain graph links (everyone averaged together) made crash forecasts worse "
                 "(6.99 mph) by blurring the sharp local drop. Separate upstream and downstream weights fixed it.")
    c[2].success("**Errors triple during crashes** for every model, which averaged benchmarks hide. "
                 "The normal profile goes from 3.2 to 17.8 mph.")

    st.markdown("#### H4 · Predicting impact 15 minutes after onset")
    left, right = st.columns(2)
    with left:
        d = IMPACT.dropna(subset=["Duration error (min)"])
        fig = go.Figure(go.Bar(x=d["Model"], y=d["Duration error (min)"], text=d["Duration error (min)"],
                               marker_color=[GRAY, GRAY, "#e6a19a", RED]))
        fig.update_yaxes(title="minutes", range=[0, 40])
        st.plotly_chart(style(fig, 340, "Duration: no model beats the overall median"), width="stretch")
    with right:
        fig = go.Figure(go.Bar(x=IMPACT["Model"], y=IMPACT["Backup error (mi)"], text=IMPACT["Backup error (mi)"],
                               marker_color=[GRAY, GRAY, "#a9c4e4", "#4292c6", BLUE]))
        fig.update_yaxes(title="miles", range=[0, 0.9])
        st.plotly_chart(style(fig, 340, "Backup: just reporting the backup seen at 15 min is best"), width="stretch")
    note("346 test crashes (1,422 for training). How long a crash lasts depends on injuries, tow trucks and lane "
         "closures that sensors cannot see, so the first 15 minutes say little about the rest.")


def fragility(stations, frag):
    st.markdown("### H3 · Where do crashes take longest to clear?")
    st.markdown("Each freeway direction is cut into **2 mile segments**. A mixed-effects model predicts how long each "
                "crash stays congested from severity, peak hours, weekend and rain, plus one effect per segment. "
                "**Fragility factor** = how much longer crashes last there than similar crashes elsewhere "
                "(1.30 = 30% longer). Segments with few crashes are pulled toward 1.0.")
    m = st.columns(4)
    kpi(m[0], "Segments ranked", f"{len(frag)}", help="segments with at least 5 clean detected crashes")
    kpi(m[1], "Do segments differ?", "Yes", "likelihood ratio 12.1, p < 0.001")
    kpi(m[2], "Typical segment", "×0.84 to ×1.19", "vs an average segment")
    kpi(m[3], "Ranking stable across the year?", "Loosely", "Spearman ρ = 0.27, p = 0.022")

    f = frag.copy()
    f["road"] = [road_name(int(x[:-1]), x[-1]) for x in f["segment"].str.split(" ").str[0]]
    left, right = st.columns([3, 2])
    with left:
        roads = ["All"] + sorted(f["road"].unique())
        road = st.selectbox("Freeway and direction", roads, key="fr_road")
        ff = f if road == "All" else f[f["road"] == road]

        # network in light gray, ranked segments as colored lines (sensors of the segment in travel order)
        fig = go.Figure()
        for (fwy, d), g in stations.dropna(subset=["latitude"]).groupby(["fwy", "dir"]):
            g = g.sort_values("abs_pm")
            fig.add_trace(go.Scattermap(lat=g["latitude"], lon=g["longitude"], mode="lines",
                                        line=dict(color="#c8c8c8", width=2), hoverinfo="skip", showlegend=False))
        s = stations.dropna(subset=["latitude"]).set_index("segment")
        lo, hi = 0.8, 1.25
        for _, r in ff.iterrows():
            if r["segment"] not in s.index:
                continue
            g = s.loc[[r["segment"]]].sort_values("abs_pm")
            col = sample_colorscale("RdYlGn_r", [(np.clip(r["factor"], lo, hi) - lo) / (hi - lo)])[0]
            fig.add_trace(go.Scattermap(lat=g["latitude"], lon=g["longitude"], mode="lines+markers",
                                        line=dict(color=col, width=6), marker=dict(size=5, color=col),
                                        hoverinfo="skip", showlegend=False))
        pos = s.groupby(level=0)[["latitude", "longitude"]].mean()
        ffp = ff.join(pos, on="segment").dropna(subset=["latitude"])
        fig.add_trace(go.Scattermap(
            lat=ffp["latitude"], lon=ffp["longitude"], mode="markers",
            marker=dict(size=9, color=ffp["factor"], colorscale="RdYlGn_r", cmin=lo, cmax=hi,
                        colorbar=dict(title="fragility", thickness=12)),
            text=[f"<b>{sg}</b> near {nm}<br>fragility ×{fc:.2f} (95%: {a:.2f} to {b:.2f})<br>"
                  f"{n} crashes, median {md:.0f} min<br>lane drop: {'yes' if ld else 'no'} · interchange: {'yes' if ic else 'no'}"
                  for sg, nm, fc, a, b, n, md, ld, ic in zip(ffp["segment"], ffp["example_name"], ffp["factor"], ffp["factor_low"],
                                                             ffp["factor_high"], ffp["crashes"], ffp["median_min"], ffp["lane_drop"], ffp["interchange"])],
            hoverinfo="text", showlegend=False))
        fig.update_layout(map=dict(style=MAP_STYLE, zoom=8.6 if road == "All" else 9.2,
                                   center=dict(lat=float(ffp["latitude"].mean()), lon=float(ffp["longitude"].mean()))),
                          height=560, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig, width="stretch")
        note("Red = crashes there last longer than similar crashes elsewhere, green = shorter. Hover for details.")
    with right:
        n = st.slider("Show top segments", 5, 30, 15, key="fr_n")
        top = ff.sort_values("factor", ascending=False).head(n).iloc[::-1]
        lbl = [f"{sg} · {str(nm)[:18]}" for sg, nm in zip(top["segment"], top["example_name"])]
        fig = go.Figure(go.Scatter(
            x=top["factor"], y=lbl, mode="markers",
            error_x=dict(type="data", symmetric=False, array=top["factor_high"] - top["factor"],
                         arrayminus=top["factor"] - top["factor_low"], color="#999", thickness=1.5),
            marker=dict(size=10, color=top["factor"], colorscale="RdYlGn_r", cmin=lo, cmax=hi),
            customdata=top["crashes"], hovertemplate="%{y}<br>×%{x:.2f}, %{customdata} crashes<extra></extra>"))
        fig.add_vline(x=1.0, line_dash="dash", annotation_text="average")
        fig.update_xaxes(title="Fragility factor with 95% interval")
        st.plotly_chart(style(fig, 560, "Most likely fragile segments"), width="stretch")
    st.warning("Every interval crosses 1.0: segments do differ, but one year of data cannot name the single slowest "
               "segment with confidence. The I-15/I-215 junction in Murrieta (×1.30) is the strongest candidate.")

    st.markdown("#### Does the road explain it?")
    left, right = st.columns([2, 3])
    with left:
        e = EFFECTS.iloc[::-1]
        fig = go.Figure(go.Scatter(
            x=e["Multiplier"], y=e["Effect"], mode="markers+text", text=[f"×{v:.2f}" for v in e["Multiplier"]],
            textposition="middle right", marker=dict(size=14, color=[RED if p < 0.05 else GRAY for p in e["p"]]),
            customdata=e["p"], hovertemplate="%{y}: ×%{x:.2f}, p = %{customdata:.3f}<extra></extra>"))
        fig.add_vline(x=1.0, line_dash="dash")
        fig.update_xaxes(title="Multiplier on congestion duration", range=[0.65, 1.15])
        st.plotly_chart(style(fig, 330, "Effects after controls (red = p < 0.05)"), width="stretch")
    with right:
        st.markdown("")
        st.markdown("- **No-injury crashes** clear about **24% faster** than injury crashes (p < 0.001).\n"
                    "- **Interchanges clear 19% faster** (p = 0.006), the opposite of what H3 predicted. "
                    "One possible reason: responders reach them quickly and drivers have alternate routes.\n"
                    "- **Lane drops**, **peak hours** and **rain** have no effect on duration after controls.\n"
                    "- So segments do differ, but for reasons these road features do not capture.")


def conditions(lab):
    st.markdown("### H5 · Do rain and peak hours make crashes worse?")
    st.markdown("Each crash gets the hourly precipitation from the nearest of four NOAA airport stations "
                "(Ontario, Riverside, March AFB, Palm Springs).")
    lab_ok = lab[lab["labelable"]]
    det = lab_ok[lab_ok["detected"]]
    m = st.columns(4)
    kpi(m[0], "Crashes per hour, rain vs dry", "2.1×", "crashes per rain hour vs dry hour")
    kpi(m[1], "Caused a slowdown, rain vs dry",
                f"{lab_ok[lab_ok['rain']]['detected'].mean():.0%} vs {lab_ok[~lab_ok['rain']]['detected'].mean():.0%}")
    kpi(m[2], "Median duration, rain vs dry",
                f"{det[det['rain']]['congestion_min'].median():.0f} vs {det[~det['rain']]['congestion_min'].median():.0f} min")
    kpi(m[3], "Median duration, peak vs off-peak",
                f"{det[det['peak']]['congestion_min'].median():.0f} vs {det[~det['peak']]['congestion_min'].median():.0f} min")

    d = det.assign(weather=np.where(det["rain"], "rain", "dry"), time=np.where(det["peak"], "peak", "off-peak"))
    left, mid, right = st.columns(3)
    with left:
        fig = px.box(d, x="weather", y="congestion_min", color="weather", log_y=True, points=False,
                     color_discrete_map={"rain": BLUE, "dry": AMBER}, category_orders={"weather": ["dry", "rain"]})
        fig.update_layout(showlegend=False)
        fig.update_yaxes(title="Congestion duration (min, log)", tickvals=[5, 10, 20, 50, 100, 200, 500, 1000])
        st.plotly_chart(style(fig, 360, "Rain: crashes happen more, not longer"), width="stretch")
    with mid:
        fig = px.box(d, x="time", y="congestion_min", color="time", log_y=True, points=False,
                     color_discrete_map={"peak": RED, "off-peak": GRAY}, category_orders={"time": ["off-peak", "peak"]})
        fig.update_layout(showlegend=False)
        fig.update_yaxes(title="Congestion duration (min, log)", tickvals=[5, 10, 20, 50, 100, 200, 500, 1000])
        st.plotly_chart(style(fig, 360, "Peak hours: no longer either"), width="stretch")
    with right:
        sv = det[det["severity"] != "unknown"]
        fig = px.box(sv, x="severity", y="congestion_min", color="severity", log_y=True, points=False,
                     color_discrete_map={"injury": RED, "no injury": GREEN})
        fig.update_layout(showlegend=False)
        fig.update_yaxes(title="Congestion duration (min, log)", tickvals=[5, 10, 20, 50, 100, 200, 500, 1000])
        st.plotly_chart(style(fig, 360, "Severity is what matters"), width="stretch")
    note("Boxes show the middle half of crashes and the median line. Rain and peak hours barely move them; "
         "injury crashes clearly last longer. The fragility model confirms this after controls: rain ×0.91 "
         "(p = 0.26), peak ×1.00 (p = 0.95), no injury ×0.76 (p < 0.001).")


def main():
    st.set_page_config(page_title="Inland Empire freeway crashes", page_icon="🚦", layout="wide")
    st.markdown("<style>div.block-container{padding-top:2rem} [data-testid=stMetricValue]{font-size:1.7rem}</style>",
                unsafe_allow_html=True)
    lab, stations, frag, prof, ev = load()

    pages = {
        "Overview": lambda: overview(lab, stations),
        "Crash replay": lambda: replay(lab, stations),
        "H1 · Detection": lambda: detection(lab, stations, ev),
        "H2 · Spatial models (+ H4)": models,
        "H3 · Fragility": lambda: fragility(stations, frag),
        "H5 · Rain and peak hours": lambda: conditions(lab),
    }
    with st.sidebar:
        st.markdown("## 🚦 Freeway crashes\n**Inland Empire network**")
        page = st.radio("Page", list(pages), label_visibility="collapsed")
        st.divider()
        st.caption("Caltrans District 8 · I-10, I-15, I-215, SR-60, SR-91\n\n"
                   "Oct 2025 to Sep 2026 · 991 sensors\n\n"
                   "Data: Caltrans PeMS 5 min, CHP incident log, NOAA hourly weather\n\n"
                   "Nishant Tiwari · CS279 Capstone, UCR")
    pages[page]()


main()