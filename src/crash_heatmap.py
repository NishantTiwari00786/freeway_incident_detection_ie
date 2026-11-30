"""

Crash replay figure: speed at every sensor along the corridor over time, for one crash

shows the backup growing upstream from the crash and then clearing (still version of the dashboard's
incident replay). It shows crash CRASH_ID (the Feb 5 SR-91 westbound afternoon crash), or if CRASH_ID is None,
the detected crash with the longest backup on CRASH_DATE / FREEWAY / DIRECTION

    rows = sensors, from 2 miles downstream (top) to 6 miles upstream (bottom), in miles from the crash
    columns = 5 min steps, from 60 min before to 6 hours after the CHP report
    color = speed (red = slow), gray = no real reading (PeMS was guessing)
    lines = CHP report time (dashed) and when sensors first saw the slowdown (solid)

To find a cleaner example: python src/crash_heatmap.py find
    lists the crashes with the longest backups where most sensors have real readings and the
    road downstream of the crash is not jammed (so the slowdown clearly comes from the crash)

Outputs:
figures/fig9_crash_heatmap.png

Run after label_incidents.py

"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS_FILE = "data/processed/crash_labels.parquet"
STATIONS_FILE = "data/processed/graph/stations.parquet"
IN_DIR = "data/processed/5min"
OUT_FIG = "figures/fig9_crash_heatmap.png"

CRASH_ID = 23266811 # Dec 9 2025, 8:30 AM, I-15 S, 5.6 mile backup
CRASH_DATE = "2026-02-05"
FREEWAY = 91
DIRECTION = "W"
BEFORE_MIN, AFTER_MIN = 60, 360 # 6 hours after, same window as label_incidents.py
N_CANDIDATES = 80 # find mode checks this many crashes with the longest backups
UP_MI, DOWN_MI = 6, 2


def window(c, st_all):
    # sensors around the crash (miles from it, positive = upstream) and their speed table (sensors x time)
    t0 = c["timestamp"].floor("5min")
    st = st_all[(st_all["fwy"] == c["freeway"]) & (st_all["dir"] == c["direction"])].copy()
    pm0 = st.loc[st["station"] == c["sensor"], "abs_pm"].iloc[0]
    sign = 1 if c["direction"] in ("N", "E") else -1 # postmiles go up for N/E, down for S/W
    st["miles_up"] = sign * (pm0 - st["abs_pm"])
    st = st[(st["miles_up"] >= -DOWN_MI) & (st["miles_up"] <= UP_MI)].sort_values("miles_up")

    d = pd.read_parquet(os.path.join(IN_DIR, t0.strftime("%Y_%m_%d") + ".parquet"),
                        columns=["timestamp", "station", "pct_observed", "avg_speed"])
    d.loc[d["pct_observed"] == 0, "avg_speed"] = np.nan # NaN where PeMS was guessing
    times = pd.date_range(t0 - pd.Timedelta(minutes=BEFORE_MIN), t0 + pd.Timedelta(minutes=AFTER_MIN), freq="5min")
    grid = d.pivot_table(index="station", columns="timestamp", values="avg_speed").reindex(index=st["station"], columns=times)
    return t0, st, times, grid


def find(lab, st_all):
    # crashes with long backups, most sensors real, and no jam downstream of the crash
    cand = lab.sort_values("queue_mi", ascending=False).head(N_CANDIDATES)
    rows = []
    for _, c in cand.iterrows():
        try:
            t0, st, times, grid = window(c, st_all)
        except (IndexError, FileNotFoundError):
            continue
        g = grid.to_numpy()
        mins = (times - t0).total_seconds().to_numpy() / 60
        during = (mins >= 0) & (mins <= c["congestion_min"])
        down = st["miles_up"].to_numpy() < 0
        real = np.isfinite(g).mean() # share of cells with a real reading
        jam_down = np.nanmean(g[down][:, during] < 40) if down.any() and np.isfinite(g[down][:, during]).any() else np.nan
        rows.append({"incident_id": c["incident_id"], "time": t0, "road": f"{c['freeway']}{c['direction']}",
                     "backup_mi": c["queue_mi"], "congestion_min": c["congestion_min"],
                     "real_share": round(real, 2), "downstream_jammed": round(jam_down, 2)})
    r = pd.DataFrame(rows)
    good = r[(r["real_share"] >= 0.7) & (r["downstream_jammed"] <= 0.2)]
    print(f"{len(good)} of {len(r)} long-backup crashes have mostly real sensors (70%+) and no jam downstream:\n")
    if good.empty: # nothing passes, showing the ones with the most real readings instead
        good = r.sort_values("real_share", ascending=False)
    print(good.head(15).to_string(index=False))
    print("\nput one incident_id in CRASH_ID at the top and run again without 'find'")


def main():
    lab = pd.read_parquet(LABELS_FILE)
    lab = lab[lab["labelable"] & lab["detected"].fillna(False).astype(bool)]
    if "clean" in lab.columns:
        lab = lab[lab["clean"] | (lab["incident_id"] == CRASH_ID)] # back-to-back crashes are messy examples
    st_all = pd.read_parquet(STATIONS_FILE)
    if len(sys.argv) > 1 and sys.argv[1] == "find":
        find(lab, st_all)
        return

    if CRASH_ID is not None:
        day = lab[lab["incident_id"] == CRASH_ID]
    else:
        day = lab[(lab["timestamp"].dt.strftime("%Y-%m-%d") == CRASH_DATE) &
                  (lab["freeway"] == FREEWAY) & (lab["direction"] == DIRECTION)]
    if day.empty:
        print("no detected crash found, check CRASH_ID or CRASH_DATE")
        return
    c = day.sort_values("queue_mi").iloc[-1] # the one with the longest backup
    t0, st, times, grid = window(c, st_all)
    print(f"crash {c.get('incident_id', '')}: reported {t0}, sensor {c['sensor']}, "
          f"backup {c['queue_mi']} mi, congested {c['congestion_min']:.0f} min")

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#d9d8d4") # gray = no real reading
    mins = (times - t0).total_seconds() / 60
    im = ax.pcolormesh(mins, st["miles_up"], np.ma.masked_invalid(grid.to_numpy()),
                       cmap=cmap, vmin=0, vmax=75, shading="nearest")
    ax.invert_yaxis() # downstream on top, so the backup grows downward
    onset = c["onset_vs_report_min"]
    ax.axvline(0, color="#1f1f1e", lw=1, ls="--", label="CHP report")
    ax.axvline(onset, color="#1f1f1e", lw=1.4, label=f"sensors saw it ({onset:+.0f} min)")
    ax.axhline(0, color="#1f1f1e", lw=0.6, alpha=0.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    ax.set_xlabel("Minutes from the CHP report", color="#6b6a66", fontsize=9)
    ax.set_ylabel("Miles upstream of the crash", color="#6b6a66", fontsize=9)
    name = f"{'SR' if c['freeway'] in (60, 91) else 'I'}-{c['freeway']} {c['direction']}"
    ax.set_title(f"{name}, {t0:%b %d %Y}: the backup grew to {c['queue_mi']} miles and lasted "
                 f"{c['congestion_min']:.0f} minutes", loc="left", fontsize=10, color="#1f1f1e", pad=22)
    ax.tick_params(labelsize=8, colors="#6b6a66")
    bar = fig.colorbar(im, ax=ax, pad=0.01)
    bar.set_label("Speed (mph), gray = no real reading", fontsize=8, color="#6b6a66")
    bar.ax.tick_params(labelsize=7, colors="#6b6a66")
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"saved {OUT_FIG}")


if __name__ == "__main__":
    main()