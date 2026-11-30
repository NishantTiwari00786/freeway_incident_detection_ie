"""

False alarms (H1): how often does the slowdown rule go off when CHP has no incident nearby?

crash labels only look near CHP crashes, so this runs the same rule over every sensor and every
5 min of the year, finds every sudden slowdown and checks which ones CHP explains

Slowdown event at a sensor:
    sensor was flowing normally (real reading, less than DROP_MPH below normal) and then stays at least
    DROP_MPH below normal for SUSTAIN_MIN (real readings), same congested rule as label_incidents.py
    a backup spreading upstream sets off many sensors, so events within SAME_EVENT_MI and SAME_EVENT_MIN
    of an earlier event on the same freeway direction count as one slowdown

Each slowdown gets matched to CHP log (unique incidents, same freeway and direction):
    crash = a crash within MATCH_MI and MATCH_MIN
    other incident = any other CHP incident (stall, debris, hazard...) within MATCH_MI and MATCH_MIN
    unexplained = nothing in CHP log, a false alarm or an incident CHP never logged

Only sensors with a trusted normal profile are used, outage days are left out

Outputs:
data/processed/slowdown_events.csv # every slowdown with its match
data/processed/false_alarms.csv # summary

Run after build_profile.py, load_incidents.py and label_incidents.py

"""

import glob
import os

import numpy as np
import pandas as pd

from kalman_fill import corridors, day_matrices, normal_table, outage_days

IN_DIR = "data/processed/5min"
PROFILE_FILE = "data/processed/profile.parquet"
STATIONS_FILE = "data/processed/graph/stations.parquet"
INCIDENTS_FILE = "data/processed/incidents.parquet"
OUT_EVENTS = "data/processed/slowdown_events.csv"
OUT_SUMMARY = "data/processed/false_alarms.csv"

DROP_MPH = 20 # same as label_incidents.py
SUSTAIN_MIN = 15 # has to stay slow this long, so one noisy reading is not an event
SAME_EVENT_MI = 2.0 # sensors going off within this distance and time = one slowdown
SAME_EVENT_MIN = 30
MATCH_MI = 2.0 # CHP incident this close counts as the explanation
MATCH_MIN = 30 # same window as ONSET_WINDOW_MIN in label_incidents.py
TRUSTED_SHARE = 0.9 # sensor needs a trusted profile in 90% of its slots


def day_events(path, cors, normal, ok):
    # sudden slowdowns at single sensors for one day
    day, mats = day_matrices(path, cors, normal)
    steps = SUSTAIN_MIN // 5
    rows = []
    for key, m in mats.items():
        speed, norm = m["speed"], m["normal"]
        cong = speed <= norm - DROP_MPH # NaN speed (imputed) is never congested
        free = ~np.isnan(speed) & ~cong # real reading, flowing normally
        for j, s in enumerate(cors[key]["ids"]):
            if s not in ok:
                continue
            for h in range(1, 288 - steps + 1):
                if free[h - 1, j] and cong[h:h + steps, j].all():
                    rows.append({"time": day + pd.Timedelta(minutes=5 * h), "freeway": key[0], "direction": key[1],
                                 "sensor": s, "pm": cors[key]["pm"][j]})
    return rows


def merge_events(ev):
    # one backup sets off many sensors, keeping the first event and dropping later ones close in space and time
    keep = []
    for _, g in ev.sort_values("time").groupby(["freeway", "direction"]):
        firsts = []
        for _, e in g.iterrows():
            same = any(abs(e["pm"] - f["pm"]) <= SAME_EVENT_MI and
                       (e["time"] - f["time"]) <= pd.Timedelta(minutes=SAME_EVENT_MIN) for f in firsts[-50:])
            if not same:
                firsts.append(e)
        keep += firsts
    return pd.DataFrame(keep).reset_index(drop=True)


def main():
    stations = pd.read_parquet(STATIONS_FILE)
    cors = corridors(stations)
    prof = pd.read_parquet(PROFILE_FILE)
    normal = normal_table(prof, cors)
    share = prof.groupby("station")["trusted"].mean()
    ok = set(share[share >= TRUSTED_SHARE].index)
    skip = outage_days()

    files = [f for f in sorted(glob.glob(os.path.join(IN_DIR, "*.parquet")))
             if pd.Timestamp(os.path.basename(f)[:10].replace("_", "-")).date() not in skip]
    print(f"{len(files)} days, {len(ok)} sensors with a trusted profile")
    rows = []
    for i, f in enumerate(files, 1):
        rows += day_events(f, cors, normal, ok)
        if i % 30 == 0:
            print(f"  {i}/{len(files)} days, {len(rows):,} sensor events")
    ev = merge_events(pd.DataFrame(rows))
    print(f"{len(rows):,} sensor events -> {len(ev):,} slowdowns after merging")

    # matching to CHP log
    inc = pd.read_parquet(INCIDENTS_FILE)
    inc = inc[~inc["is_duplicate"]]
    ev["match"] = "unexplained"
    for (fwy, d), g in ev.groupby(["freeway", "direction"]):
        cand = inc[(inc["freeway"] == fwy) & (inc["direction"] == d)]
        t = cand["timestamp"].to_numpy()
        for i, e in g.iterrows():
            near = (np.abs(cand["abs_pm"].to_numpy() - e["pm"]) <= MATCH_MI) & \
                   (np.abs((t - e["time"].to_datetime64()) / np.timedelta64(1, "m")) <= MATCH_MIN)
            if near.any():
                ev.at[i, "match"] = "crash" if cand["is_crash"].to_numpy()[near].any() else "other incident"

    n_days = len(files)
    hour = ev["time"].dt.hour
    ev["peak"] = hour.between(6, 8) | hour.between(15, 18)
    summary = pd.DataFrame({
        "slowdowns": ev["match"].value_counts(),
        "per day": ev["match"].value_counts() / n_days,
        "share": ev["match"].value_counts(normalize=True),
        "share at peak": ev[ev["peak"]]["match"].value_counts(normalize=True),
    }).fillna(0)
    ev.to_csv(OUT_EVENTS, index=False)
    summary.round(3).to_csv(OUT_SUMMARY)
    print(f"\n{len(ev):,} slowdowns in {n_days} days ({len(ev) / n_days:.1f} per day across the network)")
    print(summary.round(2).to_string())
    print(f"\nunexplained slowdowns per sensor per day: {(ev['match'] == 'unexplained').sum() / n_days / len(ok):.3f}")


if __name__ == "__main__":
    main()