"""

Impact prediction (H4): 15 minutes after a crash slowdown starts, can I predict how long it will last
and how far the backup will reach?

For each clean detected crash that is still congested 15 min after onset:
    targets = congestion_min (how long the crash area stayed congested) and queue_mi (how far the backup reached)
    features = only things known 15 min after onset:
        sensors = how far below normal the crash area is, lowest speed so far, backup length now,
                  how fast the backup grew in last 10 min, how many sensors are congested
        CHP = severity (injury or not)
        when = hour, peak, weekend, rain
        where = freeway and the segment's history (average log congestion of its past crashes,
                pulled toward the overall average when the segment has few crashes, like fragility.py),
                computed from training crashes only

Models, all trained on Oct-Jun and tested on Jul-Sep:
    overall median = same guess for every crash
    median by severity + peak = simple rule of thumb
    GBM without sensors = CHP + time + location only (what is known without detectors)
    GBM with sensors = everything above

Speeds come from kalman filled arrays (gnn_data.npz), kalman only uses past readings so this is
what a live system would have seen at that moment

Outputs:
data/processed/impact_results.csv # test error for every model
data/processed/impact_features.parquet # the features, so numbers can be checked
figures/fig8_impact.png # predicted vs actual congestion time on test crashes

Run after secondary_crashes.py, load_weather.py and build_gnn_data.py

"""

import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from kalman_fill import corridors

LABELS_FILE = "data/processed/crash_labels_weather.parquet"
DATA_FILE = "data/processed/gnn/gnn_data.npz"
STATIONS_FILE = "data/processed/graph/stations.parquet"
OUT_RESULTS = "data/processed/impact_results.csv"
OUT_FEATURES = "data/processed/impact_features.parquet"
OUT_FIG = "figures/fig8_impact.png"

EARLY_MIN = 15 # predicting 15 min after the slowdown starts
DROP_MPH = 20 # same congested rule as label_incidents.py
UPSTREAM_MI = 6 # same as label_incidents.py
SEGMENT_MI = 2.0 # same as fragility.py
SHRINK = 5 # segment history counts like 5 average crashes, so few crashes = close to average
TEST_START = "2026-07-01"
SEED = 0


def severity(t):
    # same as fragility.py
    t = str(t).lower()
    if "no inj" in t:
        return 0 # no injury
    if "unkn" in t:
        return 2 # unknown
    if "inj" in t or "1141" in t or "fatal" in t:
        return 1 # injury
    return 2


def queue_miles(cong_row, dist):
    # backup length at one time step: start at first congested sensor near the crash, walk upstream
    # while sensors are congested (same idea as label_incidents.py, no gaps since kalman filled them)
    start = next((i for i in range(min(3, len(cong_row))) if cong_row[i]), None)
    if start is None:
        return 0.0
    far = start
    for j in range(start + 1, len(cong_row)):
        if not cong_row[j]:
            break
        far = j
    return float(dist[far] - dist[start])


def early_features(c, idx, speed, normal, times, cors):
    # sensor features 15 min after onset for one crash
    ids, pm = cors[(c["freeway"], c["direction"])]["ids"], cors[(c["freeway"], c["direction"])]["pm"]
    k = np.where(ids == c["sensor"])[0]
    if len(k) == 0:
        return None
    k = k[0]
    up = [i for i in range(k, -1, -1) if abs(pm[i] - pm[k]) <= UPSTREAM_MI] # crash sensor, then upstream
    cols = [idx[s] for s in ids[up]]
    dist = np.abs(pm[up] - pm[k])

    onset = c["timestamp"].floor("5min") + pd.Timedelta(minutes=c["onset_vs_report_min"])
    t = np.searchsorted(times, onset.to_datetime64())
    steps = EARLY_MIN // 5
    if t >= len(times) or times[t] != onset.to_datetime64() or t + steps >= len(times):
        return None
    win = slice(t, t + steps + 1) # onset to onset + 15 min
    sp, nm = speed[win][:, cols], normal[win][:, cols]
    cong = sp <= nm - DROP_MPH
    q = [queue_miles(row, dist) for row in cong]
    return {
        "drop_now": float(np.mean(nm[-1, :3] - sp[-1, :3])), # how far below normal the crash area is now
        "min_speed_early": float(sp[:, :3].min()), # lowest speed in crash area so far (labels already have min_speed for the whole crash)
        "queue_now": q[-1], # backup length now (miles)
        "queue_growth": q[-1] - q[-3], # growth in last 10 min
        "n_congested": int(cong[-1].sum()), # congested sensors within 6 miles upstream
    }


def mae_min(pred_log, y_min):
    return float(np.abs(np.exp(pred_log) - y_min).mean())


def main():
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    lab = pd.read_parquet(LABELS_FILE)
    c = lab[lab["labelable"] & lab["detected"].fillna(False).astype(bool) & lab["congestion_min"].notna()].copy()
    if "clean" in c.columns:
        c = c[c["clean"]] # leaving out back-to-back crashes
    c = c[c["congestion_min"] > EARLY_MIN].reset_index(drop=True) # still congested when predicting
    print(f"{len(c):,} clean detected crashes still congested {EARLY_MIN} min after onset")

    # sensor features from kalman arrays
    d = np.load(DATA_FILE)
    times, ids = d["times"], d["stations"]
    speed, normal = d["speed_kf"].astype(np.float32), d["normal"].astype(np.float32)
    idx = {s: j for j, s in enumerate(ids)}
    stations = pd.read_parquet(STATIONS_FILE)
    cors = corridors(stations)
    feats = [early_features(r, idx, speed, normal, times, cors) for _, r in c.iterrows()]
    keep = [f is not None for f in feats]
    c = pd.concat([c[keep].reset_index(drop=True), pd.DataFrame([f for f in feats if f is not None])], axis=1)
    assert c.columns.is_unique, "a feature name is already a column in the labels"
    print(f"{len(c):,} crashes with sensor features")

    # CHP, time and location features
    c["sev"] = c["type"].map(severity)
    c["hour"] = c["timestamp"].dt.hour
    c["peak"] = c["peak"].astype(int)
    c["weekend"] = c["weekend"].astype(int)
    c["rain"] = c["rain"].fillna(False).astype(int)
    c["fwy"] = c["freeway"].astype("category").cat.codes
    pm = stations.set_index("station")["abs_pm"]
    c["segment"] = (c["freeway"].astype(str) + c["direction"] + "_" +
                    (c["sensor"].map(pm) // SEGMENT_MI * SEGMENT_MI).astype(int).astype(str))
    c["log_min"] = np.log(c["congestion_min"])

    train = c[c["timestamp"] < TEST_START].copy()
    test = c[c["timestamp"] >= TEST_START].copy()
    print(f"train {len(train):,} crashes (Oct-Jun) | test {len(test):,} crashes (Jul-Sep)")

    # segment history from training crashes only, pulled toward the average
    avg = train["log_min"].mean()
    g = train.groupby("segment")["log_min"].agg(["sum", "count"])
    hist = (g["sum"] + SHRINK * avg) / (g["count"] + SHRINK)
    test["seg_history"] = test["segment"].map(hist).fillna(avg) # new segment = average
    # training crashes leave themselves out, otherwise the feature already has the answer in it
    own = train["segment"].map(g["sum"]) - train["log_min"]
    n = train["segment"].map(g["count"]) - 1
    train["seg_history"] = (own + SHRINK * avg) / (n + SHRINK)

    SENSORS = ["drop_now", "min_speed_early", "queue_now", "queue_growth", "n_congested"]
    BASE = ["sev", "hour", "peak", "weekend", "rain", "fwy", "seg_history"]
    CATS = ["sev", "fwy"]

    def gbm(feats, target, loss):
        m = HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, categorical_features=[f in CATS for f in feats],
                                          random_state=SEED)
        return m.fit(train[feats], train[target]).predict(test[feats])

    # duration (predicted on log scale, scored in minutes)
    y = test["congestion_min"].to_numpy()
    rule = train.groupby(["sev", "peak"])["log_min"].median()
    dur = {
        "overall median": np.full(len(test), train["log_min"].median()),
        "median by severity + peak": test.set_index(["sev", "peak"]).index.map(rule).fillna(avg).to_numpy(dtype=float),
        "GBM without sensors": gbm(BASE, "log_min", "absolute_error"),
        "GBM with sensors": gbm(BASE + SENSORS, "log_min", "absolute_error"),
    }
    # backup length (miles)
    yq = test["queue_mi"].to_numpy()
    qrule = train.groupby(["sev", "peak"])["queue_mi"].median()
    que = {
        "overall median": np.full(len(test), train["queue_mi"].median()),
        "median by severity + peak": test.set_index(["sev", "peak"]).index.map(qrule).fillna(train["queue_mi"].median()).to_numpy(dtype=float),
        "GBM without sensors": gbm(BASE, "queue_mi", "absolute_error"),
        "GBM with sensors": gbm(BASE + SENSORS, "queue_mi", "absolute_error"),
        "backup at 15 min (no model)": test["queue_now"].to_numpy(), # just using the backup we see right now
    }

    res = pd.DataFrame({
        "duration MAE (min)": {k: mae_min(v, y) for k, v in dur.items()},
        "duration within 15 min": {k: float((np.abs(np.exp(v) - y) <= 15).mean()) for k, v in dur.items()},
        "queue MAE (mi)": {k: float(np.abs(v - yq).mean()) for k, v in que.items()},
    })
    res.round(3).to_csv(OUT_RESULTS)
    c.drop(columns=[x for x in c.columns if c[x].dtype == object and x not in ("segment", "type")]).to_parquet(OUT_FEATURES, index=False)
    print(f"\nTest crashes (Jul-Sep): median congestion {np.median(y):.0f} min, median backup {np.median(yq):.1f} mi")
    print(res.round(2).to_string())

    # figure: predicted vs actual duration for the best model
    p = np.exp(dur["GBM with sensors"])
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=160)
    ax.scatter(y, p, s=10, alpha=0.5, color="#256abf", edgecolor="none")
    top = max(y.max(), p.max()) * 1.05
    ax.plot([0, top], [0, top], color="#1f1f1e", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [t for t in (15, 30, 60, 120, 240, 360) if t <= top]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(15, top)
    ax.set_ylim(15, top)
    ax.set_xlabel("Actual congestion (min)", color="#6b6a66", fontsize=9)
    ax.set_ylabel("Predicted 15 min after onset (min)", color="#6b6a66", fontsize=9)
    ax.set_title("Crash duration: predicted vs actual (test crashes)", loc="left", fontsize=10, color="#1f1f1e")
    ax.tick_params(labelsize=8, colors="#6b6a66")
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"saved {OUT_FIG}")


if __name__ == "__main__":
    main()