"""

Back-to-back crashes: finds crashes that happened inside another crash's slowdown

a second crash usually happens in the queue behind the first one (people brake hard at the back of the jam),
so the two cant be measured separately:
    the second crash = usually labeled "in existing jam" or gets the first crash's slowdown
    the first crash = its congestion time also has the second crash's slowdown in it, so it looks longer

Rule: crash B is secondary of crash A when
    same freeway and direction
    B was reported while A was still congested (between A's onset and A's end)
    B is in A's backup (from SAME_SPOT_MI downstream of A to A's queue + EXTRA_MI upstream of A)

Adds 4 columns to crash_labels.parquet:
    secondary = this crash happened inside another crash's slowdown
    primary_id = incident_id of that first crash
    has_secondary = another crash happened inside this crash's slowdown (congestion time is mixed)
    clean = none of the above, crash can be measured on its own (fragility and H4 use these)

Running it again gives the same result (it overwrites these columns)

Run after label_incidents.py, then run load_weather.py again so crash_labels_weather.parquet gets the new columns

"""

import pandas as pd

LABELS_FILE = "data/processed/crash_labels.parquet"

SAME_SPOT_MI = 0.5 # B can be this far downstream of A (locations are not exact)
EXTRA_MI = 1.0 # B can be this far past the end of A's queue (queue grows between sensors)


def main():
    lab = pd.read_parquet(LABELS_FILE)
    lab = lab.drop(columns=["secondary", "primary_id", "has_secondary", "clean"], errors="ignore") # removing old run
    lab["secondary"] = False
    lab["primary_id"] = pd.NA
    lab["has_secondary"] = False

    # first crashes = detected crashes, with when their slowdown started and ended
    det = lab[lab["labelable"] & lab["detected"].fillna(False).astype(bool)].copy()
    det["start"] = det["timestamp"].dt.floor("5min") + pd.to_timedelta(det["onset_vs_report_min"], unit="m")
    det["end"] = det["start"] + pd.to_timedelta(det["congestion_min"], unit="m")
    det = det.sort_values("timestamp") # earliest first, so a crash gets matched to the earliest first crash

    for (fwy, d), group in lab.groupby(["freeway", "direction"]):
        firsts = det[(det["freeway"] == fwy) & (det["direction"] == d)]
        sign = 1 if d in ("N", "E") else -1 # postmiles go up for N/E, down for S/W
        for _, a in firsts.iterrows():
            # how far upstream every crash is from A (positive = behind A, where the queue is)
            upstream = sign * (a["abs_pm"] - group["abs_pm"])
            inside = ((group["timestamp"] > a["timestamp"]) & (group["timestamp"] <= a["end"]) &
                      (upstream >= -SAME_SPOT_MI) & (upstream <= a["queue_mi"] + EXTRA_MI) &
                      (group["incident_id"] != a["incident_id"]))
            hits = group.index[inside]
            new = [h for h in hits if not lab.at[h, "secondary"]] # skipping ones already matched to an earlier crash
            if new:
                lab.loc[new, "secondary"] = True
                lab.loc[new, "primary_id"] = a["incident_id"]
                lab.loc[a.name, "has_secondary"] = True

    lab["clean"] = ~lab["secondary"] & ~lab["has_secondary"]
    lab.to_parquet(LABELS_FILE, index=False)

    # summary
    det = lab[lab["labelable"] & lab["detected"].fillna(False).astype(bool)]
    sec = lab[lab["secondary"]]
    print(f"{len(lab):,} crashes, {lab['secondary'].sum():,} happened inside another crash's slowdown "
          f"({lab['secondary'].mean():.1%})")
    print(f"  of those, labeled 'in existing jam': {sec['in_existing_jam'].fillna(False).sum():,}, "
          f"detected on their own: {sec['detected'].fillna(False).sum():,}")
    print(f"detected crashes with a second crash inside their slowdown: {det['has_secondary'].sum():,} "
          f"of {len(det):,} ({det['has_secondary'].mean():.1%})")
    print(f"clean detected crashes: {det['clean'].sum():,}")
    print(f"median congestion: with a second crash {det[det['has_secondary']]['congestion_min'].median():.0f} min, "
          f"clean {det[det['clean']]['congestion_min'].median():.0f} min")
    print(f"updated {LABELS_FILE}")


if __name__ == "__main__":
    main()