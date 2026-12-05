# Freeway Incident Detection and Impact on the Inland Empire Network

CS279 Capstone in Data Science, UC Riverside, Fall 2026. Nishant Tiwari

How do crashes affect freeway traffic, and can sensors see them? This project answers that for the Inland Empire
freeway network (I-10, I-15, I-215, SR-60 and SR-91, Caltrans District 8), using one full year
(October 2025 to September 2026) of Caltrans PeMS 5-minute data from 991 sensors (about 103 million readings),
45,673 CHP incident records, station metadata and NOAA weather.

![Speed along I-15 southbound around a crash](figures/fig9_crash_heatmap.png)

*A crash on I-15 southbound (Dec 9, 2025): the backup grows about 4 miles upstream within 30 minutes, then clears.*

## Main results

| Question | Answer |
| --- | --- |
| Can sensors see crashes? | Partly. 23% of crashes with enough sensor data cause a clear slowdown, and sensors see 34% of those before the CHP report. But a simple threshold flags 166 slowdowns a day and only 11% match a CHP incident, so it cannot find crashes on its own. |
| Do neighboring sensors help? | Yes, most during crashes, if the model keeps direction. A Kalman filter using neighbors cuts fill-in error for broken sensors by about 30% during crashes. A plain graph neural network made crash forecasts worse (6.99 mph); separate upstream and downstream weights fixed it and gave the lowest overall error (1.94 mph). Gradient boosting stays best during crashes (6.21 mph). |
| Do some places recover slower? | Yes as a group (mixed-effects model, p < 0.001), but one year is not enough to name a single segment with confidence. Lane drops show no effect, and interchanges clear faster. |
| Can impact be predicted early? | No. Fifteen minutes after onset, no model beats the median for duration, and the backup already visible is the best estimate of its final length. |
| Do rain and rush hour make crashes worse? | Rain doubles the crash rate but does not make crashes longer. Rush-hour crashes are not longer after controls. |

Full write-up: [final report](https://docs.google.com/document/d/1ykad-QYK347gVyVaLi6N926GjphR0N7AqRja2s2mrss/edit?usp=sharing)
Dashboard: [WILL BE UPDATED]

## Data

The data is not included in the repo (about 100 million rows). Download it from:

- **PeMS Data Clearinghouse** ([pems.dot.ca.gov](https://pems.dot.ca.gov/)): District 8 station 5-minute files, station metadata, and the CHP incident log
- **NOAA Local Climatological Data** ([ncei.noaa.gov](https://www.ncei.noaa.gov/cdo-web/)): Ontario, Riverside Municipal, March AFB and Palm Springs airports

`organize_downloads.sh` moves the downloads into `data/raw/`.

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The graph neural network trains on a GPU if one is available (Apple MPS or CUDA), otherwise on the CPU.

## Run order

Run every script from the project root: `python src/<script>.py`.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `process_5min.py` | Cleans the 5-minute data, keeps mainline sensors, saves one Parquet file per day |
| 2 | `build_graph.py` | Builds the sensor graph: sensors in travel order, linked upstream to downstream |
| 3 | `build_interchanges.py` | Links the freeways where they cross (40 links at 10 interchanges) |
| 4 | `load_incidents.py` | Loads CHP incidents, removes duplicates, matches each to its nearest sensor |
| 5 | `build_profile.py` | Normal speed per sensor, day type and 5-minute slot |
| 6 | `label_incidents.py` | Each crash's detection, onset, duration and backup length |
| 7 | `secondary_crashes.py` | Flags back-to-back crashes |
| 8 | `load_weather.py` | Adds hourly NOAA weather to each crash |
| 9 | `train_gbm.py` | Gradient boosting speed forecasts, 15 minutes ahead |
| 10 | `kalman_fill.py` (`tune_kalman.py`) | Fills broken sensors with a spatial Kalman filter |
| 11 | `build_gnn_data.py`, then `train_gnn.py <variant>` | Graph neural network forecasts (variants: `none`, `freeway`, `interchange`, `freeway_dir`, `interchange_dir`) |
| 12 | `fragility.py` | Mixed-effects model: which segments recover slower |
| 13 | `false_alarms.py` | Runs the slowdown rule network-wide and matches it to CHP |
| 14 | `impact_model.py` | Predicts duration and backup 15 minutes after onset |
| 15 | `make_figures.py`, `crash_heatmap.py` | Report figures |

Every result is scored on real sensor readings only (about half of PeMS readings are imputed), with a time-based
split: train October to June, validate on June where tuning is needed, test July to September.

## Repository layout

```
src/        scripts, in the run order above
figures/    report figures
reports/    proposal, progress reports and final report
data/       raw and processed data (not committed)
```
