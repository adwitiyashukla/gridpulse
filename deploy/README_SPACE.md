---
title: GridPulse
emoji: ⚡
colorFrom: green
colorTo: purple
sdk: docker
app_port: 7860
pinned: true
license: mit
short_description: Day-ahead grid demand forecasting benchmarked vs the EIA
---

# GridPulse

Day-ahead electricity demand forecasting for US balancing authorities,
benchmarked against the EIA's own published day-ahead forecast.

<!-- RESULTS:START -->
LightGBM hybrid (+ EIA forecast as input) gets 2.633% MAPE where the EIA's own published forecast gets 3.369%, which is 21.9% better, measured on 25,827 test hours from 2026-08-18 onwards across 12 balancing authorities.

| Model | MAPE % | MAE (MW) | RMSE (MW) | R2 | Peak-hour MAPE % | Hours scored | Skill vs EIA |
|---|---|---|---|---|---|---|---|
| **LightGBM hybrid** (+ EIA forecast as input) | 2.633 | 1,003 | 1,807 | 0.9959 | 2.266 | 25,827 | **+21.9%** |
| **LightGBM** (global, quantile) | 3.279 | 1,273 | 2,242 | 0.9937 | 4.114 | 25,827 | **+2.7%** |
| _EIA official forecast_ | 3.369 | 1,140 | 2,020 | 0.9949 | 2.243 | 25,477 | - (benchmark) |
| **Ensemble** (GBM + LSTM) | 4.205 | 1,462 | 2,309 | 0.9933 | 3.807 | 25,827 | -24.8% |
| Seasonal naive (24h) | 4.949 | 1,534 | 2,584 | 0.9916 | 4.282 | 25,827 | -46.9% |
| **Transformer** encoder | 5.530 | 1,766 | 2,607 | 0.9915 | 3.761 | 25,800 | -64.1% |
| **LSTM** encoder | 5.700 | 1,782 | 2,662 | 0.9911 | 3.594 | 25,800 | -69.2% |
| Weekly naive (168h) | 9.118 | 2,863 | 4,681 | 0.9726 | 8.608 | 25,827 | -170.6% |

The P10, P50 and P90 rows are left out of this table. They draw the prediction interval rather than competing as point forecasts.
<!-- RESULTS:END -->

## What you can do here

| Tab | What it does |
|---|---|
| **Forecast** | Make a live 24-hour forecast with a P10-P90 range for any of the 12 regions, using the current weather forecast |
| **Explorer** | Past demand, the V-shaped link between temperature and demand, and how weekdays differ from weekends |
| **Model Leaderboard** | Every model scored against EIA's own forecast on exactly the same test hours |
| **Anomalies** | Hours that look wrong, found by three detectors that have to agree |
| **Data Quality** | A scorecard covering six categories of data quality |
| **Ask the Grid** | Ask a question in normal English and get SQL and a chart back |

## What is behind it

This Space is just the website. Behind it there is a full data pipeline:

- Downloads data from the EIA and Open-Meteo APIs a bit at a time, remembering
  where it got to so it never re-downloads the same thing
- Stores it in bronze, silver and gold layers, ending in a star schema in DuckDB
- Runs 16 data quality checks covering completeness, validity, consistency,
  timeliness, duplicates and accuracy
- Trains LightGBM with P10/P50/P90 bands, plus an LSTM and a Transformer in
  PyTorch so I could compare them properly
- Finds unusual hours using three different detectors that have to agree: a
  seasonal z-score, an Isolation Forest, and an autoencoder trained on daily
  demand shapes
- Has an LLM that writes SQL, wrapped in guardrails (read-only connection, SELECT
  only, a list of allowed tables, and a row limit)

## Setup

The Ask the Grid tab needs a `GROQ_API_KEY` under
Settings, Variables and secrets. Keys are free at
[console.groq.com/keys](https://console.groq.com/keys). Everything else works with
no setup at all.

## Source

Full pipeline, tests, orchestration and documentation:
[github.com/adwitiyashukla/gridpulse](https://github.com/adwitiyashukla/gridpulse)

Data: [US EIA Form 930](https://www.eia.gov/opendata/) and
[Open-Meteo](https://open-meteo.com/).
