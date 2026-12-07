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
LightGBM hybrid (+ EIA forecast as input) gets 2.472% MAPE where the EIA's own published forecast gets 3.591%, which is 31.2% better, measured on 25,815 test hours from 2026-09-08 onwards across 12 balancing authorities.

| Model | MAPE % | MAE (MW) | RMSE (MW) | R2 | Peak-hour MAPE % | Hours scored | Skill vs EIA |
|---|---|---|---|---|---|---|---|
| **LightGBM hybrid** (+ EIA forecast as input) | 2.472 | 849 | 1,402 | 0.9972 | 2.133 | 25,815 | **+31.2%** |
| **LightGBM** (global, quantile) | 3.146 | 1,109 | 1,851 | 0.9951 | 3.902 | 25,815 | **+12.4%** |
| _EIA official forecast_ | 3.591 | 1,113 | 2,025 | 0.9942 | 2.021 | 25,551 | - (benchmark) |
| **Ensemble** (GBM + LSTM) | 3.883 | 1,121 | 1,657 | 0.9961 | 3.134 | 25,815 | -8.2% |
| Seasonal naive (24h) | 4.950 | 1,463 | 2,435 | 0.9916 | 4.261 | 25,815 | -37.9% |
| **LSTM** encoder | 5.234 | 1,315 | 1,834 | 0.9952 | 2.735 | 25,788 | -45.8% |
| **Transformer** encoder | 6.181 | 2,018 | 2,972 | 0.9874 | 6.067 | 25,788 | -72.1% |
| Weekly naive (168h) | 9.016 | 2,591 | 4,214 | 0.9747 | 7.768 | 25,815 | -151.1% |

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
