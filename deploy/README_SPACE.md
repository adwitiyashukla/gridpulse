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
LightGBM hybrid (+ EIA forecast as input) gets 2.371% MAPE where the EIA's own published forecast gets 3.637%, which is 34.8% better, measured on 25,839 test hours from 2026-09-22 onwards across 12 balancing authorities.

| Model | MAPE % | MAE (MW) | RMSE (MW) | R2 | Peak-hour MAPE % | Hours scored | Skill vs EIA |
|---|---|---|---|---|---|---|---|
| **LightGBM hybrid** (+ EIA forecast as input) | 2.371 | 761 | 1,206 | 0.9978 | 1.905 | 25,839 | **+34.8%** |
| **LightGBM** (global, quantile) | 3.066 | 1,025 | 1,634 | 0.9960 | 3.673 | 25,839 | **+15.7%** |
| _EIA official forecast_ | 3.637 | 1,098 | 1,983 | 0.9942 | 1.700 | 25,622 | - (benchmark) |
| **Ensemble** (GBM + LSTM) | 3.992 | 1,196 | 1,793 | 0.9952 | 4.071 | 25,839 | -9.8% |
| Seasonal naive (24h) | 4.790 | 1,393 | 2,324 | 0.9920 | 4.050 | 25,839 | -31.7% |
| **LSTM** encoder | 5.435 | 1,500 | 2,245 | 0.9925 | 4.541 | 25,818 | -49.4% |
| **Transformer** encoder | 6.034 | 1,830 | 2,722 | 0.9890 | 6.151 | 25,818 | -65.9% |
| Weekly naive (168h) | 8.641 | 2,435 | 3,977 | 0.9765 | 7.355 | 25,839 | -137.6% |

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
