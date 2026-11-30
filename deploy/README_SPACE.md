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
LightGBM hybrid (+ EIA forecast as input) gets 2.567% MAPE where the EIA's own published forecast gets 3.592%, which is 28.6% better, measured on 25,816 test hours from 2026-09-01 onwards across 12 balancing authorities.

| Model | MAPE % | MAE (MW) | RMSE (MW) | R2 | Peak-hour MAPE % | Hours scored | Skill vs EIA |
|---|---|---|---|---|---|---|---|
| **LightGBM hybrid** (+ EIA forecast as input) | 2.567 | 941 | 1,712 | 0.9960 | 2.477 | 25,816 | **+28.6%** |
| **LightGBM** (global, quantile) | 3.240 | 1,212 | 2,123 | 0.9939 | 4.293 | 25,816 | **+9.8%** |
| _EIA official forecast_ | 3.592 | 1,131 | 2,059 | 0.9943 | 1.992 | 25,504 | - (benchmark) |
| **Ensemble** (GBM + LSTM) | 4.368 | 1,422 | 2,174 | 0.9936 | 4.530 | 25,816 | -21.6% |
| Seasonal naive (24h) | 4.971 | 1,496 | 2,525 | 0.9914 | 4.512 | 25,816 | -38.4% |
| **Transformer** encoder | 6.037 | 2,064 | 3,166 | 0.9865 | 4.648 | 25,788 | -68.1% |
| **LSTM** encoder | 6.053 | 1,761 | 2,554 | 0.9912 | 4.788 | 25,788 | -68.5% |
| Weekly naive (168h) | 9.255 | 2,761 | 4,512 | 0.9725 | 8.416 | 25,816 | -157.6% |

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
