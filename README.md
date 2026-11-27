# Lahore Smog Early-Warning

https://smogapp.streamlit.app

Every evening: forecast **tomorrow's daily mean PM2.5 in Lahore** and raise an **alert** if it is likely to exceed 125.4 µg/m³ (US EPA "Very unhealthy" starts above 125.4).
A Ridge regression, compared honestly against baselines, with a Streamlit app.

> **Data are modelled, not sensor readings:** CAMS global atmospheric model via the free Open-Meteo API (~45 km resolution, Aug 2022 onwards). This is a learning project, not a health or safety tool.

## Method
- Task: at the end of day D, forecast D+1 using only information up to D (a leakage test is in the notebooks).
- Models predict the *change* `tomorrow − today`. Features: PM2.5/PM10 today, lags, 3- and 7-day means, weather, day-to-day changes, season.
- Splits by target date: train Aug 2022–Jul 2024, validation Aug 2024–Jul 2025, **test Aug 2025–Jul 2026 (used once)**.
- Baselines first: persistence ("tomorrow = today") and AR(1). Models: Ridge, gradient boosting, GRU. Uncertainty by paired block bootstrap.

## Results (test season, 365 days)
| | MAE (µg/m³) |
|---|---|
| Persistence | 13.50 |
| AR(1) | 13.12 |
| **Ridge** | **12.93** |
| Gradient boosting | 12.65 |
| GRU (7 days, 3 seeds) | 12.92 |

Differences in MAE are small and **not reliable**: the model *matched* a strong baseline.
Alert above 125.4 (44 severe days): Ridge caught 40 with 30 false alarms; persistence caught 39 with 37 false alarms, i.e. about 7 fewer false alarms at the same recall. Only 8 "surprise" days (today below the level, tomorrow above), so nothing can be claimed about them. The GRU did not help.

## Limitations
- Modelled data, not sensors; one city; one test season; few severe days.
- Open-Meteo also offers atmospheric-model forecasts; past forecasts are unavailable, so this project cannot compare against them. A real system should use them.
- The live model is refitted on all data up to export time and has no separate test score; the Backtest tab uses the train-only model.
- Health categories are US EPA bands (2024 revision); verify against the official table.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Files: `app.py`, `smog_utils.py`, `model_final.json`, `model_train_only.json`, `history_daily.csv` (from the Step 5 notebook), `notebooks/` (Steps 1–5).
