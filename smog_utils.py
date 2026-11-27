"""Helpers for the Lahore Smog Early-Warning app: data download, daily table, features, Ridge prediction, health categories.

The model is a Ridge regression stored as plain numbers in JSON (no scikit-learn needed). It predicts the CHANGE
"tomorrow - today" of the daily mean PM2.5 from information known at the end of day D, exactly as in the notebooks.
"""
import json
import numpy as np
import pandas as pd
import requests

LAT, LON = 31.5497, 74.3436                                         # Lahore city centre
AQ_URL = 'https://air-quality-api.open-meteo.com/v1/air-quality'
WX_URL = 'https://archive-api.open-meteo.com/v1/archive'
AQ_VARS = ['pm2_5', 'pm10', 'dust', 'aerosol_optical_depth']
WX_VARS = ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m', 'surface_pressure', 'precipitation', 'wind_speed_10m', 'wind_direction_10m', 'cloud_cover']

# US EPA categories for 24-hour mean PM2.5 (ug/m3), 2024 revision. Check the current official EPA table before you quote them.
CATEGORIES = [(9.0, 'Good', '#2e9e4f'), (35.4, 'Moderate', '#d4b000'), (55.4, 'Unhealthy for sensitive groups', '#f08a00'),
              (125.4, 'Unhealthy', '#d62728'), (225.4, 'Very unhealthy', '#8e44ad'), (float('inf'), 'Hazardous', '#7e0023')]
ADVICE = {'Good': 'Air quality is good.', 'Moderate': 'Acceptable for most people; unusually sensitive people may notice effects.',
          'Unhealthy for sensitive groups': 'Children, older adults and people with heart or lung conditions should limit long or heavy outdoor activity.',
          'Unhealthy': 'Everyone should reduce long or heavy outdoor activity; sensitive groups should avoid it.',
          'Very unhealthy': 'Avoid outdoor activity where possible; sensitive groups should stay indoors.',
          'Hazardous': 'Stay indoors if you can and avoid any outdoor exertion.'}


def category(pm25):
    for upper, name, color in CATEGORIES:
        if pm25 <= upper: return name, color
    return CATEGORIES[-1][1], CATEGORIES[-1][2]


def load_model(path):
    return json.load(open(path))


# ------------------------------------------------------------------ live data
def _fetch(url, variables, start, end):
    params = {'latitude': LAT, 'longitude': LON, 'hourly': ','.join(variables), 'start_date': start, 'end_date': end, 'timezone': 'Asia/Karachi'}
    r = requests.get(url, params=params, timeout=30)
    if r.status_code != 200: raise RuntimeError(f'HTTP {r.status_code}: {r.text[:200]}')
    h = r.json()['hourly']; return pd.DataFrame(h).assign(time=lambda d: pd.to_datetime(d['time'])).set_index('time')


def fetch_hourly(days_back=21):
    """Hourly air quality + weather for the last `days_back` days from Open-Meteo (the same two sources as the training data)."""
    today = pd.Timestamp.today().normalize(); start = (today - pd.Timedelta(days=days_back)).strftime('%Y-%m-%d')
    aq = _fetch(AQ_URL, AQ_VARS, start, today.strftime('%Y-%m-%d'))
    try: wx = _fetch(WX_URL, WX_VARS, start, today.strftime('%Y-%m-%d'))
    except Exception: wx = _fetch(WX_URL, WX_VARS, start, (today - pd.Timedelta(days=1)).strftime('%Y-%m-%d'))      # the weather archive may not have today yet
    return aq.join(wx, how='outer')


def to_daily(hourly):
    """Same daily aggregation as Step 1: a day with fewer than 20 valid PM2.5 hours is missing; wind averaged as vector components."""
    h = hourly.copy(); rad = np.deg2rad(h.wind_direction_10m); h['wind_u'] = -h.wind_speed_10m * np.sin(rad); h['wind_v'] = -h.wind_speed_10m * np.cos(rad)
    g = h.groupby(h.index.date); n_valid = g.pm2_5.count()
    d = pd.DataFrame({'pm25_mean': g.pm2_5.mean(), 'pm25_max': g.pm2_5.max(), 'pm10_mean': g.pm10.mean(), 'dust_mean': g.dust.mean(), 'aod_mean': g.aerosol_optical_depth.mean(),
                      'temp': g.temperature_2m.mean(), 'rh': g.relative_humidity_2m.mean(), 'dewpoint': g.dew_point_2m.mean(), 'pressure': g.surface_pressure.mean(), 'rain': g.precipitation.sum(min_count=20),
                      'wind_speed': g.wind_speed_10m.mean(), 'wind_u': g.wind_u.mean(), 'wind_v': g.wind_v.mean(), 'cloud': g.cloud_cover.mean(), 'hours_valid': n_valid})
    d.index = pd.to_datetime(d.index); d.loc[d.hours_valid < 20, [c for c in d.columns if c != 'hours_valid']] = np.nan; return d


# ------------------------------------------------------------------ features and prediction (identical to the notebooks)
def build_table(d):
    t = pd.DataFrame(index=d.index)
    t['pm25_today'] = d.pm25_mean; t['pm25_max_today'] = d.pm25_max; t['pm10_today'] = d.pm10_mean
    for k in (1, 2, 3): t[f'pm25_lag{k}'] = d.pm25_mean.shift(k)
    t['pm25_mean3'] = d.pm25_mean.rolling(3).mean(); t['pm25_mean7'] = d.pm25_mean.rolling(7).mean(); t['pm25_change1'] = d.pm25_mean - d.pm25_mean.shift(1)
    for c in ['temp', 'rh', 'pressure', 'rain', 'cloud', 'wind_speed', 'wind_u', 'wind_v']: t[c + '_today'] = d[c]
    for c, n in [('wind_speed', 'wind'), ('temp', 'temp'), ('pressure', 'pressure'), ('rh', 'rh')]: t[n + '_change1'] = d[c] - d[c].shift(1)
    doy = d.index.dayofyear; t['doy_sin'] = np.sin(2 * np.pi * doy / 365.25); t['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)
    t['target_pm25'] = d.pm25_mean.shift(-1); t['target_date'] = d.index + pd.Timedelta(days=1); return t


def predict(model, table):
    """Forecast of tomorrow's PM2.5 for every row: today + predicted change."""
    z = (table[model['features']].values.astype(float) - np.array(model['mean'])) / np.array(model['scale'])
    return table['pm25_today'].values + model['intercept'] + z @ np.array(model['coef'])


def latest_forecast(model, daily):
    """Forecast for the day after the latest day with complete data. Returns None if there is no complete day."""
    t = build_table(daily); ok = t[model['features']].notna().all(axis=1)
    if not ok.any(): return None
    row = t[ok].iloc[[-1]]; f = float(predict(model, row)[0]); f = max(f, 0.0); name, color = category(f)
    return {'data_date': row.index[0], 'target_date': row.target_date.iloc[0], 'pm25_today': float(row.pm25_today.iloc[0]), 'forecast': f,
            'alert': f > model['alert_threshold_predicted'], 'category': name, 'color': color, 'row': row}


def backtest(model, daily, start, end):
    """One-step-ahead predictions for target dates in [start, end] with the actual values and the persistence baseline."""
    t = build_table(daily).dropna(); t = t[(t.target_date >= start) & (t.target_date <= end)]
    out = pd.DataFrame({'actual': t.target_pm25.values, 'predicted': np.maximum(predict(model, t), 0), 'persistence': t.pm25_today.values}, index=t.target_date.values); return out


def alert_counts(bt, level, threshold_model, threshold_persistence):
    y = bt.actual.values > level; a = bt.predicted.values > threshold_model; p = bt.persistence.values > threshold_persistence
    f = lambda al: {'alerts': int(al.sum()), 'caught': int((al & y).sum()), 'false alarms': int((al & ~y).sum()), 'missed': int((~al & y).sum())}
    return {'severe days': int(y.sum()), 'Ridge': f(a), 'Persistence': f(p)}
