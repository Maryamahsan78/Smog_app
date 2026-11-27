"""Lahore Smog Early-Warning: tomorrow's PM2.5 forecast and alert from a simple Ridge model, shown next to honest baselines.
Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import smog_utils as su

st.set_page_config(page_title='Lahore Smog Early-Warning', layout='wide')
PERSISTENCE_THRESHOLD = 98.82963651591291                              # alert threshold of the persistence baseline, chosen on the validation season (Step 3)
model_live, model_bt = su.load_model('model_final.json'), su.load_model('model_train_only.json')
history = pd.read_csv('history_daily.csv', index_col=0, parse_dates=True)
LEVEL, THR = model_live['alert_level'], model_live['alert_threshold_predicted']


@st.cache_data(ttl=6 * 3600, show_spinner='Loading the latest data from Open-Meteo...')
def get_live():
    """Returns (daily table, error text, source). Source is 'live', 'cache' (last successful download) or 'bundled'."""
    try:
        d = su.to_daily(su.fetch_hourly(21))
        try: d.to_csv('live_cache.csv')
        except Exception: pass
        return d, '', 'live'
    except Exception as e:
        err = f'{type(e).__name__}: {str(e)[:150]}'
        try:
            c = pd.read_csv('live_cache.csv', index_col=0, parse_dates=True)
            if len(c) and c.index.max() > history.index.max(): return c, err, 'cache'
        except Exception: pass
        return None, err, 'bundled'


live, live_error, source = get_live()
daily = live if live is not None else history
fc = su.latest_forecast(model_live, daily)
if fc is None and live is not None: daily, live, source, fc = history, None, 'bundled', su.latest_forecast(model_live, history)

st.title('Lahore Smog Early-Warning')
st.caption('Tomorrow\'s daily mean PM2.5 for Lahore, forecast from today\'s air quality and weather. **Modelled air quality (CAMS via Open-Meteo, about 45 km resolution), not sensor readings.** A learning project, not a health or safety tool.')
if source != 'live': st.warning(f'Live data could not be loaded right now (the free data service may have hit its daily limit), so the most recent saved data is shown, up to {daily.index.max().date()}. The forecast below is therefore for an earlier day. Please try again later. ({live_error})')
tab1, tab2, tab3 = st.tabs(['Forecast', 'Backtest: how good is it?', 'About and results'])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Based on data through', f"{fc['data_date']:%d %b %Y}"); c2.metric(f"Forecast for {fc['target_date']:%d %b}", f"{fc['forecast']:.0f} µg/m³", f"{round(fc['forecast'] - fc['pm25_today']) + 0:+d} vs the latest day ({fc['pm25_today']:.0f})", delta_color='off')
    c3.metric(f'Alert (severe above {LEVEL:.0f})', 'ALERT' if fc['alert'] else 'No alert', f'raised when the forecast is above {THR:.0f}', delta_color='off')
    c4.markdown(f"**Health category of the forecast**<br><span style='color:{fc['color']};font-size:1.4rem;font-weight:700'>{fc['category']}</span>", unsafe_allow_html=True)
    st.info(su.ADVICE[fc['category']] + ' (General information, not medical advice.)')
    h = daily.pm25_mean.dropna().iloc[-30:]; fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(h.index, h.values, 'k-o', ms=3, lw=1.5, label='daily mean PM2.5 (modelled)')
    ax.plot([fc['data_date'], fc['target_date']], [fc['pm25_today'], fc['forecast']], 'r--', lw=1.2); ax.scatter([fc['target_date']], [fc['forecast']], color='r', s=70, zorder=5, label='forecast')
    ax.axhline(LEVEL, color='#d62728', ls='--', lw=1); ax.text(h.index[0], LEVEL + 3, f'severe level {LEVEL:.0f}', color='#d62728', fontsize=8); ax.axhline(55.4, color='#f08a00', ls=':', lw=1); ax.text(h.index[0], 58, 'Unhealthy 55.4', color='#f08a00', fontsize=8)
    ax.set_ylabel('PM2.5 (µg/m³)'); ax.legend(loc='upper left', fontsize=8); ax.grid(alpha=.3); fig.autofmt_xdate(); fig.tight_layout(); st.pyplot(fig)
    st.markdown('**Last 7 days**'); wk = daily[['pm25_mean', 'pm25_max', 'temp', 'rh', 'wind_speed']].dropna(how='all').iloc[-7:].round(1); wk.index = wk.index.strftime('%a %d %b')
    wk.columns = ['PM2.5 mean', 'PM2.5 max', 'Temp °C', 'Humidity %', 'Wind km/h']; st.dataframe(wk)
    st.caption('How to read the alert: it is raised when the forecast is above a level a little *below* the severe level, because a missed severe day is worse than a false alarm. The threshold was chosen on a validation season, not on the test season.')

with tab2:
    st.write('This tab uses the model that was **fitted on the training years only** (to July 2024). The test season below (Aug 2025 to Jul 2026) was never used to fit or tune anything, so these numbers are honest.')
    t0, t1 = pd.Timestamp('2025-08-01'), pd.Timestamp('2026-07-31'); bt = su.backtest(model_bt, history, t0, t1)
    if len(bt) == 0: st.warning('The bundled history does not cover the test season.'); st.stop()
    mae = lambda c: float(np.abs(bt.actual - bt[c]).mean()); a, b = st.columns(2); a.metric('Test-season MAE: Ridge', f"{mae('predicted'):.2f} µg/m³"); b.metric('Test-season MAE: persistence ("tomorrow = today")', f"{mae('persistence'):.2f} µg/m³")
    cnt = su.alert_counts(bt, LEVEL, THR, PERSISTENCE_THRESHOLD); st.write(f"**Alerts above {LEVEL:.0f} µg/m³:** {cnt['severe days']} severe days in the test season.")
    st.dataframe(pd.DataFrame({'Ridge': cnt['Ridge'], 'Persistence': cnt['Persistence']}).T)
    st.caption('The Ridge forecast is much like "tomorrow = today". Its MAE advantage is small and not reliable, but its alert raised fewer false alarms for about the same number of caught severe days.')
    st.subheader('Look at a window of the test season')
    r = st.slider('Dates', min_value=bt.index.min().to_pydatetime(), max_value=bt.index.max().to_pydatetime(), value=(pd.Timestamp('2025-11-01').to_pydatetime(), pd.Timestamp('2026-01-31').to_pydatetime()), format='DD MMM YYYY')
    w = bt[(bt.index >= pd.Timestamp(r[0])) & (bt.index <= pd.Timestamp(r[1]))]
    if len(w):
        fig, ax = plt.subplots(figsize=(11, 4)); ax.plot(w.index, w.actual, 'k', lw=2, label='actual'); ax.plot(w.index, w.predicted, color='tab:red', lw=1.5, label='Ridge forecast'); ax.plot(w.index, w.persistence, color='tab:blue', lw=1, alpha=.6, label='persistence')
        ax.axhline(LEVEL, color='#d62728', ls='--', lw=1); ax.set_ylabel('PM2.5 (µg/m³)'); ax.legend(); ax.grid(alpha=.3); fig.autofmt_xdate(); fig.tight_layout(); st.pyplot(fig)
        st.caption('Notice that both lines follow the actual curve one day late: a sudden jump or drop is hard to see coming from the data of the day before.')

with tab3:
    st.markdown(f"""
### What this is
Every evening, a **Ridge regression** (a linear model) forecasts the next day's mean PM2.5 in Lahore from today's PM2.5, PM10, weather and how these changed since yesterday. It predicts the *change* from today's value. The data are hourly values from the CAMS atmospheric model through the free Open-Meteo API (Aug 2022 onwards).

### Honest results (test season Aug 2025 to Jul 2026, 365 days, model fitted on the training years only)
- **Forecast error (MAE):** Ridge 12.93 µg/m³, AR(1) 13.12, persistence 13.50. The differences are small and the Ridge advantage is **not reliable** (the bootstrap intervals include zero). Gradient boosting (12.65) and a GRU (12.92) did no better in a meaningful way. In short: the model **matched** a strong baseline.
- **Alert for severe days (above {LEVEL:.0f} µg/m³, 44 days):** Ridge caught 40 with 30 false alarms; persistence caught 39 with 37 false alarms. That is about 7 fewer false alarms for the same recall, and the interval of the difference stays on one side of zero.
- Only **8** "surprise" days (today below the level, tomorrow above) exist in the test season, so nothing can be claimed about them.

### Limitations
- The data are **modelled** values at about 45 km resolution, not sensor readings. They can differ from street-level measurements.
- The same data source offers atmospheric-model forecasts for coming days. This project does **not** compare against them, because their past forecasts are not available here. A real warning system should use them.
- One test season, few severe days, one city. Nothing here should be used for health or safety decisions.
- The live model is the same Ridge refitted on all data up to the date it was exported. That refit has no separate test score; the numbers above are for the training-years model.
- The health categories are the US EPA bands for 24-hour PM2.5 (2024 revision); check the official table for exact values.

### Run it yourself
`pip install -r requirements.txt` then `streamlit run app.py`. The notebooks in the repository show every step (data, baselines, models, test season).
""")
