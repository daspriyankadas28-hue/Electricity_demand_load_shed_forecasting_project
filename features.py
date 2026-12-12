import numpy as np, pandas as pd

TARGET = "Max. Demand at eve. peak (Generation end)"
GEN = "Evening-peak Generation (Generation end)"
TEMP = "Maximum Temperature in Dhaka was"
MORNING = "Minimum Generation Forecast up to 8:00 hrs."
CONS = ["Gas/LF limitation", "Coal supply Limitation",
        "Low water level in Kaptai lake", "Plants under shut down/ maintenance"]
ZONES = ["Dhaka", "Chattogram", "Rajshahi", "Mymensingh", "Sylhet",
         "Barishal", "Rangpur", "Cumilla", "Khulna"]
LOADS = [z + "_load" for z in ZONES]

def load_clean(path):
    d = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    assert not d.Date.duplicated().any(), "duplicate dates"
    d = d.set_index("Date").reindex(pd.date_range(d.Date.min(), d.Date.max()))
    d.index.name = "Date"
    d["observed"] = d[TARGET].notna()
    d["total_load"] = d[LOADS].sum(axis=1, min_count=9)
    d.loc[d[TEMP] <= 5, TEMP] = np.nan          # impossible in Dhaka
    # past-only fill: never borrows a future value
    cols = [TARGET, GEN, TEMP] + CONS
    d[cols] = d[cols].ffill()
    d["Holiday_cat"] = d["Holiday_cat"].fillna(0)
    return d

def build_features(d):
    X = pd.DataFrame(index=d.index)
    for name, col in [("demand", TARGET), ("gen", GEN), ("temp", TEMP)]:
        past = d[col].shift(1)                  # nothing from day t
        for k in (1, 2, 7, 14):
            X[f"{name}_lag_{k}d"] = d[col].shift(k)
        for w in (7, 14, 30):
            X[f"{name}_mean_{w}d"] = past.rolling(w).mean()
            X[f"{name}_std_{w}d"] = past.rolling(w).std()
    doy, mon = d.index.dayofyear, d.index.month
    X["doy_sin"], X["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
    X["month_sin"], X["month_cos"] = np.sin(2*np.pi*mon/12), np.cos(2*np.pi*mon/12)
    X["dow"] = d.index.dayofweek
    X["weekend"] = d.index.dayofweek.isin([4, 5]).astype(int)   # Fri, Sat
    X["Holiday_cat"] = d["Holiday_cat"]
    X["trend"] = (d.index - pd.Timestamp("2019-01-01")).days
    X["temp"] = d[TEMP]                         # stands in for a weather forecast
    X["cdd28"] = (d[TEMP] - 28).clip(lower=0)
    X["cdd30"] = (d[TEMP] - 30).clip(lower=0)
    X["morning_forecast"] = d[MORNING]
    X["total_constraint_lag_1d"] = d[CONS].sum(axis=1).shift(1)
    return X

def build_task_b(d):
    X = build_features(d)
    for c in CONS:
        X[c] = d[c]                             # same-day: scenario inputs
    X["total_constraint_mw"] = d[CONS].sum(axis=1)
    X["load_lag_1d"] = d["total_load"].shift(1)
    return X

def make_inputs(hist, date, temp, morning, holiday, cons, lags):
    """History before `date` + user inputs -> one row per model, same code as training."""
    date = pd.Timestamp(date)
    h = hist[hist.index < date].copy()
    for k, v in lags.items():
        h.loc[date - pd.Timedelta(days=k), TARGET] = v
    h.loc[date, [TEMP, MORNING, "Holiday_cat"] + CONS] = [temp, morning, holiday] + list(cons)
    return build_features(h).loc[[date]], build_task_b(h).loc[[date]]
