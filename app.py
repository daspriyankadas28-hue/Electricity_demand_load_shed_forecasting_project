import json, sys, joblib, pandas as pd, streamlit as st
sys.path.insert(0, "src")
from features import *

@st.cache_resource
def load():
    return (joblib.load("artifacts/demand_model.joblib"), joblib.load("artifacts/risk_model.joblib"),
            json.load(open("artifacts/feature_columns.json")),
            load_clean("data/Bangladesh_Electricity_Dataset_2019_2026.csv"))
model, risk, cols, hist = load()

st.title("Bangladesh evening peak demand forecast")
last = hist.index.max()
date = pd.Timestamp(st.date_input("Target date", last + pd.Timedelta(days=1),
        min_value=hist.index.min() + pd.Timedelta(days=31), max_value=last + pd.Timedelta(days=1)))
prev = hist[hist.index < date].iloc[-1]
k = str(date.date())  # widgets refresh their defaults when the date changes
holiday = st.selectbox("Holiday category", [0, 1, 2, 3], key="hol"+k)
temp = st.slider("Dhaka maximum temperature (°C)", 10.0, 43.0, float(prev[TEMP]), key="temp"+k)
morning = st.number_input("Morning generation forecast, up to 8:00 (MW, leave empty if not published)", 2000.0, 20000.0, None, key="mor"+k)
st.subheader("Supply constraints (MW)")
cons = [st.number_input(c, 0.0, 10000.0, float(prev[c]), key=c+k) for c in CONS]
st.subheader("Past evening peak demand (MW)")
lags = {n: st.number_input(f"{n} day(s) before", 5000.0, 22000.0,
        float(hist[TARGET].asof(date - pd.Timedelta(days=n))), key=f"lag{n}{k}") for n in (1, 7, 14)}

X, B = make_inputs(hist, date, temp, float("nan") if morning is None else morning, holiday, cons, lags)
demand = lags[1] + model.predict(X[cols["demand"]])[0]
p = risk.predict_proba(B[cols["risk"]])[0, 1]
st.metric("Predicted evening peak demand", f"{demand:,.0f} MW")
msg = f"Severe load shedding (above {cols['threshold']:.0f} MW): risk score {p:.0%}"
(st.error if p >= .6 else st.warning if p >= .35 else st.success)(msg)
st.line_chart(hist.loc[date - pd.Timedelta(days=90):date - pd.Timedelta(days=1), TARGET])
