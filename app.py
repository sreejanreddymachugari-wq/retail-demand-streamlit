from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_models():
    return joblib.load(BASE_DIR / 'retail_best_reg.pkl'), joblib.load(BASE_DIR / 'retail_gb_clf.pkl')

reg_model, clf_model = load_models()
st.title('Retail Demand & Stockout Risk Monitor')

tab1, tab2 = st.tabs(['Single Order', 'Batch Upload'])
with tab1:
    store = st.selectbox('Store', ['Hyderabad-Central', 'Secunderabad-Hub', 'Gachibowli-Mart', 'Madhapur-Express', 'Kukatpally-Store', 'Warangal-Outlet'])
    category = st.selectbox('Category', ['Dairy', 'Produce', 'Pantry', 'Beverages'])
    day = st.selectbox('DayOfWeek', ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    units = st.slider('UnitsSold', 10, 200, 75, step=5)
    price = st.slider('UnitPrice_INR', 30.0, 400.0, 150.0, step=5.0)
    promo = st.slider('PromoPct', 0, 40, 10, step=5)
    stock = st.slider('StockRemainingPct', 5, 100, 40, step=1)
    th = st.slider('Stockout Threshold', 0.10, 0.90, 0.50, step=0.05)

    row = pd.DataFrame([{'Store': store, 'Category': category, 'DayOfWeek': day, 'UnitsSold': units, 'UnitPrice_INR': price, 'PromoPct': promo, 'StockRemainingPct': stock}])
    rev = float(reg_model.predict(row)[0])
    prob = float(clf_model.predict_proba(row)[0, 1])
    st.metric('Predicted Revenue', f'₹{rev:,.0f}')
    st.metric('Stockout Probability', f'{prob:.3f}')
    st.write('Alert:', 'STOCKOUT RISK (1)' if prob >= th else 'OK (0)')

with tab2:
    bth = st.slider('Batch Threshold', 0.10, 0.90, 0.50, step=0.05)
    up = st.file_uploader('Upload CSV or XLSX', type=['csv', 'xlsx'])
    if up is not None:
        in_df = pd.read_csv(up) if up.name.endswith('.csv') else pd.read_excel(up)
        cols = ['Store', 'Category', 'DayOfWeek', 'UnitsSold', 'UnitPrice_INR', 'PromoPct', 'StockRemainingPct']
        out = in_df.copy()
        out['Pred_Revenue_INR'] = np.round(reg_model.predict(in_df[cols]), 0).astype(int)
        out['Pred_StockoutProb'] = np.round(clf_model.predict_proba(in_df[cols])[:, 1], 3)
        out['Pred_StockoutRisk'] = (out['Pred_StockoutProb'] >= bth).astype(int)
        st.dataframe(out, use_container_width=True)
        st.download_button('Download Scored CSV', out.to_csv(index=False).encode('utf-8'), 'scored_orders.csv', 'text/csv')
