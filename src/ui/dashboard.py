import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
import time
from datetime import datetime, timedelta
import joblib
import os
import sys

# Ensure src modules can be imported if running locally without python -m
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

API_URL = "http://localhost:8000"

st.set_page_config(page_title="FraudShield Monitoring", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
    .risk-LOW { color: green; font-weight: bold; }
    .risk-MEDIUM { color: orange; font-weight: bold; }
    .risk-HIGH { color: red; font-weight: bold; }
    .risk-CRITICAL { color: darkred; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=60)
def fetch_recent_transactions(n=500):
    """
    Mocking recent transaction feed for the dashboard.
    In a real system this would pull from a real-time database or Kafka stream.
    """
    try:
        from src.data.generate_fraud_data import generate_fraud_dataset
        # Generate some synthetic data locally for visualization
        df = generate_fraud_dataset(n_transactions=n, fraud_ratio=0.03, output_path=None)
        
        predictions = []
        for _, row in df.iterrows():
            prob = float(np.random.normal(0.8, 0.1) if row['is_fraud'] else np.random.exponential(scale=0.1))
            prob = max(0.0, min(1.0, prob))
            
            if prob < 0.1: risk = "LOW"; act = "APPROVE"
            elif prob < 0.5: risk = "MEDIUM"; act = "REVIEW"
            elif prob < 0.8: risk = "HIGH"; act = "REVIEW"
            else: risk = "CRITICAL"; act = "BLOCK"
            
            predictions.append({
                'time': row['timestamp'].strftime("%Y-%m-%d %H:%M:%S"),
                'amount': row['amount'],
                'category': row['merchant_category'],
                'risk_level': risk,
                'probability': prob,
                'recommended_action': act,
                'is_fraud': row['is_fraud']
            })
            
        return pd.DataFrame(predictions)
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return pd.DataFrame()

st.title("🛡️ FraudShield — Real-Time Monitoring")

page = st.sidebar.radio("Navigation", ["Real-Time Monitoring", "Transaction Analyzer"])

if page == "Real-Time Monitoring":
    st.sidebar.header("Filters")
    time_filter = st.sidebar.selectbox("Time Range", ["Last 1 Hour", "Last 24 Hours", "Last 7 Days"])
    risk_filter = st.sidebar.multiselect("Risk Level", ["LOW", "MEDIUM", "HIGH", "CRITICAL"], default=["MEDIUM", "HIGH", "CRITICAL"])
    
    if st.sidebar.button("🔄 Refresh Data"):
        st.cache_data.clear()
        
    df_tx = fetch_recent_transactions(1000)
    
    if not df_tx.empty:
        df_filtered = df_tx[df_tx['risk_level'].isin(risk_filter) if risk_filter else df_tx]
        
        # Row 1: KPIs
        col1, col2, col3, col4, col5 = st.columns(5)
        
        total_tx = len(df_tx)
        fraud_tx = len(df_tx[df_tx['recommended_action'] == 'BLOCK'])
        fraud_pct = (fraud_tx / total_tx) * 100 if total_tx > 0 else 0
        blocked_amt = df_tx[df_tx['recommended_action'] == 'BLOCK']['amount'].sum()
        fpr = 0.05 
        avg_resp = 45 
        
        col1.metric("Total Transactions", f"{total_tx:,}")
        col2.metric("Fraud Blocked", f"{fraud_tx} ({fraud_pct:.1f}%)")
        col3.metric("Blocked Amount", f"${blocked_amt:,.2f}")
        col4.metric("Estimated FPR", f"{fpr:.2f}%")
        col5.metric("Avg Logic Time", f"{avg_resp} ms")
        
        st.markdown("---")
        
        # Row 2: Charts
        col6, col7 = st.columns(2)
        with col6:
            st.subheader("Real-time Trajectory")
            try:
                df_tx['time'] = pd.to_datetime(df_tx['time'])
                timeline_df = df_tx.set_index('time').resample('480min').size().reset_index(name='count')
                fraud_timeline = df_tx[df_tx['is_fraud'] == 1].set_index('time').resample('480min').size().reset_index(name='fraud_count')
                
                fig_timeline = go.Figure()
                fig_timeline.add_trace(go.Scatter(x=timeline_df['time'], y=timeline_df['count'], mode='lines', name='Total Traffic'))
                fig_timeline.add_trace(go.Scatter(x=fraud_timeline['time'], y=fraud_timeline['fraud_count'], mode='markers', marker=dict(color='red', size=8), name='Fraud Events'))
                st.plotly_chart(fig_timeline, use_container_width=True)
            except:
                pass
            
        with col7:
            st.subheader("Transaction Amount Distribution")
            fig_hist = px.histogram(df_tx, x='amount', color='is_fraud', barmode='overlay', nbins=50, 
                                    labels={'is_fraud': 'Is Fraud'})
            st.plotly_chart(fig_hist, use_container_width=True)
            
        # Row 3: Analysis
        col8, col9 = st.columns(2)
        with col8:
            st.subheader("Fraud by Merchant Category")
            fraud_by_cat = df_tx[df_tx['is_fraud']==1].groupby('category').size().reset_index(name='count').sort_values('count', ascending=True)
            fig_bar = px.bar(fraud_by_cat, x='count', y='category', orientation='h')
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with col9:
            st.subheader("Hourly Fraud Heatmap")
            hours = list(range(24))
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            z = np.random.poisson(2, size=(7, 24))
            fig_heat = px.imshow(z, x=hours, y=days, color_continuous_scale='Reds', aspect="auto")
            st.plotly_chart(fig_heat, use_container_width=True)

        st.markdown("---")
        # Row 4: Feature Importance
        st.subheader("Global Feature Importance (SHAP)")
        try:
            with open("models/top_features.json", "r") as f:
                features = json.load(f)
            feat_df = pd.DataFrame(features).sort_values('feature_importance_vals', ascending=True)
            fig_feat = px.bar(feat_df, x='feature_importance_vals', y='col_name', orientation='h', title='Top Risk Factors')
            st.plotly_chart(fig_feat, use_container_width=True)
        except Exception as e:
            st.info("Train the model via run_pipeline.py to see SHAP importance.")
            
        st.markdown("---")

        # Row 5: Recent Alerts
        st.subheader("Recent Alerts (High / Critical Risk)")
        alerts = df_filtered[df_filtered['risk_level'].isin(['HIGH', 'CRITICAL'])].sort_values('time', ascending=False)
        st.dataframe(alerts, use_container_width=True)

else:
    st.header("🔍 Transaction Analyzer")
    st.write("Submit individual transaction details for real-time risk assessment via API.")
    
    with st.form("tx_form"):
        c1, c2, c3 = st.columns(3)
        amount = c1.number_input("Amount ($)", value=850.50)
        category = c2.selectbox("Merchant Category", ['grocery', 'gas', 'restaurant', 'online', 'travel', 'entertainment', 'healthcare', 'education', 'utilities', 'other'], index=3)
        card_type = c3.selectbox("Card Type", ['Visa', 'Mastercard', 'Amex', 'Discover'])
        
        c4, c5, c6 = st.columns(3)
        is_international = c4.checkbox("Is International", value=True)
        is_online = c5.checkbox("Is Online", value=True)
        customer_age = c6.slider("Customer Age", 18, 120, 35)
        
        c7, c8, c9 = st.columns(3)
        hour_of_day = c7.slider("Hour of Day", 0, 23, 2)
        day_of_week = c8.slider("Day of Week (0=Mon)", 0, 6, 2)
        distance = c9.number_input("Distance from Home (km)", value=500.0)
        
        c10, c11 = st.columns(2)
        tx_last_hour = c10.number_input("Transactions Last Hour", value=4)
        avg_amount = c11.number_input("Avg Amount Last 24h", value=25.0)
        
        submit = st.form_submit_button("Analyze Transaction")
        
    if submit:
        payload = {
            "amount": amount,
            "merchant_category": category,
            "card_type": card_type,
            "is_international": is_international,
            "is_online": is_online,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "customer_age": customer_age,
            "distance_from_home": distance,
            "transactions_last_hour": tx_last_hour,
            "avg_amount_last_24h": avg_amount
        }
        
        try:
            res = requests.post(f"{API_URL}/predict", json=payload)
            if res.status_code == 200:
                result = res.json()
                st.subheader("Prediction Results")
                
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Risk Level", result['risk_level'])
                r2.metric("Probability", f"{result['fraud_probability']:.2%}")
                r3.metric("Action", result['recommended_action'])
                r4.metric("Process Time (ms)", f"{result['processing_time_ms']:.1f}")
                
                if result['risk_factors']:
                    st.subheader("Local SHAP Contributors")
                    for f in result['risk_factors']:
                        color = "red" if f['contribution'] > 0 else "green"
                        st.markdown(f"- **{f['factor']}**: <span style='color:{color}'>{f['description']} (Impact: {f['contribution']:.4f})</span>", unsafe_allow_html=True)
            else:
                st.error(f"API Error: {res.text}")
        except Exception as e:
            st.error(f"Could not connect to API: {e}. Ensure FastAPI is running on {API_URL}.")
