import streamlit as st
import pandas as pd
http://st.title("AI Supply Chain Demand Forecasting")
try:
    df = http://pd.read_csv("sales_data.csv")
except:
    file = http://st.file_uploader("Upload sales_data.csv", type="csv")
    if file is None:
        http://st.stop()
    df = http://pd.read_csv(file)
http://st.subheader("Data")
http://st.dataframe(df.head(20))
num_cols = http://df.select_dtypes(include="number").columns.tolist()
col = http://st.selectbox("Select column to forecast", num_cols)
http://st.subheader("Trend")
http://st.line_chart(df[col])
avg = df[col].tail(7).mean()
http://st.subheader("Next 7 Days Forecast")
forecast = http://pd.DataFrame({"Day": range(1, 8), "Forecast": [round(avg, 2)] * 7})
http://st.dataframe(forecast)
http://st.bar_chart(forecast.set_index("Day"))
