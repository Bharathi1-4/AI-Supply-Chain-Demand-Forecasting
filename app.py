import streamlit as st
import pandas as pd

st.title("AI Supply Chain Demand Forecasting")
st.write("Upload your sales data CSV file")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Data Preview:")
    st.write(df.head())
    st.line_chart(df.select_dtypes(include='number'))
