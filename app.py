import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Flight Price Prediction",
    page_icon="✈️",
    layout="wide"
)

# Load model
with open("flight_price_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load dataset
df = pd.read_csv("flightticket.csv")

# Title
st.title("✈️ Airplane Ticket Price Prediction")
st.write("Predict flight ticket prices using Machine Learning.")

st.divider()

# Sidebar
st.sidebar.header("Enter Flight Details")

airline = st.sidebar.selectbox(
    "Select Airline",
    df["Airline"].unique()
)

source = st.sidebar.selectbox(
    "Select Source",
    df["Source"].unique()
)

destination = st.sidebar.selectbox(
    "Select Destination",
    df["Destination"].unique()
)

duration = st.sidebar.number_input(
    "Flight Duration (Hours)",
    min_value=0.5,
    max_value=20.0,
    value=2.0,
    step=0.1
)

stops = st.sidebar.selectbox(
    "Number of Stops",
    sorted(df["Stops"].unique())
)

flight_class = st.sidebar.selectbox(
    "Select Class",
    df["Class"].unique()
)

# Prediction button
if st.sidebar.button("🔮 Predict Ticket Price"):

    input_data = pd.DataFrame({
        "Airline": [airline],
        "Source": [source],
        "Destination": [destination],
        "Duration_Hours": [duration],
        "Stops": [stops],
        "Class": [flight_class]
    })

    prediction = model.predict(input_data)

    st.success(
        f"💰 Estimated Ticket Price: ₹{prediction[0]:,.0f}"
    )

st.divider()

# Dataset overview
st.header("📊 Flight Price Analysis")

col1, col2 = st.columns(2)

# Graph 1: Average price by airline
with col1:

    st.subheader("Average Ticket Price by Airline")

    average_price = df.groupby(
        "Airline"
    )["Price"].mean()

    st.bar_chart(average_price)

# Graph 2: Price by flight class
with col2:

    st.subheader("Average Price by Class")

    class_price = df.groupby(
        "Class"
    )["Price"].mean()

    st.bar_chart(class_price)

st.divider()

# Graph 3: Duration vs Price
st.subheader("Flight Duration vs Ticket Price")

st.scatter_chart(
    df,
    x="Duration_Hours",
    y="Price"
)

st.divider()

# Dataset table
st.subheader("📋 Dataset")

st.dataframe(df)