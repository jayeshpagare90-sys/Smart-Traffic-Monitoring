import streamlit as st

def show_metrics(data):

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Vehicles", data["total"])
    col2.metric("Average Vehicles", data["average_vehicles"])
    col3.metric("Traffic Status", data["traffic_status"])

def show_vehicle_counts(counts):

    st.subheader("Vehicle Classification")

    columns = st.columns(4)

    for column, (name, count) in zip(columns, counts.items()):
        column.metric(name, count)
