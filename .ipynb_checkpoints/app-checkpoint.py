import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Anomaly detector project",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("Anomaly detector project")

# Sidebar
st.sidebar.header("Controls")

# Load data
def load_data():

    df = pd.read_csv('raw_data/factory_sensor_simulator_2040.csv')

    return df

data = load_data()

def cleaning_data(df):
    """
    input raw df
    Returns DataFrame cleaned
    """
    df = data
    machines_to_keep = ['Furnace', 'Boiler', 'Heat_Exchanger']
    df = df[df['Machine_Type'].isin(machines_to_keep)]
    df_clean = df.drop(columns=['Laser_Intensity', 'Hydraulic_Pressure_bar', 'Coolant_Flow_L_min', 'AI_Override_Events', 'AI_Supervision', 'Error_Codes_Last_30_Days'])
    df_clean = df_clean[df_clean['Vibration_mms'] > 0]
    df_clean = df_clean[df_clean['Power_Consumption_kW'] > 0]
    df_clean['Installation_Year'] = df_clean['Installation_Year'] - 15
    return df_clean

df = cleaning_data(data)


st.subheader("target distribution")
target_col = 'Failure_Within_7_Days'
target_counts = df[target_col].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
# Bar plot
target_counts.plot(kind='bar', ax=axes[0])
axes[0].set_title('Target Variable Distribution (Counts)')
axes[0].set_xlabel('Failure Within 7 Days')
axes[0].set_ylabel('Count')
# Pie chart
axes[1].pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%')
axes[1].set_title('Target Variable Distribution (Proportions)')
plt.tight_layout()
st.pyplot(fig)

st.subheader("correlation")
df[target_col] = df[target_col].astype(int)
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
correlation = df[numerical_cols].corr()
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(correlation, annot=True, ax=ax)
st.pyplot(fig)
