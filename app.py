import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import preprocess_classification, cleaning_data, anomaly_classification_models
from sklearn.ensemble import RandomForestClassifier
import pickle
from PIL import Image
from sklearn.metrics import r2_score, mean_squared_error, confusion_matrix, ConfusionMatrixDisplay

# Set page config
st.set_page_config(
    page_title="Anomaly detector project",
    layout="wide",
    initial_sidebar_state="expanded"
)


loaded_model = pickle.load(open('save_best_model.sav', 'rb'))
loaded_reg_model = pickle.load(open('save_best_regression_model.sav', 'rb'))

st.sidebar.header("Control Panel")
menu = st.sidebar.radio("Select Page", ["Data Visualization", "Get Predictions", "Try your own data"])

if menu == "Data Visualization":
    st.header("Data Visualization")
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        st.subheader("Raw Data")
        st.dataframe(data.head())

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

    if st.button('Clean Data'):
            df = cleaning_data(data)
            st.subheader("Cleaned Data")
            st.dataframe(df.head())

            # Target distribution
            target_col = 'Failure_Within_7_Days'
            target_counts = df[target_col].value_counts()

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            target_counts.plot(kind='bar', ax=axes[0], color='skyblue')
            axes[0].set_title('Target Counts')
            axes[0].set_xlabel('Failure Within 7 Days')
            axes[0].set_ylabel('Count')

            axes[1].pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', colors=['#ff9999','#66b3ff'])
            axes[1].set_title('Target Proportions')

            plt.tight_layout()
            st.pyplot(fig)





elif menu == "Get Predictions":
    st.header("Machine Predictions")

    # Let the user choose task type
    task_type = st.radio(
        "Select Task",
        ("Classification: Failure Within 7 Days", "Regression: Remaining Useful Life Days")
    )
    if task_type.startswith("Classification"):
        st.subheader("Failure Within 7 Days Prediction")

# User input
        slider_temp = st.sidebar.slider('Temperature_C', 3.0, 122.0, 1.0)
        slider_vibr = st.sidebar.slider('Vibration_mms', 0.1, 32.0, 0.1)
        slider_op_hours = st.sidebar.slider('Operational_Hours', 0, 100000, 50)
        slider_sound = st.sidebar.slider('Sound_dB', 10.0, 120.0, 1.0)
        installation_year = st.sidebar.number_input('Installation_Year', min_value=2000, max_value=2025, value=2010, step=1)
        machine_type = st.sidebar.selectbox('Machine_Type', ['Furnace', 'Boiler', 'Heat_Exchanger'])

        df_one = pd.DataFrame({
        'Machine_Type': [machine_type],
        'Temperature_C': [slider_temp],
        'Vibration_mms': [slider_vibr],
        'Operational_Hours': [slider_op_hours],
        'Installation_Year': installation_year,
        'Sound_dB': [slider_sound],
        'Oil_Level_pct': [70.0],
        'Coolant_Level_pct': [70.0],
        'Power_Consumption_kW': [350.0],
        'Heat_Index': [600.0],
        'Last_Maintenance_Days_Ago': [190],
        'Maintenance_History_Count': [13],
        'Failure_History_Count': [6],

        })

        tree_image_path = "/Users/alexvelasco/Desktop/visualtree.png"
        if "prediction_done" not in st.session_state:
            st.session_state.prediction_done = False
        if st.button("Predict"):

            if slider_temp > 115 or slider_temp < 5:
                st.error("⚠️ Critical Temperature! Machine might fail immediately.")
            elif slider_vibr > 29:
                st.error("⚠️ High Vibration! Machine might fail immediately.")
            elif slider_sound > 110:
                st.error("🚨 High Sound! Machine might fail immediately.")
            else:

                prediction = loaded_model.predict(df_one)[0]
                if prediction:
                    st.error("⚠️ Your machine will fail in the next 7 days.")
                else:
                    st.success("✅ Your machine does not need maintenance yet.")
            st.session_state.prediction_done = True

        if st.session_state.prediction_done:
            st.subheader("How the model made the prediction?")
            if st.button("Click to see"):
                st.write("The model used a XGBoost Classifier trained on historical sensor data to predict machine failures. It considers various factors such as temperature, vibration, operational hours, and sound levels to assess the likelihood of failure within the next 7 days.")
                tree_image = Image.open(tree_image_path)
                st.image(tree_image, caption="XGBoost Decision Tree", use_container_width=True)

    elif task_type.startswith("Regression"):
        st.subheader("Remaining Useful Life Days Prediction")

        # --- Regression Inputs ---
        slider_temp = st.sidebar.slider('Temperature_C', 3.0, 122.0, 25.0)
        slider_vibr = st.sidebar.slider('Vibration_mms', 0.1, 32.0, 1.0)
        slider_op_hours = st.sidebar.slider('Operational_Hours', 0, 100000, 50)
        slider_sound = st.sidebar.slider('Sound_dB', 10.0, 120.0, 50.0)
        installation_year = st.sidebar.number_input('Installation_Year', 2000, 2025, 2010)
        machine_type = st.sidebar.selectbox('Machine_Type', ['Furnace', 'Boiler', 'Heat_Exchanger'])

        df_one = pd.DataFrame({
            'Machine_Type': [machine_type],
            'Temperature_C': [slider_temp],
            'Vibration_mms': [slider_vibr],
            'Operational_Hours': [slider_op_hours],
            'Installation_Year': [installation_year],
            'Sound_dB': [slider_sound],
            'Oil_Level_pct': [70.0],
            'Coolant_Level_pct': [70.0],
            'Power_Consumption_kW': [350.0],
            'Heat_Index': [600.0],
            'Last_Maintenance_Days_Ago': [190],
            'Maintenance_History_Count': [13],
            'Failure_History_Count': [6],
        })

        if st.button("Predict Regression"):
            rul_prediction = loaded_reg_model.predict(df_one)[0]
            st.success(f"Estimated Remaining Useful Life: {rul_prediction:.1f} days")
            max_life = 1092
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot([0, rul_prediction], [1, 1], color='green', linewidth=3)
            ax.scatter([rul_prediction], [1], color='red', s=100)
            ax.set_yticks([])
            ax.set_xlim(0, max_life)
            ax.set_title("Time to Failure")
            ax.set_xlabel("Days Remaining")

            st.pyplot(fig)

            if rul_prediction > 150:
                st.success("🟢 Machine is in good condition.")
            elif rul_prediction > 50:
                st.warning("🟡 Maintenance should be planned soon.")
            else:
                st.error("🔴 Immediate maintenance required!")


elif menu == "Try your own data":
    st.header("Upload Your Data Predictions")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])


# Sidebar


# Load data
#def load_data():

    #df = pd.read_csv('raw_data/factory_sensor_simulator_2040.csv')

    #return df

#data = load_data()

#st.write(df.head())

#st.subheader("correlation")
#df[target_col] = df[target_col].astype(int)
#numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
#correlation = df[numerical_cols].corr()
#fig, ax = plt.subplots(figsize=(14, 12))
#sns.heatmap(correlation, annot=True, ax=ax)
#st.pyplot(fig)
