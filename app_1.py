import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import pickle
from PIL import Image

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from utils import preprocess_classification, cleaning_data, anomaly_classification_models
from utils_any_file_1 import (
    predict_regression_models_any_file,
    cleaning_data_basic
)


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
    st.markdown(
        """
        <style>
        body {
            background: linear-gradient(to right, #e0f7fa, #ffffff);
        }
        .stApp {
            background-color: rgba(255, 255, 255, 0.9);
            padding: 20px;
            border-radius: 15px;
        }
        .stHeader {
            font-size: 2.2em;
            color: #00796b;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    st.markdown('<h1 class="stHeader">Data Visualization</h1>', unsafe_allow_html=True)

    #File upload
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        st.subheader("Raw Data")
        st.dataframe(data.head())

        def cleaning_data(df):
            df = data
            machines_to_keep = ['Furnace', 'Boiler', 'Heat_Exchanger']
            df = df[df['Machine_Type'].isin(machines_to_keep)]
            df_clean = df.drop(columns=[
                'Laser_Intensity', 'Hydraulic_Pressure_bar', 'Coolant_Flow_L_min',
                'AI_Override_Events', 'AI_Supervision', 'Error_Codes_Last_30_Days'
            ])
            df_clean = df_clean[df_clean['Vibration_mms'] > 0]
            df_clean = df_clean[df_clean['Power_Consumption_kW'] > 0]
            df_clean['Installation_Year'] = df_clean['Installation_Year'] - 15
            return df_clean

        if st.button('Clean Data'):
            df = cleaning_data(data)
            st.subheader("Cleaned Data")
            st.dataframe(df.head())
            st.subheader("Summary Statistics")
            st.write(df.describe())
            st.divider()

            # Target Distribution - Classification
            st.subheader("Target Distribution - Classification")
            target_col = 'Failure_Within_7_Days'
            target_counts = df[target_col].value_counts()
            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(6, 4))
                target_counts.plot(kind='bar', ax=ax, color='#42a5f5')
                ax.set_title('Counts of Failures')
                ax.set_xlabel('Failure Within 7 Days')
                ax.set_ylabel('Count')
                st.pyplot(fig)
            with col2:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', colors=['#42a5f5', '#90caf9'])
                ax.set_title('Proportion of Failures')
                st.pyplot(fig)
            st.markdown("""
            **Commentary:**
            - Most machines do not fail within 7 days.
            """)

            st.divider()

            # Target Distribution - Regression
            st.subheader("Target Distribution - Regression")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.histplot(df['Remaining_Useful_Life_days'], bins=30, kde=True, ax=ax, color='#42a5f5')
            ax.set_title('Distribution of Remaining Useful Life (days)')
            ax.set_xlabel('Remaining Useful Life (days)')
            ax.set_ylabel('Frequency')
            st.pyplot(fig)
            st.markdown("""
            **Commentary:**
            - Histogram shows distribution of Remaining Useful Life across all machines.
            """)

            st.divider()

            # Saved images
            machine_img = Image.open("machine type.png")
            feature_img = Image.open("feature importance.png")
            models_img = Image.open("Models comparison.png")

            st.subheader("Machine Type Distribution & Failure Rate")
            st.image(machine_img, use_container_width=True)
            st.markdown("""
                **Commentary:**
                - Furnaces fail more frequently relative to their total count.
                - Heat Exchangers have fewer failures, likely due to maintenance schedules.
            """)
            st.divider()

            st.title("Top 5 Important Features")
            top_features = [
                "Operational_Hours",
                "Failure_History_Count",
                "Maintenance_History_Count",
                "Oil_Level_pct",
                "Temperature_C"
            ]
            st.write("These are the most important features for predicting machine failure:")
            for feature in top_features:
                st.write(f"- {feature}")
            st.divider()

            st.subheader("Model Comparison (Precision, Recall, F1-score)")
            st.image(models_img, width=1300)
            st.markdown("""
                **Commentary:**
                - XGB model achieves the best recall for predicting failures within 7 days, both for True and False cases.
            """)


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
                st.error(":warning: Critical Temperature! Machine might fail immediately.")
            elif slider_vibr > 29:
                st.error(":warning: High Vibration! Machine might fail immediately.")
            elif slider_sound > 110:
                st.error(":siren: High Sound! Machine might fail immediately.")
            else:
                prediction = loaded_model.predict(df_one)[0]
                if prediction:
                    st.error(":warning: Your machine will fail in the next 7 days.")
                else:
                    st.success(":white_tick: Your machine does not need maintenance yet.")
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


elif menu == "Try your own data":
    st.header("Upload Your Data Predictions")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("Raw Data Preview")
        st.dataframe(df.head())
        df = cleaning_data_basic(df)

        task_type = st.radio("Select Task", ["Classification", "Regression"])

        if task_type == "Regression":
            st.subheader("Regression Setup")

            # Choose target
            target_col = st.selectbox(
                "Select Target Column (y)",
                options=df.columns,
                index=df.columns.get_loc("Remaining_Useful_Life_days")
                    if "Remaining_Useful_Life_days" in df.columns else 0
            )

            X = df.drop(columns=[target_col])
            y = df[target_col]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            # Define model
            model = GradientBoostingRegressor(n_estimators=200, random_state=42)

            if st.button("Train Model"):
                # Use pipeline from utils_any_file_1
                y_pred, pipe = predict_regression_models_any_file(model, X_train, X_test, y_train, df)

                st.success("Gradient Boosting model trained successfully!")
                st.write("Prediction:")
                st.dataframe(y_pred[:5], width=300, height=200)
                r2 = r2_score(y_test, y_pred)
                st.write(f"R² Score: {r2:.2f}")
