import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import preprocess_classification, cleaning_data, anomaly_classification_models, drop_possible_datetime_columns, add_bg_from_local, image_to_base64
from utils_any_file import anomaly_classification_models_any_file
from utils_any_file_1 import predict_regression_models_any_file
from sklearn.ensemble import RandomForestClassifier
import pickle
from PIL import Image
from sklearn.metrics import r2_score, mean_squared_error, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from xgboost import XGBClassifier, XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor
import shap
import base64
import plotly.express as px

# Set page config
st.set_page_config(
    page_icon="maintAIningicon.png",
    layout="centered",
    initial_sidebar_state="collapsed"

)
#add_bg_from_local('/Users/alexvelasco/Desktop/honeycomb.jpg')

st.markdown(
    """
    <style>
    /* Import futuristic font from Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700&display=swap');

    <style>
    /* Apply futuristic font only to content */
    .stApp, h1, h2, h3, h4, h5, h6, p, label, .stMarkdown {
        font-family: 'Orbitron', sans-serif !important;
        font-weight: bold !important;
    }

    /* Exclude sidebar toggle & built-in UI from font override */
    .css-1d391kg { font-family: initial !important; }  /* sidebar arrow */
    .css-1avcm0n { font-family: initial !important; }  /* hamburger menu */
    </style>
    """,
    unsafe_allow_html=True
)
st.markdown(
    """
    <style>
    /* Apply futuristic font only to content */
    .stApp, h1, h2, h3, h4, h5, h6, p, label, .stMarkdown {
        font-family: 'Orbitron', sans-serif !important;
        font-weight: bold !important;
    }

    /* Exclude sidebar toggle & built-in UI from font override */
    .css-1d391kg { font-family: initial !important; }  /* sidebar arrow */
    .css-1avcm0n { font-family: initial !important; }  /* hamburger menu */

    .metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    text-align: center;
    margin: 0.5rem 0;
}
    .warning-card {
        background: linear-gradient(135deg, #ff7b7b 0%, #ff416c 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;

    }
    .success-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
        </style>
        """,
        unsafe_allow_html=True
    )
#st.markdown("""
            #<h1 style='text-align: center;'>🏭 MaintAIn 4.0</h1>
            #""",
            #unsafe_allow_html=True
            #)

import base64
import streamlit as st

video_path = "maintAIn.mp4"
with open(video_path, "rb") as f:
    video_bytes = f.read()

video_b64 = base64.b64encode(video_bytes).decode()

st.markdown(f"""
<style>
    /* Hide horizontal scrollbar */
    .stApp {{
    padding-top: 0px;  /* default is usually ~2rem */
    overflow-x: hidden;
}}
    .stApp {{
        overflow-x: hidden;
    }}
    .stApp {{
        overflow-y: hidden;
    }}
    /* Center video and make responsive */
    .title-video-container {{
        display: flex;
        justify-content: center;
        overflow: hidden;  /* hides any overflow */
        margin: 20px;
    }}
    .title-video-container video {{
        max-width: 100%;
        height: auto;
        border: none;
        outline: none;
        display: block;
    }}
</style>

<div class="title-video-container">
    <video autoplay loop muted playsinline>
        <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
    </video>
</div>
""", unsafe_allow_html=True)
st.write("")
st.write("")
st.write("")

def load_demo_data(n_samples=1000):
    """Generate realistic demo data for the anomaly detection system"""
    df = pd.read_csv('raw_data/factory_machine_anomaly_no_observations.csv')
    st.markdown('✅ Loaded demo data')
    return df

loaded_model = pickle.load(open('save_best_model.sav', 'rb'))
loaded_reg_model = pickle.load(open('save_best_regression_model.sav', 'rb'))

#st.sidebar.header("Control Panel")
menu = st.sidebar.radio("Select Page", ["📊 Data Visualization", "🔮 Get Predictions", "📁 Try Your Own Data", "🔍 About Us"])

if 'demo_data' not in st.session_state:
    st.session_state.demo_data = load_demo_data()

if menu == "📊 Data Visualization":

    st.markdown("## 📈 System Overview Dashboard")

    # Use demo data for dashboard
    df = st.session_state.demo_data
    df_clean = cleaning_data(df)

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)

    total_machines = len(df_clean)
    critical_machines = len(df_clean[df_clean['Failure_Within_7_Days'] == 1])
    average_temperature = df_clean['Temperature_C'].mean().round(2)
    average_remaining_life = df_clean['Remaining_Useful_Life_days'].mean()

    with col1:
        st.markdown(f"""
                    <div class="metric-card">
                        <h6>🏭 Total Machines</h6>
                        <h4>{total_machines}</h4>
                    </div>
                    """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="warning-card">
            <h6>⚠️ Machines at Risk</h6>
            <h4>{critical_machines}</h4>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h6>🌡️ Average Temperature</h6>
            <h4>{average_temperature}°C</h4>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="success-card">
            <h6>⏱️ Average Remaining   Life Days</h6>
            <h4>{average_remaining_life:.0f} days</h4>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("🏭 Machine Type Analysis")
    machine_failure_rate = df_clean.groupby('Machine_Type')['Failure_Within_7_Days'].agg(['count', 'sum']).reset_index()
    machine_failure_rate['failure_rate'] = (machine_failure_rate['sum'] / machine_failure_rate['count']) * 100

    fig = px.bar(
        machine_failure_rate,
        x='Machine_Type',
        y='failure_rate',
        title="Failure Rate by Machine Type (%)",
        color='failure_rate',
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Machine Status  Classification")
        status_counts = df_clean['Failure_Within_7_Days'].value_counts()
        fig = px.pie(
            values=status_counts.values,
            names=['Healthy', 'At Risk'],
            color_discrete_sequence=["#139C35", "#D21F1F"]
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📉​ Target Distribution  Regression")
        st.write("")
        st.write("")
        st.write("")
        st.write("")
        fig, ax = plt.subplots(figsize=(8, 7))
        sns.histplot(df_clean['Remaining_Useful_Life_days'], bins=30, kde=True, ax=ax, color='#42A5F5')
        ax.set_title('Distribution of Remaining Useful Life (days)')
        ax.set_xlabel('Remaining Useful Life (days)')
        ax.set_ylabel('Frequency')
        st.pyplot(fig)





# Centered image with smaller width


    st.markdown(
        """
        <style>
        body {
            background: linear-gradient(to right, #E0F7FA, #FFFFFF);
        }
        .stApp {
            background-color: rgba(255, 255, 255, 0.9);
            padding: 20px;
            border-radius: 15px;
        }
        .stHeader {
            font-size: 2.2em;
            color: #00796B;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    #File upload
    st.subheader("Data Visualization")
    #uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    #if uploaded_file:
    data = pd.read_csv('raw_data/factory_machine_anomaly_no_observations.csv')
    #st.subheader("Raw Data")
    #st.dataframe(data.head())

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
        st.write("Number of Features: 16")
        #st.write(df.columns)
        st.divider()

        st.subheader("🏭 Dive into Machine Type")

        machine_analysis = df.groupby('Machine_Type').agg({
            'Temperature_C': 'mean',
            'Vibration_mms': 'mean',
            'Operational_Hours': 'mean',
            'Failure_Within_7_Days': ['count', 'sum']
        }).round(2)

        machine_analysis.columns = ['Avg_Temp', 'Avg_Vibration', 'Avg_Op_Hours', 'Total_Count', 'Failure_Count']
        machine_analysis['Failure_Rate_%'] = (machine_analysis['Failure_Count'] / machine_analysis['Total_Count'] * 100).round(1)

        st.dataframe(machine_analysis, use_container_width=True)




        # Saved images
        machine_img = Image.open("machine type.png")
        feature_img = Image.open("feature importance.png")
        models_img = Image.open("Models comparison.png")

        st.divider()
        st.subheader("Top 5 Important Features")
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

        #st.subheader("Model Comparison (Precision, Recall, F1-score)")
        #st.image(models_img, width=1300)
        #st.markdown("""
            #**Commentary:**
            #- XGB model achieves the best recall for predicting failures within 7 days, both for True and False cases.
        #""")





elif menu == "🔮 Get Predictions":
    st.header("Machine Predictions")


    task_type = st.radio(
        "Select Task",
        ("Classification: Failure Within 7 Days",
         "Regression: Remaining Useful Life Days")
    )
    if task_type.startswith("Classification"):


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
        st.write("")
        st.write("")
        st.write("")

        st.markdown("""
        #### Choose How to Provide Machine Data:
        - Use the sliders in the sidebar to set the current sensor values manually.
        - Or upload a CSV file with one or more new observations for batch prediction.
        """)
        st.write("")
        st.write("")
        st.write("")
        # CSV Upload Section
        uploaded_new_file = st.file_uploader("Upload a CSV with new observations", type=["csv"], key="predict_upload")

        if uploaded_new_file:
            df_new = pd.read_csv(uploaded_new_file)
            df_new = drop_possible_datetime_columns(df_new)
            st.session_state.df_new = df_new
            st.write("Uploaded Data Preview:")
            st.dataframe(df_new.head())
        if "show_tree" not in st.session_state:
            st.session_state.show_tree = False
        if "prediction_done" not in st.session_state:
            st.session_state.prediction_done = False

        if st.button("Predict Classification"):
            if uploaded_new_file:

                predictions = loaded_model.predict(st.session_state.df_new)
                st.write("Predictions for Uploaded Data:")
                if predictions[0] == 1:
                    st.error("⚠️ Your machine will fail in the next 7 days.")
                else:
                    st.success("✅ Your machine does not need maintenance yet.")

            else:
                # Safety checks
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
            if "show_tree" not in st.session_state:
                st.session_state.show_tree = False

            st.session_state.prediction_done = True

        tree_image_path = "/Users/alexvelasco/Desktop/visualtree.png"
        st.write("")
        st.write("")
        st.write("")
        st.write("")
        st.write("")
        st.write("")
        st.write("")
        if st.session_state.prediction_done:
            st.subheader("How the model made the prediction?")

            if st.button("Click to see tree explanation"):
                st.session_state.show_tree = True

            if st.session_state.show_tree:
                st.write("The model used a XGBoost Classifier trained on historical sensor data to predict machine failures. It considers various factors such as temperature, vibration, operational hours, and sound levels to assess the likelihood of failure within the next 7 days.")

                with open(tree_image_path, "rb") as f:
                    data = f.read()
                b64 = base64.b64encode(data).decode()
                st.markdown(
    f"""
    <div style="
        position: relative;
        left: 0;
        width: 100vw;
        margin-left: calc(-50vw + 50%);
        text-align: center;
    ">
        <img src="data:image/png;base64,{b64}" style="width:90%; height:auto;">
    </div>
    """,
    unsafe_allow_html=True
)


    elif task_type.startswith("Regression"):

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
        st.write("")
        st.write("")
        st.write("")

        st.markdown("""
    #### Choose How to Provide Machine Data:
    - Use the sliders in the sidebar to set the current sensor values manually.
    - Or upload a CSV file with one or more new observations for batch prediction.
    """)
        st.write("")
        st.write("")
        st.write("")

        # CSV Upload Section
        uploaded_new_file = st.file_uploader("Upload a CSV with new observations", type=["csv"], key="predict_reg")
        if uploaded_new_file:
            df_new = pd.read_csv(uploaded_new_file)
            df_new = drop_possible_datetime_columns(df_new)
            st.session_state.df_new = df_new
            st.write("Uploaded Data Preview:")
            st.dataframe(df_new.head())

        if "prediction_done_reg" not in st.session_state:
            st.session_state.prediction_done_reg = False

        # --- Predict Button ---
        if st.button("Predict Regression"):
            if uploaded_new_file:
                # Predict on uploaded CSV
                predictions = loaded_reg_model.predict(st.session_state.df_new)
                st.write("Predictions for Uploaded Data:")
                for i, prediction in enumerate(predictions):
                    st.success(f"Observation {i+1}: Estimated Remaining Useful Life: {prediction:.1f} days")
            else:
                # Predict on single input
                rul_prediction = loaded_reg_model.predict(df_one)[0]
                st.success(f"Estimated Remaining Useful Life: {rul_prediction:.1f} days")

            st.session_state.prediction_done_reg = True



            # Upload CSV file for new observations
            #uploaded_file = st.file_uploader("Upload CSV with new observations", type=["csv"])

            #if uploaded_file is not None:
                # Read the uploaded file
                #df = pd.read_csv(uploaded_file)
                #st.write("Uploaded Data Preview:", df.head())

                #rul_prediction = loaded_reg_model.predict(df)
                #for i, prediction in enumerate(rul_prediction):
                        #st.success(f"Observation {i+1}: Estimated Remaining Useful Life: {prediction:.1f} days")
            ##else:
                #st.write("Upload a CSV to get predictions.")


elif menu == "📁 Try Your Own Data":
    st.header("Upload Your Data for Predictions")
    task_type = st.radio("Select Task", ["Classification", "Regression"])
    if task_type == "Classification":
        st.subheader("Classification Setup")

    # Initialize step
        if "step" not in st.session_state:
            st.session_state.step = 0

        uploaded_file = st.file_uploader("Upload Your Training Data", type=["csv"])
        if uploaded_file and "uploaded_df" not in st.session_state:
            st.session_state.uploaded_df = pd.read_csv(uploaded_file)


        if st.session_state.step >= 0 and uploaded_file:
            if st.button("Show Raw Data") and st.session_state.step == 0:
                st.session_state.step = 1


        if st.session_state.step >= 1:
            st.write("Dataset Preview:")
            st.dataframe(st.session_state.uploaded_df.head())
            st.write("DataFrame shape:")
            st.write(st.session_state.uploaded_df.shape)
            st.warning("Our model does not support datetime columns. They will be removed if present.")
            if st.button("Remove datetime columns") and st.session_state.step == 1:
                st.session_state.uploaded_df = drop_possible_datetime_columns(st.session_state.uploaded_df)
                st.session_state.step = 2


        if st.session_state.step >= 2:
            st.write("Dataset after dropping datetime columns (if any):")
            st.dataframe(st.session_state.uploaded_df.head())
            if st.session_state.step == 2:
                st.session_state.step = 3

        st.write("")
        st.write("")

        if st.session_state.step >= 3:
            st.write("Select the target column for prediction:")
            st.session_state.target_col = st.selectbox(
                "Select Target Column (y)",
                st.session_state.uploaded_df.columns
            )
            if st.session_state.target_col and st.session_state.step == 3:
                st.session_state.step = 4

            st.write("")
            st.write("")

            if st.session_state.step >= 4:
                if st.button("Train XGBoost Model"):
                    X = st.session_state.uploaded_df.drop(columns=[st.session_state.target_col])
                    y = st.session_state.uploaded_df[st.session_state.target_col]

                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                    pipe = anomaly_classification_models_any_file(
                        XGBClassifier(
                            max_depth=7,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_lambda=1,
                            reg_alpha=0,
                            scale_pos_weight=100,
                            random_state=42,
                            eval_metric='aucpr'
                        ),
                        df = st.session_state.uploaded_df
                    )

                    param_grid = {'model__learning_rate': [0.03, 0.04, 0.05], 'model__n_estimators': [325, 350, 375]}

                    grid = GridSearchCV(pipe, param_grid=param_grid, scoring='recall', cv=3, n_jobs=-1, verbose=1)

                    st.toast('Training started...')
                    with st.spinner('Training in progress...'):
                        grid.fit(X_train, y_train)
                    st.toast('Training completed!')


                    st.session_state.best_pipe_xgb = grid.best_estimator_
                    st.success("✅ XGBoost model trained successfully!")
                    y_pred = st.session_state.best_pipe_xgb.predict(X_test)
                    report = classification_report(y_test, y_pred, output_dict=True)



                    recall_false = report['False']['recall']
                    recall_true = report['True']['recall']

                    st.write("Recall for False class:", recall_false)
                    st.write("Recall for True class:", recall_true)

                st.write("")

                if st.button("Train Random Forest Model"):
                    X = st.session_state.uploaded_df.drop(columns=[st.session_state.target_col])
                    y = st.session_state.uploaded_df[st.session_state.target_col]

                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

                    pipe = anomaly_classification_models_any_file(
                        RandomForestClassifier(random_state=42),
                        df=st.session_state.uploaded_df
                    )

                    param_grid = {
                        'model__n_estimators': [200],
                        'model__max_depth': [10, None],
                        'model__min_samples_split': [2, 10],
                        'model__min_samples_leaf': [1, 4],
                        'model__class_weight': ['balanced', {False: 1, True: 5}]
                    }

                    grid_search = GridSearchCV(
                        estimator=pipe,
                        param_grid=param_grid,
                        scoring='recall',
                        cv=2,
                        n_jobs=-1,
                        verbose=1
                    )

                    st.toast('Training started...')
                    with st.spinner('Training in progress...' ):
                        grid_search.fit(X_train, y_train)
                    st.toast('Training completed!')

                    best_pipe_rf = grid_search.best_estimator_
                    print("Best parameters found: ", grid_search.best_params_)
                    y_pred = best_pipe_rf.predict(X_test)
                    report = classification_report(y_test, y_pred, output_dict=True)

                    st.success("✅ Random Forest model trained successfully!")

                    recall_false = report['False']['recall']
                    recall_true = report['True']['recall']

                    st.success("Recall for False class:", recall_false)
                    st.success("Recall for True class:", recall_true)

                    st.session_state.best_pipe_rf = best_pipe_rf
                    st.session_state.df_new = None
                st.write("")
                st.write("")
                st.write("")
                st.write("")
                st.write("")

                uploaded_new_file = st.file_uploader("Upload a CSV with new observations", type=["csv"], key="predict_upload")
                if uploaded_new_file:
                    df_new = pd.read_csv(uploaded_new_file)
                    df_new = drop_possible_datetime_columns(df_new)
                    st.session_state.df_new = df_new
                    st.write("Uploaded Data Preview:")
                    st.dataframe(df_new.head())

                # --- Predict button ---
                if st.button("Predict"):
                    if st.session_state.df_new is not None:
                        # Choose the trained model from session state
                        if "best_pipe_xgb" in st.session_state:
                            model_pipeline = st.session_state.best_pipe_xgb
                        elif "best_pipe_rf" in st.session_state:
                            model_pipeline = st.session_state.best_pipe_rf
                        else:
                            st.warning("⚠️ No model has been trained yet!")
                            model_pipeline = None

                        if model_pipeline is not None:
                            predictions = model_pipeline.predict(st.session_state.df_new)
                            st.write("Predictions:")
                            if predictions[0] == 0:
                                st.write("✅ Values indicate the machine is operating normally.")
                            else:
                                st.write("⚠️ Values indicate potential machine failure.")

                                model = model_pipeline.named_steps['model']
                                preprocessed_X = model_pipeline.named_steps['preprocessor'].transform(st.session_state.df_new)

                                # Create SHAP explainer
                                explainer = shap.TreeExplainer(model)
                                shap_values = explainer(preprocessed_X)  # returns a shap.Explanation object

                                # First observation
                                single_obs = shap_values[0]

                                # Flatten SHAP values
                                shap_values_1d = single_obs.values.flatten()

                                # Get feature names from SHAP if available
                                feature_names = single_obs.feature_names

                                # If SHAP feature names are None, fallback to preprocessor
                                if feature_names is None:
                                    preprocessor = model_pipeline.named_steps['preprocessor']
                                    try:
                                        feature_names = preprocessor.get_feature_names_out()
                                    except:
                                        # fallback: use input columns
                                        feature_names = st.session_state.df_new.columns.to_list()

                                # Ensure lengths match
                                min_len = min(len(feature_names), len(shap_values_1d))
                                feature_names = feature_names[:min_len]
                                shap_values_1d = shap_values_1d[:min_len]
                                clean_feature_names = [name.split('_', 5)[-1] for name in feature_names]
                                # Build DataFrame
                                shap_df = pd.DataFrame({
                                    'feature': clean_feature_names,
                                    'shap_value': shap_values_1d
                                }).sort_values(by='shap_value', key=np.abs, ascending=False)

                                st.write("Which features contributed most to this prediction:")
                                st.dataframe(shap_df)
                                st.header("SHAP values indicate:")

                                st.subheader("Positive → pushes prediction toward failure (True)")
                                st.subheader("Negative → pushes prediction toward normal (False)")
                                base = explainer.expected_value  # base margin
                                margin = base + shap_values.values.sum()  # total margin
                                prob = 1 / (1 + np.exp(-margin))


                                st.write("How much the most important feature influenced the prediction probability?:", prob)
                            ## SEND A MESSAGE TO PREFCET OR EMAIL WHEN PREDICTIONS == 1

    elif task_type == "Regression":
        st.subheader("Regression Setup")

        if "step_reg" not in st.session_state:
            st.session_state.step_reg = 0

        uploaded_file = st.file_uploader("Upload Your Training Data", type=["csv"], key="train_reg")
        if uploaded_file and "uploaded_df_reg" not in st.session_state:
            st.session_state.uploaded_df_reg = pd.read_csv(uploaded_file)

        # Step 1 – Show raw data
        if st.session_state.step_reg >= 0 and uploaded_file:
            if st.button("Show Raw Data") and st.session_state.step_reg == 0:
                st.session_state.step_reg = 1

        # Step 2 – Preview + remove datetime cols
        if st.session_state.step_reg >= 1:
            st.write("Dataset Preview:")
            st.dataframe(st.session_state.uploaded_df_reg.head())
            st.write("DataFrame shape:", st.session_state.uploaded_df_reg.shape)
            st.session_state.uploaded_df_reg = drop_possible_datetime_columns(st.session_state.uploaded_df_reg)
            st.session_state.step_reg = 2
        st.write("")
        st.write("")

        # Step 3 – Select target column
        if st.session_state.step_reg >= 2:
            st.write("Select the target column for prediction:")
            st.session_state.target_col_reg = st.selectbox(
                "Select Target Column (y)",
                st.session_state.uploaded_df_reg.columns
            )
            if st.session_state.target_col_reg and st.session_state.step_reg == 2:
                st.session_state.step_reg = 3

        # Step 4 – Train model
        if st.session_state.step_reg >= 3:
            if st.button("Train Gradient Boosting Model"):
                X = st.session_state.uploaded_df_reg.drop(columns=[st.session_state.target_col_reg])
                y = st.session_state.uploaded_df_reg[st.session_state.target_col_reg]

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                model = GradientBoostingRegressor(n_estimators=200, random_state=42)

                st.toast("Training started...")
                with st.spinner("Training in progress..."):
                    y_pred, pipe = predict_regression_models_any_file(
                        model, X_train, X_test, y_train, df=st.session_state.uploaded_df_reg
                    )
                st.toast("Training completed!")
                st.success("✅ Gradient Boosting model trained successfully!")
                # Save best pipeline to session
                st.session_state.best_pipe_reg = pipe

                # Show evaluation
                r2 = r2_score(y_test, y_pred)
                col1, col2, col3 = st.columns(3)
                col1.metric("R² Score", f"{r2:.2f}")
                st.progress(min(max(r2, 0), 1))
            st.write("")
            st.write("")
            st.write("")
            st.write("")
            st.write("")
        # Step 5 – Upload new observations and predict
            uploaded_new_file = st.file_uploader("Upload a CSV with new observations", type=["csv"], key="predict_reg")
            if uploaded_new_file:
                df_new = pd.read_csv(uploaded_new_file)
                df_new = drop_possible_datetime_columns(df_new)
                st.session_state.df_new_reg = df_new
                st.write("Uploaded Data Preview:")
                st.dataframe(df_new.head())

                if st.button("Predict Regression"):
                    if "best_pipe_reg" not in st.session_state:
                        st.error("⚠️ Train a model first before making predictions.")
                    elif "df_new_reg" not in st.session_state:
                        st.error("⚠️ Upload new data for prediction.")
                    else:
                        predictions = st.session_state.best_pipe_reg.predict(st.session_state.df_new_reg)
                        for i, pred in enumerate(predictions):
                            st.success(f"Estimated Remaining Useful Life: {pred:.1f} days")

elif menu == "🔍 About Us":


    st.markdown("<h2 style='text-align: center;'>Our Team</h2>", unsafe_allow_html=True)

    team = [
        {"name": "Alejandro Velasco", "github": "alexvvelasco"},
        {"name": "Grigoria Kakafika", "github": "grigoriakakafika"},
        {"name": "Apollon Yang", "github": "yangapollon"},
    ]

    cols = st.columns(len(team))  # one column per member

    for col, member in zip(cols, team):
        with col:
            # GitHub avatar
            st.image(f"https://github.com/{member['github']}.png", width=200)

            # Name with link
            st.markdown(
                f"<div style='text-align: center;'><a href='https://github.com/{member['github']}' target='_blank'>{member['name']}</a></div>",
                unsafe_allow_html=True
            )
