import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import preprocess_classification, cleaning_data, anomaly_classification_models, drop_possible_datetime_columns, add_bg_from_local, image_to_base64
from utils_any_file import anomaly_classification_models_any_file
from sklearn.ensemble import RandomForestClassifier
import pickle
from PIL import Image
from sklearn.metrics import r2_score, mean_squared_error, confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from xgboost import XGBClassifier, XGBRegressor
import shap
import base64

# Set page config
st.set_page_config(
    page_icon="maintAIningicon.png",
    layout="centered"
)
add_bg_from_local("/Users/alexvelasco/Desktop/backgroundimg.png")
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
    </style>
    """,
    unsafe_allow_html=True
)

loaded_model = pickle.load(open('save_best_model.sav', 'rb'))
loaded_reg_model = pickle.load(open('save_best_regression_model.sav', 'rb'))

st.sidebar.header("Control Panel")
menu = st.sidebar.radio("Select Page", ["Data Visualization", "Get Predictions", "Try your own data"])

if menu == "Data Visualization":
    logo_base64 = image_to_base64("maintAIningicon.png")



# Centered image with smaller width
    st.markdown(
        f"""
        <div style="
            background-color: white;
            border: 2px solid black;
            padding: 10px;
            width: 330px;
            margin-left: auto;
            margin-right: auto;
            text-align: center;
            border-radius: 5px;
        ">
            <h3 style='margin-bottom: 1px;'>MaintAIning 4.0</h3>
            <img src='data:image/png;base64,{logo_base64}' width='200'>
        </div>
        """,
        unsafe_allow_html=True
    )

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
                target_counts.plot(kind='bar', ax=ax, color='#42A5F5')
                ax.set_title('Counts of Failures')
                ax.set_xlabel('Failure Within 7 Days')
                ax.set_ylabel('Count')
                st.pyplot(fig)
            with col2:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', colors=['#42A5F5', '#90CAF9'])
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
            sns.histplot(df['Remaining_Useful_Life_days'], bins=30, kde=True, ax=ax, color='#42A5F5')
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
    st.header("Upload Your Data for Predictions")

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


    if st.session_state.step >= 3:
        st.write("Select the target column for prediction:")
        st.session_state.target_col = st.selectbox(
            "Select Target Column (y)",
            st.session_state.uploaded_df.columns
        )
        if st.session_state.target_col and st.session_state.step == 3:
            st.session_state.step = 4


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

                st.write("Recall for False class:", recall_false)
                st.write("Recall for True class:", recall_true)

                st.session_state.best_pipe_rf = best_pipe_rf
                st.session_state.df_new = None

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


#uploaded_new_file = st.file_uploader("Upload a CSV with new observations", type=["csv"], key="predict_upload")
#if uploaded_new_file:
   #df_new = pd.read_csv(uploaded_new_file)
    #df_new = drop_possible_datetime_columns(df_new)
    #st.session_state.df_new = df_new
    #st.write("Uploaded Data Preview:")
    #st.dataframe(df_new.head())

#if st.button("Predict"):
    #if st.session_state.df_new is not None:
        #if "best_pipe_xgb" in st.session_state:
            #predictions = st.session_state.best_pipe_xgb.predict(st.session_state.df_new)
        #elif "best_pipe_rf" in st.session_state:
            #predictions = st.session_state.best_pipe_rf.predict(st.session_state.df_new)
        #if predictions is not None:
            #st.write("Predictions:")
            #st.write(predictions)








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
