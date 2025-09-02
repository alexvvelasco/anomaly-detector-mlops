import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import base64
import streamlit as st
from PIL import Image
import io


def import_data(path):
    """
    Args = Path
    Returns a DataFrame
    """
    df = pd.read_csv(path)
    return df


def cleaning_data(df):
    """
    input raw df
    Returns DataFrame cleaned
    """
    machines_to_keep = ['Furnace', 'Boiler', 'Heat_Exchanger']
    df = df[df['Machine_Type'].isin(machines_to_keep)]
    df_clean = df.drop(columns=['Laser_Intensity', 'Hydraulic_Pressure_bar', 'Coolant_Flow_L_min', 'AI_Override_Events', 'AI_Supervision', 'Error_Codes_Last_30_Days'])
    df_clean = df_clean[df_clean['Vibration_mms'] > 0]
    df_clean = df_clean[df_clean['Power_Consumption_kW'] > 0]
    df_clean['Installation_Year'] = df_clean['Installation_Year'] - 15
    return df_clean


def preprocess_regression(X, y):
    features_min_max = ['Temperature_C', 'Vibration_mms', 'Sound_dB', 'Oil_Level_pct', 'Coolant_Level_pct', 'Power_Consumption_kW', 'Heat_Index' ]
    features_standard = ['Installation_Year', 'Operational_Hours', 'Last_Maintenance_Days_Ago', 'Maintenance_History_Count', 'Failure_History_Count']
    scalers = ColumnTransformer([
                    ("min_max", MinMaxScaler(), features_min_max),
                    ('standard', StandardScaler(), features_standard)
])
    num_transformer = make_pipeline(
    scalers
)
    cat_transformer = make_pipeline(
    OneHotEncoder()
)
    preprocessor = ColumnTransformer([
                        ('num_transformer', num_transformer, make_column_selector(dtype_include='number')),
                        ('cat_transformer', cat_transformer, make_column_selector(dtype_include='object'))
                    ])
    pipeline_preprocessor = Pipeline(steps=[
    ('preprocessor', preprocessor)
])

    return pipeline_preprocessor






def preprocess_classification():
    features_min_max = ['Temperature_C', 'Vibration_mms', 'Sound_dB', 'Oil_Level_pct', 'Coolant_Level_pct', 'Power_Consumption_kW', 'Heat_Index' ]
    features_standard = ['Installation_Year', 'Operational_Hours', 'Last_Maintenance_Days_Ago', 'Maintenance_History_Count', 'Failure_History_Count']
    scalers = ColumnTransformer([
                    ("min_max", MinMaxScaler(), features_min_max),
                    ('standard', StandardScaler(), features_standard)
])
    num_transformer = Pipeline([
    ("scalers" ,scalers)]
)
    cat_transformer = Pipeline([
    ("encoder",OneHotEncoder())]
)
    preprocessor = ColumnTransformer([
                        ('num_transformer', num_transformer, make_column_selector(dtype_include='number')),
                        ('cat_transformer', cat_transformer, make_column_selector(dtype_include='object'))
                    ])

    return preprocessor

def anomaly_classification_models(classification_model, use_smote=True):
    steps = [('preprocessor', preprocess_classification())]
    if use_smote:
        steps.append(('smote', SMOTE(random_state=42)))
    steps.append(('model', classification_model))
    return Pipeline(steps=steps)


def predict_classification_models(classification_model, X_train, X_test, y_train):
     pipe_classification = anomaly_classification_models(classification_model)
     pipe_classification.fit(X_train, y_train)
     y_pred = pipe_classification.predict(X_test)
     return y_pred, pipe_classification


# def regression(X_train, X_test, y_train, y_test, pipeline_preprocessor):

#     models = [LinearRegression(), Lasso(), Ridge(), XGBRegressor(), SVR(), GradientBoostingRegressor()]
#     model_names = ['LinearRegression', 'Lasso', 'Ridge', 'XGBRegressor', 'SVR', 'GradientBoostingRegressor']

#     different_test_scores = []
#     all_predictions = {}

#     def anomaly_regression_models(regression_model):
#         piped_regressor = make_pipeline(pipeline_preprocessor, regression_model)
#         return piped_regressor

#     for model_name, model in zip(model_names, models):
#         pipe_regression = anomaly_regression_models(model)
#         pipe_regression.fit(X_train, y_train)

#         score = pipe_regression.score(X_test, y_test)
#         different_test_scores.append(score)

#         y_pred = pipe_regression.predict(X_test)
#         all_predictions[model_name] = y_pred

#     comparing_models = pd.DataFrame(list(zip(model_names, different_test_scores)),
#                                     columns=['model_name', 'R-squared metric'])
#     print(comparing_models)

#     return comparing_models, all_predictions

def score_regression_model(X_train, X_test, y_train, y_test, pipeline_preprocessor, regression_model):
    pipe_regression = make_pipeline(pipeline_preprocessor, regression_model)
    pipe_regression.fit(X_train, y_train)
    score = pipe_regression.score(X_test, y_test)
    print(f"{regression_model.__class__.__name__} R² score: {score:.4f}")

    return score

def predict_regression_model(X_train, X_test, y_train, y_test, pipeline_preprocessor, regression_model):
    pipe_regression = make_pipeline(pipeline_preprocessor, regression_model)
    pipe_regression.fit(X_train, y_train)
    y_pred = pipe_regression.predict(X_test)

    return y_pred

def drop_possible_datetime_columns(df):
    datetime_cols = []
    for col in df.columns:
        if df[col].dtype == object:
            try:
                pd.to_datetime(df[col])
                datetime_cols.append(col)
            except (ValueError, TypeError):
                continue
        if datetime_cols:
            df = df.drop(columns=datetime_cols)
        return df


def add_bg_from_local(image_file):
    with open(image_file, "rb") as img_file:
        encoded_img = base64.b64encode(img_file.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded_img}");
            background-size: cover;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
def image_to_base64(img_path):
    img = Image.open(img_path)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()
