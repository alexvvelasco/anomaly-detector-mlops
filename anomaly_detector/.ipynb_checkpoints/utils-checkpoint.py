import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
#from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_transformer, make_column_selector
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline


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
     





    