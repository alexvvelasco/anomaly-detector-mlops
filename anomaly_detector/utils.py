import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_transformer, make_column_selector
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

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






def preprocess_classification(X, y):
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
    classification_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("balancing",SMOTE())])

    return classification_pipeline


def regression(X,y):
    models = [LinearRegression(), Lasso(), Ridge(), XGBRegressor(), SVR(), GradientBoostingRegressor()]
    model_names = ['LinearRegression', 'Lasso', 'Ridge', 'XGBRegressor', 'SVR','GradientBoostingRegressor']
    def anomaly_regression_models(regression_model):
        piped_regressor = make_pipeline(pipeline_preprocessor, regression_model)
        return piped_regressor
    different_test_scores = []
    all_predictions = {}

    for model_name, model in zip(model_names, models):
    
        pipe_regression = anomaly_regression_models(model)
        pipe_regression.fit(X_train, y_train)
        different_test_scores.append(pipe_regression.score(X_test, y_test))
    
        y_pred = pipe_regression.predict(X_test)
        all_predictions[model_name] = y_pred
        comparing_models = pd.DataFrame(list(zip(model_names, different_test_scores)),
                                                columns =['model_name', 'R-squared metric'])
        print(comparing_models)



def regression(X, y, pipeline_preprocessor):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = [LinearRegression(), Lasso(), Ridge(), XGBRegressor(), SVR(), GradientBoostingRegressor()]
    model_names = ['LinearRegression', 'Lasso', 'Ridge', 'XGBRegressor', 'SVR', 'GradientBoostingRegressor']

    different_test_scores = []
    all_predictions = {}

    def anomaly_regression_models(regression_model):
        piped_regressor = make_pipeline(pipeline_preprocessor, regression_model)
        return piped_regressor

    for model_name, model in zip(model_names, models):
        pipe_regression = anomaly_regression_models(model)
        pipe_regression.fit(X_train, y_train)

        score = pipe_regression.score(X_test, y_test)
        different_test_scores.append(score)

        y_pred = pipe_regression.predict(X_test)
        all_predictions[model_name] = y_pred

    comparing_models = pd.DataFrame(list(zip(model_names, different_test_scores)),
                                    columns=['model_name', 'R-squared metric'])
    print(comparing_models)

    return comparing_models, all_predictions
    