import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
ENGINEERED_NUMERIC = ["is_new_customer", "support_service_count", "service_count"] 
ENGINEERED_CATEGORICAL = ["tenure_group"]

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df_features = df.copy()
    df_features['tenure_group']=pd.cut(df_features['tenure'],bins=[-1,12,24,48,float("inf")],labels=["New", "Early", "Established", "Loyal"])
    df_features["is_new_customer"] = (df_features["tenure"] <= 12).astype(int)
    support_columns=["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport"]
    df_features['support_service_count']=(df_features[support_columns]=='Yes').sum(axis=1)
    df_features["service_count"] = ((df_features["PhoneService"] == "Yes").astype(int)
        + (df_features["InternetService"] != "No").astype(int)
        + (df_features["OnlineSecurity"] == "Yes").astype(int)
        + (df_features["OnlineBackup"] == "Yes").astype(int)
        + (df_features["DeviceProtection"] == "Yes").astype(int)
        + (df_features["TechSupport"] == "Yes").astype(int)
        + (df_features["StreamingTV"] == "Yes").astype(int)
        + (df_features["StreamingMovies"] == "Yes").astype(int))
    return df_features
def _engineered_feature_names(transformer, input_features):
    return list(input_features) + ENGINEERED_CATEGORICAL + ENGINEERED_NUMERIC
def build_preprocessor(numeric_features=None, categorical_features=None)  -> Pipeline:
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES + ENGINEERED_NUMERIC
    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
    feature_engineer = FunctionTransformer(add_engineered_features,feature_names_out=_engineered_feature_names)
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore",drop="if_binary")
    column_transformer = ColumnTransformer(transformers=[("num", scaler, numeric_features),("cat", encoder, categorical_features),])
    preprocessor = Pipeline(steps=[("features", feature_engineer),("preprocess", column_transformer)])
    return preprocessor
