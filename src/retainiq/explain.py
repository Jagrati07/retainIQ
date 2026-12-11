import numpy as np
import pandas as pd
import shap
def explain_customer(pipeline, row_df, top_k=5):
    preprocess = pipeline[:-1]
    model = pipeline[-1]
    X_transformed = preprocess.transform(row_df)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    feature_names = preprocess.get_feature_names_out()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)
    values = np.asarray(shap_values).reshape(-1)
    feature_values = X_transformed[0]
    explanation = pd.DataFrame({"feature": feature_names,"value": feature_values,"shap_value": values})
    explanation["direction"] = np.select([explanation["shap_value"] > 0,explanation["shap_value"] < 0],["Increases churn","Decreases churn"],default="No effect")
    explanation["size"] = np.abs(explanation["shap_value"])
    explanation = explanation.sort_values(by="size",ascending=False)
    return explanation[["feature", "value", "direction", "size"]].head(top_k)