from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from retainiq.features import build_preprocessor
from imblearn.pipeline import Pipeline as ImbPipeline 
from imblearn.over_sampling import SMOTE 

def build_logistic_pipeline()-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', LogisticRegression(max_iter=1000,))])
    return pipeline
def build_class_weight_pipeline() -> Pipeline:
    pipeline = Pipeline(steps=[('preprocessing', build_preprocessor()),('model', LogisticRegression(max_iter=1000,class_weight="balanced"))])
    return pipeline
def build_smote_pipeline() -> ImbPipeline:
    pipeline = ImbPipeline(steps=[('features', build_preprocessor().named_steps['features']),('preprocess', build_preprocessor().named_steps['preprocess']),('smote', SMOTE(random_state=42)),('model', LogisticRegression(max_iter=1000))])
    return pipeline
