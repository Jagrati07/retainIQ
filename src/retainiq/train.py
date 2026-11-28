from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from retainiq.features import build_preprocessor

def build_logistic_pipeline()-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', LogisticRegression(max_iter=1000))])
    return pipeline