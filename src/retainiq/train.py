from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from retainiq.features import build_preprocessor
from imblearn.pipeline import Pipeline as ImbPipeline 
from imblearn.over_sampling import SMOTE 
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
 
def build_logistic_pipeline()-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', LogisticRegression(max_iter=1000,))])
    return pipeline
def build_class_weight_pipeline() -> Pipeline:
    pipeline = Pipeline(steps=[('preprocessing', build_preprocessor()),('model', LogisticRegression(max_iter=1000,class_weight="balanced"))])
    return pipeline
def build_smote_pipeline() -> ImbPipeline:
    pipeline = ImbPipeline(steps=[('features', build_preprocessor().named_steps['features']),('preprocess', build_preprocessor().named_steps['preprocess']),('smote', SMOTE(random_state=42)),('model', LogisticRegression(max_iter=1000))])
    return pipeline

def build_decision_tree_pipeline()-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', DecisionTreeClassifier(max_depth=None,random_state=42))])
    return pipeline
def build_limited_decision_tree_pipeline()-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', DecisionTreeClassifier(max_depth=5,min_samples_leaf=10,random_state=42))])
    return pipeline
def build_random_forest_pipeline()-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1))])
    return pipeline
def build_balanced_random_forest_pipeline()-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1,class_weight="balanced"))])
    return pipeline
def build_xgboost_pipeline(scale_pos_weight: float)-> Pipeline:
    pipeline=Pipeline(steps=[('preprocessing',build_preprocessor()),('model', XGBClassifier(n_estimators=300,random_state=42,n_jobs=-1,learning_rate=0.05,max_depth=4,subsample=0.8,colsample_bytree=0.8,scale_pos_weight=scale_pos_weight))])
    return pipeline