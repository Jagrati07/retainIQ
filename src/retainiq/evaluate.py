import numpy as np
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate

def evaluate_model(model,X_test,y_test,name='model',threshold=0.5):
    y_probab=model.predict_proba(X_test)
    churn_probability=y_probab[:,1]
    predictions = (churn_probability >= threshold).astype(int)
    accuracy=accuracy_score(y_test, predictions)
    precision=precision_score(y_test, predictions,zero_division=0)
    recall=recall_score(y_test, predictions,zero_division=0)
    f1=f1_score(y_test, predictions,zero_division=0)
    roc_auc=roc_auc_score(y_test, churn_probability)
    results = {"model": name,"accuracy": accuracy,"precision": precision,'recall': recall,'f1':f1,'roc_auc':roc_auc}
    return results
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
print(cv)
print(type(cv))
def cross_validate_model(model, X_train, y_train, name="model"):
    scoring = {"roc_auc": "roc_auc","recall": "recall","accuracy": "accuracy",'precision':'precision','f1':'f1'}
    scores = cross_validate(model,X_train,y_train,cv=cv,scoring=scoring,return_train_score=True,n_jobs=-1)
    results = {"model": name, "roc_auc_mean": scores["test_roc_auc"].mean(),"roc_auc_std": scores["test_roc_auc"].std(),"recall_mean": scores["test_recall"].mean(),"recall_std": scores["test_recall"].std(),"precision_mean": scores["test_precision"].mean(),"precision_std": scores["test_precision"].std(),"f1_mean": scores["test_f1"].mean(),"f1_std": scores["test_f1"].std(),"accuracy_mean": scores["test_accuracy"].mean(),"accuracy_std": scores["test_accuracy"].std()}
    return results