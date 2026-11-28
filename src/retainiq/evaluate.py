from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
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