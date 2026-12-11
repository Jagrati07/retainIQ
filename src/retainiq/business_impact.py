#\Expected Saving=(actual churn label*success rate offer*annual customer value)-cost offer
import numpy as np
import pandas as pd 
VALUE_HORIZON_MONTHS = 12
DEFAULT_SUCCESS_RATE = 0.30
def calculate_savings(y_true,risk_scores,customer_value,success_rate,offer_cost,share_contacted):
    y_true = np.asarray(y_true)
    risk_scores = np.asarray(risk_scores, dtype=float)
    customer_value = np.asarray(customer_value, dtype=float)
    offer_cost = np.asarray(offer_cost, dtype=float)
    n = len(y_true)
    if offer_cost.ndim == 0:
        offer_cost=np.full(n, offer_cost)
    else:
        offer_cost = offer_cost.reshape(-1)
    if len(offer_cost) != n:
        raise ValueError("Offer cost must match the number of customers")
    if success_rate < 0 or success_rate > 1:
        raise ValueError("Success rate must be between 0 and 1")
    if len(risk_scores) != n or len(customer_value) != n:
        raise ValueError("All customer arrays must have the same length")
    if share_contacted < 0 or share_contacted > 1:
        raise ValueError("Share contacted must be between 0 and 1")
    order = np.argsort(risk_scores)[::-1]
    k=int(np.ceil(n*share_contacted))
    selected=order[:k]
    y_selected = y_true[selected]
    value_selected=customer_value[selected]
    cost_selected=offer_cost[selected]
    savings= (y_selected * success_rate * value_selected) - cost_selected
    total_saving=np.sum(savings)
    return total_saving
def calculate_savings_curve(y_true, risk_scores, customer_value,success_rate, offer_cost):
    y_true = np.asarray(y_true)
    risk_scores = np.asarray(risk_scores, dtype=float)
    customer_value = np.asarray(customer_value, dtype=float)
    offer_cost = np.asarray(offer_cost, dtype=float)
    n = len(y_true)
    if n == 0:
        raise ValueError("At least one customer is required")
    if offer_cost.ndim == 0:
        offer_cost=np.full(n, offer_cost)
    else:
        offer_cost = offer_cost.reshape(-1)
    if len(offer_cost) != n:
        raise ValueError("Offer cost must match the number of customers")
    if success_rate < 0 or success_rate > 1:
        raise ValueError("Success rate must be between 0 and 1")
    if len(risk_scores) != n or len(customer_value) != n:
        raise ValueError("All customer arrays must have the same length")
    order = np.argsort(risk_scores)[::-1]
    y_sorted = y_true[order]
    value_sorted = customer_value[order]
    cost_sorted = offer_cost[order]
    individual_savings = (y_sorted * success_rate * value_sorted) - cost_sorted
    cumulative_savings = np.concatenate(([0], np.cumsum(individual_savings)))
    customers_contacted = np.arange(n + 1)
    share_contacted = customers_contacted / n
    curve = pd.DataFrame({"customers_contacted": customers_contacted,"share_contacted": share_contacted,"net_saving": cumulative_savings})
    return curve
