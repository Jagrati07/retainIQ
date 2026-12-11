## Business Impact Analysis

### Objective
The objective of this stage was to estimate the potential financial impact of using the churn prediction model in a customer retention campaign. Instead of contacting every customer, customers were ranked by predicted churn probability, allowing the company to prioritise those at the highest risk.

### Methodology
Annual customer value was estimated by multiplying monthly charges by 12. A retention offer success rate of 30% was assumed, along with a fixed offer cost of 300 dataset currency units per customer.

Customers in the test set were sorted in descending order of predicted churn probability. Cumulative net savings were calculated as progressively more customers were contacted.

The calculation used:

**Net Saving = (Actual Churn × Offer Success Rate × Annual Customer Value) − Offer Cost**

The campaign size producing the highest estimated net saving was identified from the cumulative savings curve.

### Results
Under the baseline assumptions of a 30% success rate and an offer cost of 300, the highest estimated net saving was 338.64 dataset currency units. This occurred when contacting 13 customers, representing approximately 0.92% of the test set.

Contacting all 1,409 test customers resulted in an estimated net saving of -324,726.36 units, suggesting that indiscriminate offers could be financially inefficient under these assumptions.

### Sensitivity Analysis
The offer success rate and offer cost were varied to examine how changes in assumptions affected campaign profitability. The results showed that lower offer costs and higher success rates generally supported larger campaigns and higher estimated savings. Under a 20% success rate and an offer cost of 300, contacting no customers produced the highest estimated saving.

### Limitations
1. The 30% offer success rate is an assumed value, not one learned from actual campaign data.
2. Offer costs are hypothetical because actual business costs were unavailable.
3. Annual customer value represents revenue, not profit or contribution margin.
4. The dataset's currency units have not been converted into a real-world currency.
5. Actual churn labels were used to estimate retained value retrospectively. This does not establish that an offer would have prevented churn.
6. A real retention campaign would require historical intervention data or controlled experiments to estimate the causal effect of offers.
7. Predicted churn probabilities should be calibrated before being used directly in financial break-even decisions.
8. The optimal campaign size was identified using the test-set results, making it exploratory. In practice, campaign size should be selected using training or out-of-fold predictions and evaluated on the test set only once.

### Conclusion
The analysis demonstrates how churn predictions can support customer prioritisation and resource allocation. However, the estimated savings depend heavily on assumptions about offer cost and success rate. Therefore, the results should be treated as an illustrative business-impact estimate rather than a guaranteed financial outcome.