import pandas as pd
from retainiq.preprocessing import clean_data
def test_clean_data():
    raw = pd.DataFrame({'TotalCharges':['27.8',''],'Churn':['Yes','No']})
    out = clean_data(raw)
    expected = pd.DataFrame({'TotalCharges':[27.8,0.0],'Churn':[1,0]})
    pd.testing.assert_frame_equal(out,expected)