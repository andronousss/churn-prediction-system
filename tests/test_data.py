import pandas as pd

from churn.data import clean_telco


def test_clean_telco_fixes_total_charges_and_churn():
    raw = pd.DataFrame(
        {
            "TotalCharges": ["29.85", " ", "100.5"],
            "Churn": ["No", "Yes", "No"],
        }
    )

    df = clean_telco(raw)

    assert df["TotalCharges"].tolist() == [29.85, 0.0, 100.5]
    assert df["Churn"].tolist() == [0, 1, 0]


def test_clean_telco_does_not_change_input():
    raw = pd.DataFrame({"TotalCharges": [" "], "Churn": ["Yes"]})
    clean_telco(raw)
    assert raw["Churn"].tolist() == ["Yes"]
