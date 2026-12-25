import pandas as pd

from finguard.features.fraud_features import add_velocity_features


def test_velocity_uses_only_past_transactions():
    df = pd.DataFrame({
        "user_id": [1, 1, 1, 2],
        "timestamp": [0, 600, 7200, 100],
        "amount": [10.0, 20.0, 300.0, 50.0],
    })
    out = add_velocity_features(df)
    assert out["tx_count_1h"].tolist() == [0, 1, 0, 0]
    assert out["tx_count_24h"].tolist() == [0, 1, 2, 0]
    # Third tx compared with the mean of the first two (15): 300 / 15 = 20
    assert out.loc[2, "amount_vs_user_mean"] == 20
    assert pd.isna(out.loc[0, "amount_vs_user_mean"])
