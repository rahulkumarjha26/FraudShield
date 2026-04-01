import pytest
import pandas as pd
from src.data.feature_engineer import FraudFeatureEngineer

def test_feature_engineering_pipeline():
    # Mock data
    df = pd.DataFrame({
        'amount': [10.5, 1000.0, 50.0],
        'merchant_category': ['grocery', 'online', 'gas'],
        'card_type': ['Visa', 'Mastercard', 'Amex'],
        'is_international': [False, True, False],
        'is_online': [False, True, False],
        'hour_of_day': [10, 2, 18],
        'day_of_week': [1, 5, 3],
        'customer_age': [25, 45, 60],
        'distance_from_home': [5.0, 500.0, 10.0],
        'transactions_last_hour': [1, 5, 2],
        'avg_amount_last_24h': [20.0, 100.0, 45.0],
        'is_fraud': [0, 1, 0]
    })
    
    from datetime import datetime
    df['timestamp'] = [datetime.now()] * 3
    
    fe = FraudFeatureEngineer()
    X, y = fe.create_all_features(df, fit=True)
    
    assert not X.empty
    assert len(X) == 3
    assert len(y) == 3
    
    assert 'amount_log' in X.columns
    assert 'velocity_score' in X.columns
