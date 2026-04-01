import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import uuid

def generate_fraud_dataset(n_transactions: int = 100000,
                           fraud_ratio: float = 0.0017,
                           output_path: str = "data/raw/transactions.csv") -> pd.DataFrame:
    """
    Generate realistic synthetic credit card transaction data.
    
    Columns:
    - transaction_id: unique ID
    - timestamp: datetime over 30-day period
    - amount: transaction amount
      - Normal: lognormal distribution (mean ~$80, std ~$150)
      - Fraud: bimodal — small test charges (~$1-2) OR large ($500-5000)
    - merchant_category: 10 categories
    - card_type: Visa, Mastercard, Amex, Discover
    - is_international: bool (5% normal, 30% fraud)
    - is_online: bool (25% normal, 70% fraud)
    - hour_of_day: 0-23
    - day_of_week: 0-6
    - customer_age: 18-80 (normal distribution)
    - distance_from_home: km
    - transactions_last_hour: int (rolling count)
    - avg_amount_last_24h: float
    - is_fraud: target variable (0/1)
    """
    np.random.seed(42)
    
    n_fraud = int(n_transactions * fraud_ratio)
    n_normal = n_transactions - n_fraud
    
    print(f"Generating {n_transactions} transactions... ({n_fraud} fraud, {n_normal} normal)")
    
    transaction_ids = [str(uuid.uuid4()) for _ in range(n_transactions)]
    
    start_date = datetime.now() - timedelta(days=30)
    timestamps = [start_date + timedelta(seconds=int(np.random.randint(0, 30*24*60*60))) for _ in range(n_transactions)]
    
    is_fraud = np.zeros(n_transactions, dtype=int)
    is_fraud[-n_fraud:] = 1
    
    df = pd.DataFrame({
        'transaction_id': transaction_ids,
        'timestamp': timestamps,
        'is_fraud': is_fraud
    })
    
    df = df.sort_values('timestamp').reset_index(drop=True)
    is_fraud = df['is_fraud'].values
    
    # Generate amounts
    normal_amounts = np.random.lognormal(mean=np.log(80), sigma=1.0, size=n_normal)
    fraud_small = np.random.uniform(1, 2, size=int(n_fraud * 0.2))
    fraud_large = np.random.uniform(500, 5000, size=n_fraud - len(fraud_small))
    fraud_amounts = np.concatenate([fraud_small, fraud_large])
    np.random.shuffle(fraud_amounts)
    
    amounts = np.zeros(n_transactions)
    amounts[is_fraud == 0] = normal_amounts
    amounts[is_fraud == 1] = fraud_amounts
    df['amount'] = amounts
    
    categories = ['grocery', 'gas', 'restaurant', 'online', 'travel', 'entertainment', 'healthcare', 'education', 'utilities', 'other']
    normal_probs = [0.25, 0.15, 0.20, 0.15, 0.05, 0.05, 0.05, 0.02, 0.05, 0.03]
    fraud_probs = [0.05, 0.05, 0.05, 0.40, 0.20, 0.10, 0.02, 0.01, 0.02, 0.10]
    
    merchant_categories = np.empty(n_transactions, dtype=object)
    merchant_categories[is_fraud == 0] = np.random.choice(categories, size=n_normal, p=normal_probs)
    merchant_categories[is_fraud == 1] = np.random.choice(categories, size=n_fraud, p=fraud_probs)
    df['merchant_category'] = merchant_categories
    
    card_types = ['Visa', 'Mastercard', 'Amex', 'Discover']
    df['card_type'] = np.random.choice(card_types, size=n_transactions, p=[0.45, 0.35, 0.15, 0.05])
    
    is_intl = np.zeros(n_transactions, dtype=bool)
    is_intl[is_fraud == 0] = np.random.rand(n_normal) < 0.05
    is_intl[is_fraud == 1] = np.random.rand(n_fraud) < 0.30
    df['is_international'] = is_intl
    
    is_online = np.zeros(n_transactions, dtype=bool)
    is_online[is_fraud == 0] = np.random.rand(n_normal) < 0.25
    is_online[is_fraud == 1] = np.random.rand(n_fraud) < 0.70
    is_online[df['merchant_category'] == 'online'] = True
    df['is_online'] = is_online
    
    df['hour_of_day'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    df['customer_age'] = np.clip(np.random.normal(loc=40, scale=15, size=n_transactions), 18, 80).astype(int)
    
    distances = np.zeros(n_transactions)
    distances[is_fraud == 0] = np.random.exponential(scale=15, size=n_normal)
    distances[is_fraud == 1] = np.random.uniform(0, 500, size=n_fraud)
    df['distance_from_home'] = distances
    
    counts = np.zeros(n_transactions, dtype=int)
    counts[is_fraud == 0] = np.random.poisson(lam=1, size=n_normal)
    counts[is_fraud == 1] = np.random.poisson(lam=4, size=n_fraud)
    df['transactions_last_hour'] = counts
    
    avg_24h = np.zeros(n_transactions)
    avg_24h[is_fraud == 0] = normal_amounts * np.random.uniform(0.5, 1.5, size=n_normal)
    avg_24h[is_fraud == 1] = fraud_amounts * np.random.uniform(0.1, 0.5, size=n_fraud)
    df['avg_amount_last_24h'] = avg_24h
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
    
    return df

if __name__ == '__main__':
    generate_fraud_dataset()
