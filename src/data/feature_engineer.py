import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
import joblib

class FraudFeatureEngineer:
    def __init__(self):
        """Initialize feature engineering pipeline."""
        self.scaler = StandardScaler()
        self.category_risk_map = {}
        self.encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        self.feature_names = []

    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        - is_night: hour between 22-5
        - is_weekend: day_of_week in [5, 6]
        - hour_sin, hour_cos: cyclical encoding of hour
        - day_sin, day_cos: cyclical encoding of day
        """
        df = df.copy()
        df['is_night'] = df['hour_of_day'].apply(lambda x: 1 if x >= 22 or x <= 5 else 0)
        df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x in [5, 6] else 0)
        df['hour_sin'] = np.sin(df['hour_of_day'] * (2. * np.pi / 24))
        df['hour_cos'] = np.cos(df['hour_of_day'] * (2. * np.pi / 24))
        df['day_sin'] = np.sin(df['day_of_week'] * (2. * np.pi / 7))
        df['day_cos'] = np.cos(df['day_of_week'] * (2. * np.pi / 7))
        return df

    def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        - amount_log: log1p(amount)
        - amount_to_avg_ratio: amount / avg_amount_last_24h
        - is_round_amount: amount % 100 == 0
        - is_small_amount: amount < 2.0
        """
        df = df.copy()
        df['amount_log'] = np.log1p(df['amount'])
        
        # amount to avg ratio. Avoid division by zero by adding a small epsilon
        df['amount_to_avg_ratio'] = df['amount'] / (df['avg_amount_last_24h'] + 1e-5)
        
        df['is_round_amount'] = (df['amount'] % 100 == 0).astype(int)
        df['is_small_amount'] = (df['amount'] < 2.0).astype(int)
        return df

    def create_risk_features(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        - velocity_score: transactions_last_hour / 5 (normalized)
        - distance_risk: distance_from_home / 100 (normalized)
        - combined_risk: weighted sum of risk factors
        - category_risk: encode merchant_category by historical fraud rate
        """
        df = df.copy()
        df['velocity_score'] = df['transactions_last_hour'] / 5.0
        df['distance_risk'] = df['distance_from_home'] / 100.0
        
        if fit and 'is_fraud' in df.columns:
            # Build risk map based on training data
            self.category_risk_map = df.groupby('merchant_category')['is_fraud'].mean().to_dict()
        
        df['category_risk'] = df['merchant_category'].map(self.category_risk_map).fillna(0.0)
        
        df['combined_risk'] = df['velocity_score'] + df['distance_risk'] + df['category_risk'] * 10.0
        return df

    def create_all_features(self, df: pd.DataFrame, fit: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """Run full feature engineering pipeline. Save fitted transformers."""
        
        df_feat = self.create_time_features(df)
        df_feat = self.create_amount_features(df_feat)
        df_feat = self.create_risk_features(df_feat, fit=fit)
        
        if fit:
            self.encoder.fit(df_feat[['merchant_category', 'card_type']])
        
        encoded_cats = self.encoder.transform(df_feat[['merchant_category', 'card_type']])
        df_feat['merchant_category_enc'] = encoded_cats[:, 0]
        df_feat['card_type_enc'] = encoded_cats[:, 1]
        
        cols_to_scale = [
            'amount', 'amount_log', 'amount_to_avg_ratio', 
            'velocity_score', 'distance_risk', 'combined_risk',
            'customer_age', 'distance_from_home', 'transactions_last_hour',
            'avg_amount_last_24h', 'category_risk',
            'merchant_category_enc', 'card_type_enc'
        ]
        
        bool_cols = [
            'is_international', 'is_online', 'is_night', 
            'is_weekend', 'is_round_amount', 'is_small_amount'
        ]
        
        cyc_cols = ['hour_sin', 'hour_cos', 'day_sin', 'day_cos']
        
        self.feature_names = cols_to_scale + bool_cols + cyc_cols
        
        X = df_feat[self.feature_names].copy()
        X[bool_cols] = X[bool_cols].astype(int)
        X.fillna(0, inplace=True)
        
        if fit:
            X[cols_to_scale] = self.scaler.fit_transform(X[cols_to_scale])
        else:
            X[cols_to_scale] = self.scaler.transform(X[cols_to_scale])
            
        y = df['is_fraud'].copy() if 'is_fraud' in df.columns else None
        
        return X, y

    def get_feature_names(self) -> List[str]:
        """Return list of all engineered feature names."""
        return self.feature_names
        
    def save(self, filepath: str):
        joblib.dump({
            'scaler': self.scaler,
            'category_risk_map': self.category_risk_map,
            'encoder': self.encoder,
            'feature_names': self.feature_names
        }, filepath)
        
    def load(self, filepath: str):
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.category_risk_map = data['category_risk_map']
        self.encoder = data['encoder']
        self.feature_names = data['feature_names']
