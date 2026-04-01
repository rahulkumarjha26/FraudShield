import yaml
import os
import joblib
from sklearn.model_selection import train_test_split
import pandas as pd
import json

from src.data.generate_fraud_data import generate_fraud_dataset
from src.data.feature_engineer import FraudFeatureEngineer
from src.models.fraud_trainer import FraudModelTrainer

def run_full_pipeline():
    """
    Execute full modeling pipeline.
    """
    print("Starting Fraud Detection Pipeline")
    
    with open('configs/model_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    print("--- 1. Generating Synthetic Data ---")
    df = generate_fraud_dataset(
        n_transactions=config['data']['n_transactions'],
        fraud_ratio=config['data']['fraud_ratio'],
        output_path="data/raw/transactions.csv"
    )
    
    print("--- 2. Splitting Data ---")
    df_train, df_test = train_test_split(
        df, test_size=config['data']['test_size'], 
        stratify=df['is_fraud'], 
        random_state=config['data']['random_state']
    )
    
    print("--- 3. Feature Engineering ---")
    fe = FraudFeatureEngineer()
    X_train, y_train = fe.create_all_features(df_train, fit=True)
    X_test, y_test = fe.create_all_features(df_test, fit=False)
    
    print("Saving feature engineer...")
    os.makedirs('models', exist_ok=True)
    fe.save('models/feature_engineer.pkl')
    
    print("--- 4. Model Training ---")
    trainer = FraudModelTrainer(config)
    
    method = config['training'].get('imbalance_method', 'smote')
    X_train_res, y_train_res = trainer.handle_imbalance(X_train, y_train, method=method)
    
    results = trainer.train_models(X_train_res, y_train_res, X_test, y_test)
    
    print("--- 5. Select Best Model ---")
    best_model, best_metrics, model_name = trainer.select_best_model(results)
    
    print("--- 6. Finding Optimal Threshold ---")
    threshold = trainer.find_optimal_threshold(best_model, X_test, y_test)
    
    print("Saving best model and threshold...")
    joblib.dump(best_model, 'models/best_model.pkl')
    with open('models/threshold.json', 'w') as f:
        json.dump({'optimal_threshold': float(threshold), 'model_name': model_name}, f)
        
    print("--- 7. Explainability ---")
    explain_data = trainer.explain_model(best_model, X_test, fe.get_feature_names())
    
    joblib.dump(explain_data['explainer'], 'models/explainer.pkl')
    
    with open('models/top_features.json', 'w') as f:
        json.dump(explain_data['top_10_features'], f)
        
    print("--- Pipeline Completed Successfully ---")

if __name__ == "__main__":
    run_full_pipeline()
