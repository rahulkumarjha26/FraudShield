import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, 
    confusion_matrix, precision_recall_curve, roc_curve, auc
)
import xgboost as xgb
import lightgbm as lgb
import shap

class FraudModelTrainer:
    def __init__(self, config: dict):
        """Initialize with training config."""
        self.config = config
        self.trained_models = {}

    def handle_imbalance(self, X_train: pd.DataFrame, y_train: pd.Series, method: str = "smote") -> Tuple[pd.DataFrame, pd.Series]:
        """
        Handle class imbalance using SMOTE, ADASYN, undersampling, or combined.
        Returns resampled X_train, y_train.
        """
        print(f"Handling imbalance using {method}...")
        print(f"Original shape: {X_train.shape}, Fraud ratio: {y_train.mean():.4f}")
        
        seed = self.config['data'].get('random_state', 42)
        
        if method == "smote":
            sampler = SMOTE(random_state=seed)
        elif method == "adasyn":
            sampler = ADASYN(random_state=seed)
        elif method == "undersample":
            sampler = RandomUnderSampler(random_state=seed)
        elif method == "combined":
            sampler = SMOTETomek(random_state=seed)
        else:
            raise ValueError(f"Unknown imbalance method: {method}")
            
        X_res, y_res = sampler.fit_resample(X_train, y_train)
        
        print(f"Resampled shape: {X_res.shape}, Fraud ratio: {y_res.mean():.4f}")
        return X_res, y_res

    def train_models(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Train 4 models: Logistic Regression, Random Forest, XGBoost, LightGBM.
        """
        results = {}
        
        xgb_conf = self.config['models']['xgboost']
        lgb_conf = self.config['models']['lightgbm']
        
        models = {
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
            'xgboost': xgb.XGBClassifier(
                n_estimators=xgb_conf['n_estimators'],
                max_depth=xgb_conf['max_depth'],
                learning_rate=xgb_conf['learning_rate'],
                scale_pos_weight=xgb_conf.get('scale_pos_weight', 1), # Only appropriate if no smote? But we apply it anyway
                random_state=42,
                n_jobs=-1
            ),
            'lightgbm': lgb.LGBMClassifier(
                n_estimators=lgb_conf['n_estimators'],
                max_depth=lgb_conf['max_depth'],
                learning_rate=lgb_conf['learning_rate'],
                is_unbalance=lgb_conf.get('is_unbalance', False),
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        }
        
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
            
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = auc(recall, precision)
            
            results[name] = {
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_pred_proba),
                'pr_auc': pr_auc,
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'y_pred_proba': y_pred_proba
            }
            
            print(f"[{name}] Recall: {results[name]['recall']:.4f}, PR-AUC: {results[name]['pr_auc']:.4f}, F1: {results[name]['f1']:.4f}")
            
        return results

    def find_optimal_threshold(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> float:
        """
        Find optimal classification threshold using business cost optimization.
        """
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        thresholds = np.linspace(0.01, 0.99, 100)
        
        fn_cost = self.config['training']['false_negative_cost']
        fp_cost = self.config['training']['false_positive_cost']
        
        best_cost = float('inf')
        best_threshold = 0.5
        
        for thresh in thresholds:
            y_pred = (y_pred_proba >= thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            
            cost = (fn * fn_cost) + (fp * fp_cost)
            if cost < best_cost:
                best_cost = cost
                best_threshold = thresh
                
        print(f"Optimal threshold found: {best_threshold:.4f} (Business Cost: ${best_cost})")
        return best_threshold

    def select_best_model(self, results: dict) -> Tuple[Any, dict, str]:
        """
        Select best model prioritizing Recall, PR-AUC, F1 Score.
        """
        best_model_name = None
        best_score = -1
        
        for name, metrics in results.items():
            score = (metrics['recall'] * 0.4) + (metrics['pr_auc'] * 0.4) + (metrics['f1'] * 0.2)
            if score > best_score:
                best_score = score
                best_model_name = name
                
        print(f"Selected best model: {best_model_name}")
        return self.trained_models[best_model_name], results[best_model_name], best_model_name

    def explain_model(self, model: Any, X_test: pd.DataFrame, feature_names: List[str]) -> dict:
        """
        Generate SHAP explanations: global feature importance.
        """
        print("Generating SHAP explanations...")
        
        # Use a small sample for speed and stability
        X_sample = X_test.sample(min(500, len(X_test)), random_state=42)
        
        try:
            if isinstance(model, (xgb.XGBClassifier, lgb.LGBMClassifier, RandomForestClassifier)):
                explainer = shap.TreeExplainer(model)
                shap_results = explainer.shap_values(X_sample)
                
                # Handle different SHAP output formats (lists for multiclass/RF, arrays for some boosters)
                if isinstance(shap_results, list):
                    # For binary classification, index 1 is usually the positive class
                    shap_values = shap_results[1] if len(shap_results) > 1 else shap_results[0]
                elif hasattr(shap_results, "values"): # shap.Explanation
                    shap_values = shap_results.values
                else:
                    shap_values = shap_results
            else:
                explainer = shap.LinearExplainer(model, X_sample)
                shap_values = explainer.shap_values(X_sample)
                if hasattr(shap_values, "values"):
                    shap_values = shap_values.values

            # Ensure shap_values is an array and not a list for the following operations
            shap_values = np.array(shap_values)
            
            # If still 3D (e.g. multiclass format like (samples, features, classes)), take the positive class
            if len(shap_values.shape) == 3:
                shap_values = shap_values[:, :, 1]

            vals = np.abs(shap_values).mean(0)
            feature_importance = pd.DataFrame(list(zip(feature_names, vals)), columns=['col_name', 'feature_importance_vals'])
            feature_importance.sort_values(by=['feature_importance_vals'], ascending=False, inplace=True)
            
            top_10 = feature_importance.head(10).to_dict(orient='records')
            
            # Determine expected value safely
            ev = explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                expected_value = float(ev[1]) if len(ev) > 1 else float(ev[0])
            else:
                expected_value = float(ev)
                
            return {
                'top_10_features': top_10,
                'explainer': explainer,
                'expected_value': expected_value
            }
        except Exception as e:
            print(f"Warning: SHAP explanation failed: {e}")
            return {
                'top_10_features': [],
                'explainer': None,
                'expected_value': 0.5
            }
