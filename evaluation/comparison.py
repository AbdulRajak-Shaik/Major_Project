import os
import pandas as pd
from models.logistic import LogisticHeartDiseaseModel
from models.random_forest import RandomForestHeartDiseaseModel
from models.xgboost_model import XGBoostHeartDiseaseModel
import time

def evaluate_models():
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset', 'heart.csv')
    df = pd.read_csv(dataset_path)

    results = []

    # 1. Centralized Logistic Regression
    lr = LogisticHeartDiseaseModel()
    start = time.time()
    lr_metrics = lr.train(df)
    lr_time = time.time() - start
    results.append({
        'model_name': 'Centralized LR',
        'accuracy': lr_metrics['accuracy'] * 100,
        'precision': lr_metrics['precision'] * 100,
        'recall': lr_metrics['recall'] * 100,
        'f1': lr_metrics['f1'] * 100,
        'training_time': lr_time
    })

    # 2. Centralized Random Forest
    rf = RandomForestHeartDiseaseModel()
    start = time.time()
    rf_metrics = rf.train(df)
    rf_time = time.time() - start
    results.append({
        'model_name': 'Random Forest',
        'accuracy': rf_metrics['accuracy'] * 100,
        'precision': rf_metrics['precision'] * 100,
        'recall': rf_metrics['recall'] * 100,
        'f1': rf_metrics['f1'] * 100,
        'training_time': rf_time
    })

    # 3. Centralized XGBoost
    xgb = XGBoostHeartDiseaseModel()
    start = time.time()
    xgb_metrics = xgb.train(df)
    xgb_time = time.time() - start
    results.append({
        'model_name': 'XGBoost',
        'accuracy': xgb_metrics['accuracy'] * 100,
        'precision': xgb_metrics['precision'] * 100,
        'recall': xgb_metrics['recall'] * 100,
        'f1': xgb_metrics['f1'] * 100,
        'training_time': xgb_time
    })

    return results
