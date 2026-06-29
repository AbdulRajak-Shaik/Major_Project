import os
import sqlite3
import pandas as pd
from models.logistic import LogisticHeartDiseaseModel
from models.random_forest import RandomForestHeartDiseaseModel
from models.xgboost_model import XGBoostHeartDiseaseModel
import time

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'database', 'healthcare.db')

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
        'accuracy': round(lr_metrics['accuracy'] * 100, 2),
        'precision': round(lr_metrics['precision'] * 100, 2),
        'recall': round(lr_metrics['recall'] * 100, 2),
        'f1': round(lr_metrics['f1'] * 100, 2),
        'training_time': round(lr_time, 4)
    })

    # 2. Centralized Random Forest
    rf = RandomForestHeartDiseaseModel()
    start = time.time()
    rf_metrics = rf.train(df)
    rf_time = time.time() - start
    results.append({
        'model_name': 'Random Forest',
        'accuracy': round(rf_metrics['accuracy'] * 100, 2),
        'precision': round(rf_metrics['precision'] * 100, 2),
        'recall': round(rf_metrics['recall'] * 100, 2),
        'f1': round(rf_metrics['f1'] * 100, 2),
        'training_time': round(rf_time, 4)
    })

    # 3. Centralized XGBoost
    xgb = XGBoostHeartDiseaseModel()
    start = time.time()
    xgb_metrics = xgb.train(df)
    xgb_time = time.time() - start
    results.append({
        'model_name': 'XGBoost',
        'accuracy': round(xgb_metrics['accuracy'] * 100, 2),
        'precision': round(xgb_metrics['precision'] * 100, 2),
        'recall': round(xgb_metrics['recall'] * 100, 2),
        'f1': round(xgb_metrics['f1'] * 100, 2),
        'training_time': round(xgb_time, 4)
    })

    # 4. Federated Logistic Regression — pull best round from DB
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT global_accuracy, precision, recall, f1_score, training_time
            FROM federated_rounds
            ORDER BY global_accuracy DESC
            LIMIT 1
        """)
        row = cursor.fetchone()
        conn.close()
        if row:
            results.append({
                'model_name': 'Federated LR (Best Round)',
                'accuracy': round(row['global_accuracy'], 2),
                'precision': round(row['precision'], 2),
                'recall': round(row['recall'], 2),
                'f1': round(row['f1_score'], 2),
                'training_time': round(row['training_time'], 4) if row['training_time'] else 0.0
            })
    except Exception as e:
        print(f"Could not fetch federated results from DB: {e}")

    return results
