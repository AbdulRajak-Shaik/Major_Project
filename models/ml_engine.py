import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

class HeartDiseaseModel:
    def __init__(self, model_type='logistic'):
        self.model_type = model_type
        if model_type == 'logistic':
            self.model = LogisticRegression(max_iter=1000, warm_start=True)
        else:
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False

    def preprocess_data(self, df):
        X = df.drop('num', axis=1)
        y = df['num']
        return X, y

    def train(self, df):
        X, y = self.preprocess_data(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        y_pred = self.model.predict(X_test_scaled)
        metrics = self.evaluate_metrics(y_test, y_pred)
        return metrics

    def predict(self, features_dict):
        if not self.is_trained:
            raise Exception("Model is not trained yet.")
        
        df = pd.DataFrame([features_dict])
        X_scaled = self.scaler.transform(df)
        
        prob = self.model.predict_proba(X_scaled)[0][1]
        pred = self.model.predict(X_scaled)[0]
        return pred, prob

    def evaluate_metrics(self, y_true, y_pred):
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }

    # Federated Learning Helpers for Logistic Regression
    def get_weights(self):
        if self.model_type != 'logistic':
            raise ValueError("Weight extraction only supported for Logistic Regression in this demo.")
        if not self.is_trained:
            # Return dummy weights if not trained yet
            return [np.zeros((1, 13)), np.zeros(1)]
        return [self.model.coef_, self.model.intercept_]

    def set_weights(self, weights):
        if self.model_type != 'logistic':
            raise ValueError("Weight assignment only supported for Logistic Regression in this demo.")
        self.model.coef_ = weights[0]
        self.model.intercept_ = weights[1]
        self.is_trained = True
