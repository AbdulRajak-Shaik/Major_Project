import pandas as pd
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
import pickle
import os

warnings.filterwarnings('ignore')

class LogisticHeartDiseaseModel:
    def __init__(self):
        # Use SGDClassifier for incremental learning over multiple FL rounds
        self.model = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3, warm_start=True, random_state=42)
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

    def get_weights(self):
        if not self.is_trained or not hasattr(self.model, 'coef_'):
            return [np.zeros((1, 13)), np.zeros(1)]
        return [self.model.coef_, self.model.intercept_]

    def set_weights(self, weights):
        self.model.coef_ = weights[0]
        self.model.intercept_ = weights[1]
        self.model.classes_ = np.array([0, 1])
        self.is_trained = True
        
    def save_model(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler}, f)
            
    def load_model(self, filepath):
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.is_trained = True
            return True
        return False

    def load_weights_only(self, filepath):
        """Load only the federated model weights (coef_ & intercept_), keeping the existing fitted scaler."""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                fl_model = data['model']
                # Only copy weights if the FL model has been fitted
                if hasattr(fl_model, 'coef_'):
                    self.model.coef_ = fl_model.coef_
                    self.model.intercept_ = fl_model.intercept_
                    self.model.classes_ = fl_model.classes_
                    self.is_trained = True
                # NEVER touch self.scaler — it stays fitted on the full dataset
            return True
        return False
