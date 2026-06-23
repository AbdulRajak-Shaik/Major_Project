import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

class RandomForestHeartDiseaseModel:
    def __init__(self):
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
