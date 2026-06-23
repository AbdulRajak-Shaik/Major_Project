import flwr as fl
import sys
import os
import pandas as pd
import numpy as np
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.logistic import LogisticHeartDiseaseModel

# Standard 13 UCI Heart Disease feature columns
UCI_FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

def preprocess_df(df):
    """
    Robustly preprocess any uploaded CSV into the UCI Heart Disease format.
    Steps:
      1. Encode all string/categorical columns to integers.
      2. Detect and normalize the target column to 'num'.
      3. Binarize the target (0 = no disease, 1 = disease).
      4. Drop rows with NaN.
      5. Select exactly the 13 UCI feature columns if they exist,
         otherwise use all non-target columns (up to 13).
    """
    df = df.copy()

    # --- Step 1: Encode all object (string) columns ---
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = pd.factorize(df[col])[0]

    # Convert everything to numeric, coercing errors
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna()

    # --- Step 2: Detect the target column ---
    target_col = None
    # Priority: exact name 'num'
    if 'num' in df.columns:
        target_col = 'num'
    else:
        # Try common alternative names
        for candidate in ['target', 'HeartDisease', 'heart_disease',
                          'condition', 'label', 'class', 'output', 'disease']:
            if candidate in df.columns:
                target_col = candidate
                break
        # Last resort: use the last column
        if target_col is None:
            target_col = df.columns[-1]

    # Rename to 'num'
    if target_col != 'num':
        df = df.rename(columns={target_col: 'num'})

    # --- Step 3: Binarize target (0 vs >0) ---
    df['num'] = df['num'].apply(lambda x: 1 if x > 0 else 0)

    # --- Step 4: Select features ---
    feature_cols = [c for c in df.columns if c != 'num']

    # If standard UCI columns exist, use them
    existing_uci = [c for c in UCI_FEATURES if c in feature_cols]
    if len(existing_uci) == 13:
        df = df[UCI_FEATURES + ['num']]
    elif len(feature_cols) >= 13:
        # Use first 13 non-target columns
        df = df[feature_cols[:13] + ['num']]
    else:
        # Use whatever we have (model will use dummy zeros for missing)
        pass

    return df


class EdgeClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = LogisticHeartDiseaseModel()
        
        # Load the GLOBAL model to get the correct Global Scaler!
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'models', 'global_model.pkl'
        )
        if os.path.exists(model_path):
            self.model.load_model(model_path)
            print(f"Client {client_id} loaded GLOBAL scaler.")
        else:
            print(f"WARNING: Client {client_id} could not find global_model.pkl!")

        # Load local dataset for this edge node
        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'dataset', f'hospital{client_id}_data.csv'
        )
        self.df = pd.DataFrame()
        try:
            raw_df = pd.read_csv(dataset_path)
            self.df = preprocess_df(raw_df)
            print(f"Client {client_id} loaded & preprocessed local dataset: {len(self.df)} records, "
                  f"columns: {list(self.df.columns)}")
            
            if len(self.df) == 0:
                print(f"Client {client_id}: dataset empty after preprocessing, using zero weights.")

        except Exception as e:
            print(f"Error loading dataset for Client {client_id}: {e}")

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        if self.df.empty:
            return self.model.get_weights(), 0, {}

        start_time = time.time()
        self.model.set_weights(parameters)

        X, y = self.model.preprocess_data(self.df)
        # CRITICAL FIX: Use global scaler's transform, NEVER fit_transform locally
        X_scaled = self.model.scaler.transform(X)
        
        # Use partial_fit for incremental learning (so FL accuracy increases over time)
        classes = np.array([0, 1])
        if hasattr(self.model.model, 'classes_'):
            self.model.model.partial_fit(X_scaled, y)
        else:
            self.model.model.partial_fit(X_scaled, y, classes=classes)

        training_time = time.time() - start_time
        print(f"Client {self.client_id} local training took {training_time:.4f}s")

        return self.model.get_weights(), len(self.df), {"training_time": training_time}

    def evaluate(self, parameters, config):
        if self.df.empty:
            return 1.0, 0, {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0, "latency": 0.0}

        start_time = time.time()
        self.model.set_weights(parameters)

        X, y = self.model.preprocess_data(self.df)
        # CRITICAL FIX: Use global scaler's transform
        X_scaled = self.model.scaler.transform(X)
        y_pred = self.model.model.predict(X_scaled)

        metrics = self.model.evaluate_metrics(y, y_pred)
        loss = 1.0 - metrics['accuracy']

        latency = time.time() - start_time
        print(f"Client {self.client_id} evaluate metrics: acc={metrics['accuracy']:.3f}, "
              f"f1={metrics['f1']:.3f}")

        return loss, len(self.df), {
            "accuracy": metrics['accuracy'],
            "precision": metrics['precision'],
            "recall": metrics['recall'],
            "f1_score": metrics['f1'],
            "latency": latency
        }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python edge_node.py <client_id (1, 2, or 3)>")
        sys.exit(1)

    client_id = sys.argv[1]
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=EdgeClient(client_id)
    )
