import flwr as fl
import sys
import os
import pandas as pd
import warnings

# Add parent dir to path so we can import models
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.ml_engine import HeartDiseaseModel

warnings.filterwarnings('ignore')

class HeartDiseaseClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = HeartDiseaseModel(model_type='logistic')
        
        # Load local dataset
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                  'dataset', f'client_{client_id}_data.csv')
        
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset for client {client_id} not found at {dataset_path}")
            
        self.df = pd.read_csv(dataset_path)

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        metrics = self.model.train(self.df)
        print(f"Client {self.client_id} fit metrics: {metrics}")
        
        # Calculate length of data
        num_examples = len(self.df)
        return self.model.get_weights(), num_examples, {}

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        
        # Evaluate on local dataset for simplicity
        # Ideally, we'd have a local validation set
        X, y = self.model.preprocess_data(self.df)
        X_scaled = self.model.scaler.fit_transform(X)
        y_pred = self.model.model.predict(X_scaled)
        
        metrics = self.model.evaluate_metrics(y, y_pred)
        print(f"Client {self.client_id} evaluate metrics: {metrics}")
        
        # Loss is not directly available for LogisticRegression, returning 1.0 - accuracy as a proxy
        loss = 1.0 - metrics['accuracy']
        return loss, len(self.df), {"accuracy": metrics['accuracy']}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python edge_client.py <client_id (1, 2, or 3)>")
        sys.exit(1)
        
    client_id = sys.argv[1]
    print(f"Starting Federated Learning Client {client_id}...")
    
    # Start Flower client
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=HeartDiseaseClient(client_id),
    )
