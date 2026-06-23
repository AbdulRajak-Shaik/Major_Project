import flwr as fl
import sys
import os
import sqlite3
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.logistic import LogisticHeartDiseaseModel

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'database', 'healthcare.db')
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'global_model.pkl')

class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_evaluate(self, server_round, results, failures):
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)
        
        if aggregated_metrics is not None:
            # We assume results contain accuracy, precision, recall, f1, and latency
            accuracies = [r.metrics['accuracy'] for _, r in results]
            precisions = [r.metrics['precision'] for _, r in results]
            recalls = [r.metrics['recall'] for _, r in results]
            f1s = [r.metrics['f1_score'] for _, r in results]
            latencies = [r.metrics['latency'] for _, r in results]
            
            global_accuracy = sum(accuracies) / len(accuracies)
            global_precision = sum(precisions) / len(precisions)
            global_recall = sum(recalls) / len(recalls)
            global_f1 = sum(f1s) / len(f1s)
            avg_training_time = sum(latencies) / len(latencies) # Approx
            
            # Save to DB
            try:
                conn = sqlite3.connect(DB_PATH)
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO federated_rounds 
                    (round_number, global_accuracy, precision, recall, f1_score, loss, training_time) 
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (server_round, global_accuracy * 100, global_precision * 100, global_recall * 100, global_f1 * 100, aggregated_loss, avg_training_time))
                conn.commit()
                conn.close()
            except Exception as e:
                print(f"Failed to save metrics to DB: {e}")
                
        return aggregated_loss, aggregated_metrics

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters is not None:
            # Convert parameters to weights
            weights = fl.common.parameters_to_ndarrays(aggregated_parameters)
            
            # Save global model but preserve the fitted scaler!
            global_model = LogisticHeartDiseaseModel()
            if os.path.exists(MODEL_PATH):
                global_model.load_model(MODEL_PATH)
            
            global_model.set_weights(weights)
            global_model.save_model(MODEL_PATH)
            print(f"Saved global model for round {server_round}")
            
        return aggregated_parameters, aggregated_metrics


def main():
    print("Starting Federated Learning Server...")
    
    strategy = SaveModelStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
    )
    
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=strategy,
    )

if __name__ == "__main__":
    main()
