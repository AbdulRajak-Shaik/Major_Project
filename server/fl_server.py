import flwr as fl
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def get_evaluate_fn():
    """Return an evaluation function for server-side evaluation."""
    # In a real setup, server might hold a global test set.
    # We will skip server-side evaluation for simplicity and rely on federated evaluation.
    return None

def fit_config(server_round: int):
    """Return training configuration dict for each round."""
    config = {
        "round": server_round,
        "local_epochs": 1,
    }
    return config

def main():
    print("Starting Federated Learning Server...")
    
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        evaluate_fn=get_evaluate_fn(),
        on_fit_config_fn=fit_config,
    )
    
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=strategy,
    )

if __name__ == "__main__":
    main()
