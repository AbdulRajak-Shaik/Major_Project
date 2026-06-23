def evaluate_communication_cost():
    # Simulated calculation for academic demo purposes
    # Logistic Regression has 13 features + 1 intercept = 14 parameters.
    # float64 = 8 bytes. 14 * 8 = 112 bytes per upload/download.
    # 10 rounds * 3 clients * 2 (upload/download) = 60 interactions.
    # 60 * 112 bytes = 6,720 bytes for FL parameters.
    
    # Centralized: 303 records * 14 columns * 8 bytes = 33,936 bytes.
    # If 3 hospitals send full data = 33,936 bytes (assuming total is 303).
    
    centralized_bytes = 33936
    federated_bytes = 6720
    
    savings_percentage = ((centralized_bytes - federated_bytes) / centralized_bytes) * 100

    return {
        'centralized_bytes': centralized_bytes,
        'federated_bytes': federated_bytes,
        'savings_percentage': round(savings_percentage, 2)
    }
