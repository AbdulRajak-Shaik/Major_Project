import pandas as pd
import numpy as np
import os
from ucimlrepo import fetch_ucirepo

def load_and_prepare_data():
    dataset_dir = os.path.dirname(os.path.abspath(__file__))
    heart_csv = os.path.join(dataset_dir, 'heart.csv')
    
    if not os.path.exists(heart_csv):
        print("Fetching dataset from UCI...")
        heart_disease = fetch_ucirepo(id=45)
        
        X = heart_disease.data.features
        y = heart_disease.data.targets
        
        # Combine into single dataframe
        df = pd.concat([X, y], axis=1)
        
        # The target 'num' has values from 0 to 4. We want binary classification.
        # 0 = No disease, >0 = Disease
        df['num'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
        
        # Handle missing values by simply dropping for simplicity in this project
        df = df.dropna()
        
        df.to_csv(heart_csv, index=False)
        print(f"Dataset saved to {heart_csv}")
    else:
        df = pd.read_csv(heart_csv)
    
    return df

def partition_data(df, num_clients=3):
    """Splits data into partitions for federated learning clients."""
    dataset_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Split using pandas logic to avoid numpy casting it to ndarray
    chunk_size = len(df) // num_clients
    partitions = [df.iloc[i * chunk_size:(i + 1) * chunk_size] if i < num_clients - 1 else df.iloc[i * chunk_size:] for i in range(num_clients)]
    
    for i, part in enumerate(partitions):
        part_path = os.path.join(dataset_dir, f'client_{i+1}_data.csv')
        pd.DataFrame(part, columns=df.columns).to_csv(part_path, index=False)
        print(f"Saved partition {i+1} to {part_path} with {len(part)} rows.")

if __name__ == '__main__':
    df = load_and_prepare_data()
    partition_data(df)
    print("Data loading and partitioning complete.")
