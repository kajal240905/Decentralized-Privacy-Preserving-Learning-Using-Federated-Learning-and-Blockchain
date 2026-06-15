import pandas as pd
import os
import numpy as np

def partition_data(num_clients=5):
    
    processed_path = 'data/processed/clean_cardio.csv'
    output_dir = 'data/processed/clients/'
    
    # Fix: Changed 'exists_ok' to 'exist_ok'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Safety check to ensure the cleaned data exists
    if not os.path.exists(processed_path):
        print(f"Error: Cleaned data not found at {processed_path}")
        print("Please run 'python preprocessing/clean_data.py' first.")
        return

    # 2. Load the cleaned master dataset
    df = pd.read_csv(processed_path)

    # 3. Shuffle the data for randomness (important for Federated Learning)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Total records to partition: {len(df)}")

    # 4. Calculate chunk size
    chunk_size = len(df) // num_clients

    # 5. Split and Save as DataFrames
    for i in range(num_clients):
        # Calculate start and end indices for slicing
        start = i * chunk_size
        # Ensure the last hospital gets any remaining rows due to integer division
        end = (i + 1) * chunk_size if i < num_clients - 1 else len(df)
        
        # Slicing with .iloc keeps the object as a DataFrame
        chunk = df.iloc[start:end] 
        
        # Name files A, B, C, D, E...
        client_filename = f"{output_dir}hospital_{chr(65+i)}.csv"
        
        # Save to CSV
        chunk.to_csv(client_filename, index=False)
        print(f"Saved {len(chunk)} rows to {client_filename}")

    print(f"\nPartitioning complete. {num_clients} Hospital nodes are now ready with data.")

if __name__ == "__main__":
    partition_data()