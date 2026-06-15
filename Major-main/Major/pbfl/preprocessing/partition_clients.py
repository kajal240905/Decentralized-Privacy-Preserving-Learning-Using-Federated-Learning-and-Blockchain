import pandas as pd
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CARDIO_PROCESSED_PATH = BASE_DIR / 'data' / 'processed' / 'clean_cardio.csv'
CLIENTS_DIR = BASE_DIR / 'data' / 'processed' / 'clients'

def partition_data(num_clients=5):
    processed_path = CARDIO_PROCESSED_PATH

    output_dir = CLIENTS_DIR

    os.makedirs(output_dir, exist_ok=True)

    if not processed_path.exists():
        print("Run clean_data.py first (no cleaned dataset found)")
        return

    print(f"Using dataset: {processed_path}")

    df = pd.read_csv(processed_path)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    chunk_size = len(df)//num_clients 

    for i in range(num_clients):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i < num_clients - 1 else len(df)

        chunk = df.iloc[start:end]

        filename = output_dir / f"hospital_{chr(65+i)}.csv"
        chunk.to_csv(filename, index=False)

        print(f"Saved {len(chunk)} → {filename}")

    print(" Partition Done")


if __name__ == "__main__":
    partition_data()