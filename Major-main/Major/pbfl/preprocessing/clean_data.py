import pandas as pd
import numpy as np
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CARDIO_PATH = BASE_DIR / 'data' / 'raw' / 'cardio_data.csv'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
CARDIO_PROCESSED_PATH = PROCESSED_DIR / 'clean_cardio.csv'

def clean_cardio_data():

    raw_path = RAW_CARDIO_PATH
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")

    # Support both comma and semicolon separated input files.
    df = pd.read_csv(raw_path, sep=None, engine='python')

    print("Original Shape:", df.shape)

    # 1. Normalize missing value markers.
    df.replace(['?', 'N/A', 'n/a', 'NA'], np.nan, inplace=True)

    # 2. Drop non-feature or dataset-specific unused columns if present.
    df.drop(columns=[
        'id',
        'encounter_id', 'patient_nbr',
        'weight', 'payer_code', 'medical_specialty'
    ], inplace=True, errors='ignore')

    # 3. Cardio-only target handling.
    target_col = 'cardio'
    if target_col not in df.columns:
        raise ValueError(f"Target column 'cardio' not found. Found columns: {list(df.columns)}")

    processed_path = CARDIO_PROCESSED_PATH
    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    df = df[df[target_col].notna()]

    
    if 'age' in df.columns and df['age'].dtype == 'object':
        age_map = {
            '[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35,
            '[40-50)': 45, '[50-60)': 55, '[60-70)': 65,
            '[70-80)': 75, '[80-90)': 85, '[90-100)': 95
        }
        df['age'] = df['age'].map(age_map)

    # 5. Drop weak columns
    df.drop(columns=[
        'diag_2', 'diag_3',
        'admission_source_id',
        'discharge_disposition_id'
    ], inplace=True, errors='ignore')

    # 6. Encode categorical
    for col in df.select_dtypes(include=['object', 'string']).columns:
        if col == target_col:
            continue
        df[col] = df[col].fillna('Unknown')
        df[col] = df[col].astype('category').cat.codes

    # 7. Fill missing
    df.fillna(df.median(numeric_only=True), inplace=True)

    # 8. Normalize numeric features without sklearn dependency.
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    num_cols = num_cols.drop(target_col)
    if len(num_cols) > 0:
        means = df[num_cols].mean()
        stds = df[num_cols].std().replace(0, 1)
        df[num_cols] = (df[num_cols] - means) / stds

    print("Cleaned Shape:", df.shape)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(processed_path, index=False)

    print(f" Saved: {processed_path}")


# Backward-compatible alias for older imports.
clean_healthcare_data = clean_cardio_data


if __name__ == "__main__":
    clean_cardio_data()