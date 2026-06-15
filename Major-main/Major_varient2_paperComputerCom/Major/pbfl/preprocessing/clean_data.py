
import pandas as pd
import os

def clean_cardio_data():

    raw_path = 'data/raw/cardio_dataset.csv'
    processed_path = 'data/processed/clean_cardio.csv'
    
    # 1. Load data
    # Check if your CSV uses ';' or ',' as a separator!
    df = pd.read_csv(raw_path, sep=None, engine='python') 

    # 2. Convert Age from days to years
    if 'age' in df.columns:
        df['age'] = (df['age'] / 365.25).astype(int)

    # 3. Clean Blood Pressure (AP_HI and AP_LO)
    # Removing unrealistic values (e.g., systolic > 250 or < 80)
    if 'ap_hi' in df.columns and 'ap_lo' in df.columns:
        df = df[(df['ap_hi'] <= 250) & (df['ap_hi'] >= 80)]
        df = df[(df['ap_lo'] <= 150) & (df['ap_lo'] >= 40)]
        df = df[df['ap_hi'] >= df['ap_lo']]

    # 4. Save the cleaned version
    os.makedirs('data/processed', exist_ok=True)
    df.to_csv(processed_path, index=False)
    print(f"Success! Cleaned data saved. Remaining rows: {len(df)}")

if __name__ == "__main__":
    clean_cardio_data()