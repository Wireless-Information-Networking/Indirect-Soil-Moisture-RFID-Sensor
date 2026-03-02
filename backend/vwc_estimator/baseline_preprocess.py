import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from backend.feature_engineering import data_manager as dm

def prepare_baseline_data():
    # Update paths to your current data location
    raw_df = dm.load_measurements(
        r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/01-Distance-No-Obstacle-29p2dBm", 
        False
    )
    raw_df['power_dbm'] = 29.0
    
    raw_df2 = dm.load_measurements(
        r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/00-Distance-No-Obstacle", 
        False
    )
    raw_df = pd.concat([raw_df, raw_df2], ignore_index=True)
    
    # Far-field filtering
    D_ant = 0.2591
    f_center = ((865.7 + 867.5)/2) * 1000000
    c = 3e8
    wavelength = c / f_center
    far_field_threshold = 2 * wavelength
    raw_df = raw_df[raw_df['distance'] >= far_field_threshold].copy()
    
    # Filter for target tag
    TAG_ID = "000833b2ddd9014000000000"
    BIN_D = 0.1
    df0 = raw_df[raw_df["EPC"] == TAG_ID].copy()
    df0["distance_bin"] = (df0["distance"] / BIN_D).round() * BIN_D
    
    # Aggregate measurements
    df = (df0
        .groupby(["distance_bin", "antenna", "EPC", "power_dbm", "frequencyMHz"])
        .agg(
            rssi_mean=("rssi", "mean"),
            rssi_std=("rssi", "std"),
            n=("rssi", "count"),
            lambda_=("lambda", "first"),
        )
        .reset_index()
        .rename(columns={"distance_bin": "distance", "lambda_": "lambda"})
    )
    
    df["rssi"] = df["rssi_mean"]
    df["rssi_sem"] = df["rssi_std"] / np.sqrt(df["n"].clip(lower=1))
    df = df[df["n"] >= 2].reset_index(drop=True)
    
    SEM_FLOOR_DB = 0.5
    df["sigma_obs_emp"] = (df["rssi_sem"].fillna(SEM_FLOOR_DB).clip(lower=SEM_FLOOR_DB))
    
    # Add required columns for baseline_regression.py
    df['depth'] = 0.0  # Dry soil - this is the key addition!
    
    # Filter for antenna 2
    df_ant2 = df[df['antenna'] == 2].reset_index(drop=True)
    
    return df_ant2

if __name__ == "__main__":
    df = prepare_baseline_data()
    df.to_csv("processed_dry_soil_data.csv", index=False)
    print(f"Saved {len(df)} rows to processed_dry_soil_data.csv")
    print(f"Columns: {list(df.columns)}")
    print(f"Sample of aggregated measurements per point: {df['n'].describe()}")