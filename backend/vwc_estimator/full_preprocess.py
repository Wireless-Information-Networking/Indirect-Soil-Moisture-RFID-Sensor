import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from backend.feature_engineering import data_manager as dm

def prepare_wet_soil_data():
    # Load the VWC datasets (excluding the dry soil distance dataset)
    raw_df4  = dm.load_measurements(r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/03-VWC-04", False)
    raw_df8  = dm.load_measurements(r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/04-VWC-08", False)
    raw_df12 = dm.load_measurements(r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/05-VWC-12", False)
    raw_df16 = dm.load_measurements(r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/06-VWC-16", False)
    raw_df20 = dm.load_measurements(r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/07-VWC-20", False)
    
    # Concatenate all wet soil datasets
    raw_df = pd.concat([raw_df4, raw_df8, raw_df12, raw_df16, raw_df20], ignore_index=True)

    # Filter data to only 29 dBm
    raw_df = raw_df[np.abs(raw_df['power_dbm'] - 29.0) < 0.1].copy()
    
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
            # Keep VWC information - take the mean VWC for each measurement group
            vwc_mean=("vwc", "mean"),
        )
        .reset_index()
        .rename(columns={"distance_bin": "distance", "lambda_": "lambda", "vwc_mean": "vwc"})
    )
    
    df["rssi"] = df["rssi_mean"]
    df["rssi_sem"] = df["rssi_std"] / np.sqrt(df["n"].clip(lower=1))
    df = df[df["n"] >= 2].reset_index(drop=True)
    
    SEM_FLOOR_DB = 0.5
    df["sigma_obs_emp"] = (df["rssi_sem"].fillna(SEM_FLOOR_DB).clip(lower=SEM_FLOOR_DB))
    
    # Add depth column - for wet soil, depth > 0
    # Assuming the tag is buried at some standard depth (you may need to adjust this)
    df['depth'] = 0.05  # 5 cm depth - adjust based on your experimental setup
    
    # Filter for antenna 2
    df_ant2 = df[df['antenna'] == 2].reset_index(drop=True)
    
    print(f"VWC range in dataset: {df_ant2['vwc'].min():.1f} - {df_ant2['vwc'].max():.1f}%")
    print(f"Number of unique VWC levels: {df_ant2['vwc'].nunique()}")
    
    return df_ant2

if __name__ == "__main__":
    df = prepare_wet_soil_data()
    df.to_csv("processed_wet_soil_data.csv", index=False)
    print(f"Saved {len(df)} rows to processed_wet_soil_data.csv")
    print(f"Columns: {list(df.columns)}")
    print(f"Sample of aggregated measurements per point: {df['n'].describe()}")
    print(f"VWC summary: {df['vwc'].describe()}")