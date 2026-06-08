import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from backend.feature_engineering import data_manager as dm

# Add this function to both full_preprocess.py and differential_preprocess.py
def map_vwc_to_experimental_levels(vwc_values, experimental_levels=[4, 8, 12, 16, 20]):
    """
    Map measured VWC values to the nearest experimental level.
    
    Args:
        vwc_values: Array of measured VWC values (as percentages)
        experimental_levels: Known experimental VWC levels
    
    Returns:
        Array of mapped VWC values
    """
    vwc_mapped = np.zeros_like(vwc_values, dtype=int)
    
    for i, vwc in enumerate(vwc_values):
        # Find the closest experimental level
        distances = np.abs(np.array(experimental_levels) - vwc)
        closest_idx = np.argmin(distances)
        vwc_mapped[i] = experimental_levels[closest_idx]
    
    return vwc_mapped

def validate_vwc_levels(df, expected_levels=[4, 8, 12, 16, 20]):
    """Validate that we have the expected VWC levels."""
    if 'vwc' in df.columns:
        unique_vwc = sorted(df['vwc'].unique())
        
        print(f"[VWC VALIDATION] Found VWC levels: {unique_vwc}")
        print(f"[VWC VALIDATION] Expected VWC levels: {expected_levels}")
        print(f"[VWC VALIDATION] Number of unique levels: {len(unique_vwc)}")
        
        if len(unique_vwc) != len(expected_levels):
            print(f"[WARNING] Expected {len(expected_levels)} levels, got {len(unique_vwc)}")
        
        # Count measurements per VWC level
        vwc_counts = df['vwc'].value_counts().sort_index()
        print("[VWC VALIDATION] Measurements per VWC level:")
        for vwc, count in vwc_counts.items():
            print(f"  VWC {vwc}%: {count} measurements")
    
    return df

def prepare_wet_soil_data():
    _data_root = Path(__file__).parent.parent.parent / "data"
    # Load the VWC datasets (excluding the dry soil distance dataset)
    raw_df4  = dm.load_measurements(str(_data_root / "03-VWC-04"), False)
    raw_df8  = dm.load_measurements(str(_data_root / "04-VWC-08"), False)
    raw_df12 = dm.load_measurements(str(_data_root / "05-VWC-12"), False)
    raw_df16 = dm.load_measurements(str(_data_root / "06-VWC-16"), False)

    # Concatenate wet soil datasets — four calibration levels (VWC=20% excluded: outlier)
    raw_df = pd.concat([raw_df4, raw_df8, raw_df12, raw_df16], ignore_index=True)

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
    BIN_D = 0.001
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
    
    if df['vwc'].max() <= 1.0:  # If values are fractional (0.0 to 1.0)
        df['vwc'] = df['vwc'] * 100  # Convert to percentage
    
    # Map to known experimental levels instead of simple rounding
    experimental_levels = [4, 8, 12, 16]
    df['vwc'] = map_vwc_to_experimental_levels(df['vwc'].values, experimental_levels)

    df["rssi"] = df["rssi_mean"]
    df["rssi_sem"] = df["rssi_std"] / np.sqrt(df["n"].clip(lower=1))
    df = df[df["n"] >= 2].reset_index(drop=True)
    
    SEM_FLOOR_DB = 0.5
    df["sigma_obs_emp"] = (df["rssi_sem"].fillna(SEM_FLOOR_DB).clip(lower=SEM_FLOOR_DB))
    
    # Add depth column - for wet soil, depth > 0
    # Assuming the tag is buried at some standard depth (you may need to adjust this)
    df['depth'] = 0.15  # 5 cm depth - adjust based on your experimental setup
    
    # Filter for antenna 2
    df_ant2 = df[df['antenna'] == 2].reset_index(drop=True)
    
    print(f"VWC range in dataset: {df_ant2['vwc'].min():.1f} - {df_ant2['vwc'].max():.1f}%")
    print(f"Number of unique VWC levels: {df_ant2['vwc'].nunique()}")
    
    df_ant2 = validate_vwc_levels(df_ant2, expected_levels=[4, 8, 12, 16])
    return df_ant2

# Add to baseline_preprocess.py, full_preprocess.py, differential_preprocess.py

# ...existing code...

def three_way_split_and_save(df, base_name, train_ratio=0.8, seed=42, group_cols=None):
    """
    Stratified 80/10/10 train/cal/test split.
    Writes: <base_name>_train.csv, <base_name>_cal.csv, <base_name>_test.csv.
    """
    from sklearn.model_selection import train_test_split

    if group_cols:
        train_dfs, rem_dfs = [], []
        for _, group_df in df.groupby(group_cols):
            if len(group_df) >= 3:
                tr, rem = train_test_split(group_df, train_size=train_ratio, random_state=seed, shuffle=True)
                train_dfs.append(tr); rem_dfs.append(rem)
            else:
                train_dfs.append(group_df)
        train_df    = pd.concat(train_dfs, ignore_index=True)
        remainder   = pd.concat(rem_dfs,   ignore_index=True) if rem_dfs else train_df.sample(frac=0, random_state=seed)
    else:
        train_df, remainder = train_test_split(df, train_size=train_ratio, random_state=seed, shuffle=True)

    # Split remainder 50/50 → cal / test
    if len(remainder) >= 2:
        cal_df, test_df = train_test_split(remainder, train_size=0.5, random_state=seed + 1, shuffle=True)
    else:
        cal_df, test_df = remainder, remainder

    train_df.to_csv(f"{base_name}_train.csv", index=False)
    cal_df.to_csv(  f"{base_name}_cal.csv",   index=False)
    test_df.to_csv( f"{base_name}_test.csv",  index=False)
    print(f"3-way split {base_name}: {len(train_df)} train / {len(cal_df)} cal / {len(test_df)} test")
    return train_df, cal_df, test_df


def split_and_save_data(df, base_name, train_ratio=0.9, seed=42, group_cols=None):
    """Split data into train/test and save both."""
    from sklearn.model_selection import train_test_split
    
    if group_cols:
        # Group-aware splitting for VWC data
        train_dfs, test_dfs = [], []
        for group_vals, group_df in df.groupby(group_cols):
            if len(group_df) >= 2:
                train_part, test_part = train_test_split(
                    group_df, train_size=train_ratio, random_state=seed, shuffle=True
                )
                train_dfs.append(train_part)
                test_dfs.append(test_part)
            else:
                train_dfs.append(group_df)
        
        train_df = pd.concat(train_dfs, ignore_index=True)
        test_df = pd.concat(test_dfs, ignore_index=True) if test_dfs else train_df.sample(frac=0.1, random_state=seed)
    else:
        # Simple random split
        train_df, test_df = train_test_split(df, train_size=train_ratio, random_state=seed, shuffle=True)
    
    # Save both
    train_df.to_csv(f"{base_name}_train.csv", index=False)
    test_df.to_csv(f"{base_name}_test.csv", index=False)
    
    print(f"Split {base_name}: {len(train_df)} train, {len(test_df)} test")
    return train_df, test_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess wet soil data")
    parser.add_argument("--train_split", type=float, default=0.9, help="Training split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--split", action="store_true", help="Create train/test splits")
    parser.add_argument("--three_way_split", action="store_true",
                        help="Produce train/cal/test (80/10/10) instead of train/test")

    args = parser.parse_args()

    # Generate the processed data
    df = prepare_wet_soil_data()
    df.to_csv("processed_wet_soil_data.csv", index=False)
    print(f"Saved {len(df)} rows to processed_wet_soil_data.csv")

    # Create splits if requested
    if args.three_way_split:
        three_way_split_and_save(
            df, "processed_wet_soil_data",
            train_ratio=args.train_split if args.train_split != 0.9 else 0.8,
            seed=args.seed,
            group_cols=["vwc", "distance"],
        )
    elif args.split:
        split_and_save_data(
            df, "processed_wet_soil_data",
            train_ratio=args.train_split,
            seed=args.seed,
            group_cols=["vwc", "distance"],
        )
    
    print(f"Columns: {list(df.columns)}")
    print(f"VWC range: {df['vwc'].min():.2f} - {df['vwc'].max():.2f}")