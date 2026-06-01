import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from backend.feature_engineering import data_manager as dm

def prepare_baseline_data():
    _data_root = Path(__file__).parent.parent.parent / "data"
    raw_df = dm.load_measurements(
        str(_data_root / "02-Distance-Soil"),
        False
    )
    raw_df = pd.concat([raw_df], ignore_index=True)

    # Slightly more lenient power filtering
    raw_df = raw_df[np.abs(raw_df['power_dbm'] - 29.0) < 0.15].copy()
    
    # Far-field filtering (keep same)
    D_ant = 0.2591
    f_center = ((865.7 + 867.5)/2) * 1000000
    c = 3e8
    wavelength = c / f_center
    far_field_threshold = 2 * wavelength
    raw_df = raw_df[raw_df['distance'] >= far_field_threshold].copy()
    
    # Filter for target tag
    TAG_ID = "000833b2ddd9014000000000"
    BIN_D = 0.0005  # CHANGE: Much finer binning (0.5mm instead of 1mm)
    df0 = raw_df[raw_df["EPC"] == TAG_ID].copy()
    df0["distance_bin"] = (df0["distance"] / BIN_D).round() * BIN_D
    
    # CHANGE: Keep frequencies separate instead of aggregating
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
    
    # CHANGE: Allow single measurements
    df = df[df["n"] >= 1].reset_index(drop=True)
    
    # CHANGE: Better handling for single measurements
    SEM_FLOOR_DB = 0.5
    df["sigma_obs_emp"] = df["rssi_sem"].fillna(SEM_FLOOR_DB).clip(lower=SEM_FLOOR_DB)
    
    # For single measurements, use a reasonable default uncertainty
    df.loc[df["n"] == 1, "sigma_obs_emp"] = 1.0
    
    # Add required columns
    df['depth'] = 0.0
    
    # Filter for antenna 2 (or expand this)
    df_ant2 = df[df['antenna'] == 2].reset_index(drop=True)
    
    return df_ant2


def three_way_split_and_save(df, base_name, train_ratio=0.8, seed=42, group_cols=None):
    """Stratified 80/10/10 train/cal/test split."""
    from sklearn.model_selection import train_test_split
    if group_cols:
        train_dfs, rem_dfs = [], []
        for _, group_df in df.groupby(group_cols):
            if len(group_df) >= 3:
                tr, rem = train_test_split(group_df, train_size=train_ratio, random_state=seed, shuffle=True)
                train_dfs.append(tr); rem_dfs.append(rem)
            else:
                train_dfs.append(group_df)
        train_df  = pd.concat(train_dfs, ignore_index=True)
        remainder = pd.concat(rem_dfs,   ignore_index=True) if rem_dfs else train_df.sample(frac=0, random_state=seed)
    else:
        train_df, remainder = train_test_split(df, train_size=train_ratio, random_state=seed, shuffle=True)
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
    
    parser = argparse.ArgumentParser(description="Preprocess baseline dry soil data")
    parser.add_argument("--train_split", type=float, default=0.9, help="Training split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--split", action="store_true", help="Create train/test splits")
    parser.add_argument("--three_way_split", action="store_true",
                        help="Produce train/cal/test (80/10/10) instead of train/test")

    args = parser.parse_args()

    df = prepare_baseline_data()
    df.to_csv("processed_dry_soil_data.csv", index=False)
    print(f"Saved {len(df)} rows to processed_dry_soil_data.csv")

    if args.three_way_split:
        three_way_split_and_save(
            df, "processed_dry_soil_data",
            train_ratio=args.train_split if args.train_split != 0.9 else 0.8,
            seed=args.seed,
            group_cols=["distance", "power_dbm"],
        )
    elif args.split:
        split_and_save_data(
            df, "processed_dry_soil_data",
            train_ratio=args.train_split,
            seed=args.seed,
            group_cols=["distance", "power_dbm"],
        )
    
    print(f"Columns: {list(df.columns)}")
    print(f"Sample of aggregated measurements per point: {df['n'].describe()}")
