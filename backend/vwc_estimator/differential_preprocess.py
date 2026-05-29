import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from backend.feature_engineering import data_manager as dm

from style import style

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

def get_ieee_colors_and_markers():
    """IEEE-style color palette with distinct markers for accessibility"""
    # Professional IEEE color palette (colorblind-friendly)
    colors = [
        '#1f77b4',  # Blue
        '#ff7f0e',  # Orange  
        '#2ca02c',  # Green
        '#d62728',  # Red
        '#9467bd',  # Purple
        '#8c564b',  # Brown
        '#e377c2',  # Pink
        '#7f7f7f',  # Gray
        '#bcbd22',  # Olive
        '#17becf'   # Cyan
    ]
    
    # Distinct markers for each series
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    
    return colors, markers

def _savefig(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close()


import matplotlib.pyplot as plt
from pathlib import Path

def plot_differential_diagnostics(df, out_dir, prefix):
    """
    Save differential diagnostics with consistent layout for paper figures.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if df.empty or 'distance' not in df.columns or 'delta_rssi_signed' not in df.columns:
        return

    colors, markers = get_ieee_colors_and_markers()

    def save_current_figure(path):
        plt.savefig(path, dpi=600, bbox_inches='tight', pad_inches=0.02)
        plt.close()

    def style_axes(ax, xlabel, ylabel, add_legend=False, legend_ncol=1):
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.set_aspect('auto')
        if add_legend:
            ax.legend(
                ncol=legend_ncol,
                frameon=True,
                fancybox=True,
                shadow=False,
                loc='best',
                fontsize=8
            )

    # ---------------------------------------------------------
    # Signed differential RSSI vs distance
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))

    if 'vwc' in df.columns:
        for i, (vwc, g) in enumerate(sorted(df.groupby('vwc'), key=lambda x: x[0])):
            color = colors[i % len(colors)]
            marker = markers[i % len(markers)]
            ax.scatter(
                g['distance'], g['delta_rssi_signed'],
                s=36, alpha=0.75, color=color, marker=marker,
                edgecolors='white', linewidth=0.4,
                label=fr'VWC {vwc}\%'
            )
        add_legend = True
    else:
        ax.scatter(
            df['distance'], df['delta_rssi_signed'],
            s=36, alpha=0.75, color=colors[0], marker=markers[0],
            edgecolors='white', linewidth=0.4
        )
        add_legend = False

    ax.axhline(0.0, linestyle='--', linewidth=1.2, color='k', alpha=0.7)
    style_axes(ax, 'Distance [m]', 'Signed differential RSSI [dB]',
               add_legend=add_legend, legend_ncol=3)
    save_current_figure(out_dir / f'{prefix}_signed_delta_vs_distance.pdf')

    # ---------------------------------------------------------
    # Absolute differential RSSI vs distance
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))

    if 'vwc' in df.columns:
        for i, (vwc, g) in enumerate(sorted(df.groupby('vwc'), key=lambda x: x[0])):
            color = colors[i % len(colors)]
            marker = markers[i % len(markers)]
            ax.scatter(
                g['distance'], g['delta_rssi'],
                s=36, alpha=0.75, color=color, marker=marker,
                edgecolors='white', linewidth=0.4,
                label=fr'VWC {vwc}\%'
            )
        add_legend = True
    else:
        ax.scatter(
            df['distance'], df['delta_rssi'],
            s=36, alpha=0.75, color=colors[0], marker=markers[0],
            edgecolors='white', linewidth=0.4
        )
        add_legend = False

    style_axes(ax, 'Distance [m]', r'$|\Delta \mathrm{RSSI}|$ [dB]',
               add_legend=add_legend, legend_ncol=3)
    save_current_figure(out_dir / f'{prefix}_abs_delta_vs_distance.pdf')

    # ---------------------------------------------------------
    # Histogram of signed differential values
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df['delta_rssi_signed'].to_numpy(), bins=40, alpha=0.8)
    ax.axvline(0.0, linestyle='--', linewidth=1.0, color='k')
    style_axes(ax, 'Signed differential RSSI [dB]', 'Count', add_legend=False)
    save_current_figure(out_dir / f'{prefix}_signed_delta_hist.pdf')

    # ---------------------------------------------------------
    # Median trend by distance and VWC
    # ---------------------------------------------------------
    if 'vwc' in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        med = df.groupby(['vwc', 'distance'], as_index=False)['delta_rssi'].median()

        for i, (vwc, g) in enumerate(sorted(med.groupby('vwc'), key=lambda x: x[0])):
            g = g.sort_values('distance')
            color = colors[i % len(colors)]
            marker = markers[i % len(markers)]
            ax.plot(
                g['distance'], g['delta_rssi'],
                marker=marker, linewidth=2.0, markersize=6,
                color=color, markerfacecolor=color,
                markeredgecolor='white', markeredgewidth=0.8,
                label=fr'VWC {vwc}\%', alpha=0.9
            )

        style_axes(ax, 'Distance [m]', r'Median $|\Delta \mathrm{RSSI}|$ [dB]',
                   add_legend=True, legend_ncol=1)
        save_current_figure(out_dir / f'{prefix}_median_abs_delta_by_vwc.pdf')

    if 'vwc' in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))

        med_dry = df.groupby('distance', as_index=False)['delta_rssi'].median()
        med_dry = med_dry.sort_values('distance')

        ax.plot(
            med_dry['distance'],
            med_dry['delta_rssi'],
            marker='o',
            linewidth=2.0,
            markersize=6,
            color=colors[0],
            markerfacecolor=colors[0],
            markeredgecolor='white',
            markeredgewidth=0.8,
            alpha=0.9
        )

        style_axes(ax, 'Distance [m]', r'Median $|\Delta \mathrm{RSSI}|$ [dB]', add_legend=False)
        save_current_figure(out_dir / f'{prefix}_median_dry_abs_delta_by_distance.pdf')

def process_tag_data(raw_df, tag_id, depth_cm, bin_d=0.001):
    """Process data for a single tag at a specific depth."""
    # Filter for this tag
    df_tag = raw_df[raw_df["EPC"] == tag_id].copy()
    
    if df_tag.empty:
        print(f"Warning: No data found for tag {tag_id}")
        return pd.DataFrame()
    
    # Add depth and binning
    df_tag["depth"] = depth_cm / 100.0  # Convert to meters
    df_tag["distance_bin"] = (df_tag["distance"] / bin_d).round() * bin_d
    
    # Check if this is meaningful VWC data (not just zeros from dry soil)
    has_vwc = "vwc" in df_tag.columns
    meaningful_vwc = has_vwc and (df_tag["vwc"].max() > 0.01)  # More than just measurement noise
    
    print(f"[DEBUG] Original data has VWC: {has_vwc}")
    print(f"[DEBUG] Meaningful VWC data: {meaningful_vwc}")
    if has_vwc:
        print(f"[DEBUG] VWC range: {df_tag['vwc'].min():.3f} to {df_tag['vwc'].max():.3f}")
    
    # Aggregate by measurement conditions (include VWC only if it's meaningful)
    agg_cols = ["distance_bin", "antenna", "power_dbm", "frequencyMHz"]
    if meaningful_vwc:
        agg_cols.append("vwc")
    
    # Aggregation functions
    agg_dict = {
        "rssi": ["mean", "std", "count"],
        "distance": "first", 
        "depth": "first",
        "lambda": "first"
    }
    
    # Add VWC aggregation if meaningful
    if meaningful_vwc:
        agg_dict["vwc"] = "mean"
    
    df_agg = df_tag.groupby(agg_cols).agg(agg_dict).reset_index()
    
    # DEBUG: Check what pandas actually created
    print(f"[DEBUG] df_agg.columns after groupby: {list(df_agg.columns)}")
    print(f"[DEBUG] df_agg.columns length: {len(df_agg.columns)}")
    
    # SAFE FIX: Use pandas' automatic flattening
    # First, flatten multi-level column names
    if isinstance(df_agg.columns, pd.MultiIndex):
        # Flatten the MultiIndex columns
        flat_cols = []
        for col in df_agg.columns:
            if col[1] == '':  # This is a groupby column (no aggregation)
                flat_cols.append(col[0])
            else:  # This is an aggregated column
                if col[0] == 'rssi':
                    if col[1] == 'mean':
                        flat_cols.append('rssi_mean')
                    elif col[1] == 'std':
                        flat_cols.append('rssi_std') 
                    elif col[1] == 'count':
                        flat_cols.append('n_measurements')
                elif col[1] == 'first':
                    flat_cols.append(col[0])
                elif col[1] == 'mean' and col[0] == 'vwc':
                    flat_cols.append('vwc')
                else:
                    flat_cols.append(f"{col[0]}_{col[1]}")
        
        df_agg.columns = flat_cols

    df_agg = df_agg.loc[:, ~df_agg.columns.duplicated()]
    
    print(f"[DEBUG] Final columns: {list(df_agg.columns)}")
    
    # FIX: Only process VWC if it's meaningful (not dry soil zeros)
    if meaningful_vwc and 'vwc' in df_agg.columns:
        print(f"[DEBUG] Processing VWC data (wet soil)")
        print(f"[DEBUG] VWC sample values: {df_agg['vwc'].head().tolist()}")
        
        # Convert fractional VWC to percentage if needed
        if df_agg['vwc'].max() <= 1.0:
            df_agg['vwc'] = df_agg['vwc'] * 100
        
        # Map to experimental levels
        experimental_levels = [4, 8, 12, 16, 20]
        df_agg['vwc'] = map_vwc_to_experimental_levels(df_agg['vwc'].values, experimental_levels)
        
        print(f"[DEBUG] Final VWC levels: {sorted(df_agg['vwc'].unique())}")
        
    elif has_vwc and not meaningful_vwc:
        print(f"[DEBUG] Skipping VWC processing (dry soil - all zeros)")
        # For dry soil, just set a consistent VWC value if the column exists
        if 'vwc' in df_agg.columns:
            df_agg['vwc'] = 0  # Keep as 0 for dry soil
    
    # Add empirical noise estimate
    df_agg["sigma_obs_emp"] = np.maximum(
        df_agg["rssi_std"] / np.sqrt(np.maximum(df_agg["n_measurements"], 1)),
        0.1  # Minimum empirical noise floor
    )
    
    # Add tag metadata
    df_agg["tag_id"] = tag_id
    df_agg["tag_depth"] = depth_cm
    
    print(f"[INFO] Processed tag {tag_id} (depth={depth_cm}cm): {len(df_agg)} measurement groups")
    
    return df_agg

def prepare_differential_dry_data():
    """
    Prepare differential RSSI data for dry soil calibration.
    Uses two tags at different depths from the distance-vs-soil dataset.
    """
    print("[INFO] Loading dry soil distance dataset...")
    
    # Load dry soil data
    raw_dry_df = dm.load_measurements(
        r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/02-Distance-Soil", 
        False
    )

    raw_dry_df = raw_dry_df[np.abs(raw_dry_df['power_dbm'] - 29.0) < 0.1].copy()
    
    # Far-field filtering
    D_ant = 0.2591  # Antenna separation 
    f_center = ((865.7 + 867.5)/2) * 1000000  # Hz
    c = 3e8
    wavelength = c / f_center
    far_field_threshold = 2 * wavelength
    
    raw_dry_df = raw_dry_df[raw_dry_df['distance'] >= far_field_threshold].copy()
    
    print(f"[INFO] After far-field filtering: {len(raw_dry_df)} measurements")
    
    # Define tag pairs with depths
    TAG_SHALLOW = "000833b2ddd9014000000000"  # Shallow tag
    TAG_DEEP    = "000a33b2ddd9014000000000"     # Deep tag 
    
    DEPTH_SHALLOW = 15  # cm
    DEPTH_DEEP    = 25  # cm
    
    print(f"[INFO] Processing tag pair: {TAG_SHALLOW} (depth={DEPTH_SHALLOW}cm) vs {TAG_DEEP} (depth={DEPTH_DEEP}cm)")
    
    # Process each tag
    df_shallow = process_tag_data(raw_dry_df, TAG_SHALLOW, DEPTH_SHALLOW)
    df_deep    = process_tag_data(raw_dry_df, TAG_DEEP, DEPTH_DEEP)
    
    if df_shallow.empty or df_deep.empty:
        raise ValueError(f"No data for one or both tags. Shallow: {len(df_shallow)}, Deep: {len(df_deep)}")
    
    print(f"[INFO] Processed data - Shallow: {len(df_shallow)} points, Deep: {len(df_deep)} points")
    
    # Merge on matching measurement conditions
    merge_cols = ["distance", "antenna", "power_dbm", "frequencyMHz"]

    # Debug: Check what columns actually exist before merge
    print(f"[DEBUG] Shallow columns: {df_shallow.columns.tolist()}")
    print(f"[DEBUG] Deep columns: {df_deep.columns.tolist()}")
    print(f"[DEBUG] Merge columns: {merge_cols}")
    
    df_diff = df_shallow.merge(
        df_deep, 
        on=merge_cols, 
        suffixes=("_shallow", "_deep"),
        how="inner"
    )

    # Debug: Check merge results
    print(f"[DEBUG] After merge columns: {df_diff.columns.tolist()}")
    print(f"[INFO] Matched pairs: {len(df_diff)} differential measurements")
    
    if df_diff.empty:
        raise ValueError("No matching measurement conditions between tags!")
    
    print(f"[INFO] Matched pairs: {len(df_diff)} differential measurements")
    
   # **FIX**: Use the correct column names after merge
    # Check which RSSI columns actually exist
    rssi_shallow_col = None
    rssi_deep_col = None
    
    for col in df_diff.columns:
        if 'rssi_mean' in col and 'shallow' in col:
            rssi_shallow_col = col
        elif 'rssi_mean' in col and 'deep' in col:
            rssi_deep_col = col
    
    if rssi_shallow_col is None or rssi_deep_col is None:
        print(f"[ERROR] Could not find RSSI columns after merge")
        print(f"[ERROR] Available columns: {df_diff.columns.tolist()}")
        raise ValueError("Missing RSSI columns after merge")
    
    print(f"[DEBUG] Using RSSI columns: {rssi_shallow_col} - {rssi_deep_col}")
    
    # Calculate differential RSSI.
    # We keep the signed version for diagnostics, but use the absolute magnitude as the
    # training target to avoid sign-mismatch pathologies between measurements and the
    # attenuation-only differential model.
    df_diff["delta_rssi_signed"] = df_diff[rssi_shallow_col] - df_diff[rssi_deep_col]
    df_diff["delta_rssi"] = np.abs(df_diff["delta_rssi_signed"])
    
    # Calculate combined empirical uncertainty
    sigma_shallow_col = rssi_shallow_col.replace('rssi_mean', 'sigma_obs_emp')
    sigma_deep_col = rssi_deep_col.replace('rssi_mean', 'sigma_obs_emp') 
    
    df_diff["sigma_delta_emp"] = np.sqrt(
        df_diff[sigma_shallow_col]**2 + df_diff[sigma_deep_col]**2
    )
    
    # FIX: Use the actual column names after merge (with suffixes)
    essential_cols = [
        "distance", "antenna", "power_dbm", "frequencyMHz", 
        "lambda_shallow",  # Changed from "lambda"
        "delta_rssi", "delta_rssi_signed", "sigma_delta_emp"
    ]
    
    # Add depth difference
    df_diff["depth_diff"] = df_diff["tag_depth_deep"] - df_diff["tag_depth_shallow"] 
    essential_cols.append("depth_diff")
    
    # Select and clean final columns
    df_final = df_diff[essential_cols].copy()
    
    # FIX: Rename lambda_shallow back to lambda for consistency
    df_final = df_final.rename(columns={"lambda_shallow": "lambda"})
    
    print(f"[INFO] Final differential dry data: {len(df_final)} measurements")
    print(f"[INFO] Delta RSSI range: {df_final['delta_rssi'].min():.2f} to {df_final['delta_rssi'].max():.2f} dB")
    
    return df_final


def prepare_differential_wet_data():
    """
    Prepare differential RSSI data for wet soil (VWC) estimation.
    Uses two tags at different depths from VWC datasets.
    """
    print("[INFO] Loading VWC datasets...")
    
    # Load VWC datasets
    raw_df4 = dm.load_measurements(
        r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/03-VWC-04", False)
    raw_df8 = dm.load_measurements(
        r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/04-VWC-08", False)
    raw_df12 = dm.load_measurements(
        r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/05-VWC-12", False)
    raw_df16 = dm.load_measurements(
        r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/06-VWC-16", False)
    raw_df20 = dm.load_measurements(r"/home/nedal/Desktop/RFID/Indirect-Sensor/Indirect-Soil-Moisture-RFID-Sensor/data/07-VWC-20", False)
    
    # Combine all VWC data
    raw_wet_df = pd.concat([raw_df4, raw_df8, raw_df12, raw_df16, raw_df20], ignore_index=True)

    raw_wet_df = raw_wet_df[np.abs(raw_wet_df['power_dbm'] - 29.0) < 0.1].copy()
    
    print(f"[INFO] Combined VWC data: {len(raw_wet_df)} measurements")
    print(f"[INFO] VWC range: {raw_wet_df['vwc'].min():.1f}% to {raw_wet_df['vwc'].max():.1f}%")
    
    # Same tag configuration as dry soil
    TAG_SHALLOW = "000833b2ddd9014000000000"
    TAG_DEEP    = "000a33b2ddd9014000000000"
    
    DEPTH_SHALLOW = 15  # cm  
    DEPTH_DEEP    = 25  # cm
    
    # Process each tag
    df_shallow = process_tag_data(raw_wet_df, TAG_SHALLOW, DEPTH_SHALLOW)
    df_deep = process_tag_data(raw_wet_df, TAG_DEEP, DEPTH_DEEP)
    
    if df_shallow.empty or df_deep.empty:
        raise ValueError(f"No VWC data for one or both tags. Shallow: {len(df_shallow)}, Deep: {len(df_deep)}")
    
    print(f"[INFO] Processed VWC data - Shallow: {len(df_shallow)} points, Deep: {len(df_deep)} points")
    
    # Merge on measurement conditions including VWC
    merge_cols = ["distance", "antenna", "power_dbm", "frequencyMHz", "vwc"]
    
    df_diff = df_shallow.merge(
        df_deep,
        on=merge_cols,
        suffixes=("_shallow", "_deep"), 
        how="inner"
    )

    print(f"[INFO] Matched VWC pairs: {len(df_diff)} differential measurements")
    
    if df_diff.empty:
        raise ValueError("No matching VWC measurement conditions between tags!")
    
    rssi_shallow_col = None
    rssi_deep_col = None
    
    for col in df_diff.columns:
        if 'rssi_mean' in col and 'shallow' in col:
            rssi_shallow_col = col
        elif 'rssi_mean' in col and 'deep' in col:
            rssi_deep_col = col
    
    if rssi_shallow_col is None or rssi_deep_col is None:
        print(f"[ERROR] Could not find RSSI columns after merge")
        print(f"[ERROR] Available columns: {df_diff.columns.tolist()}")
        raise ValueError("Missing RSSI columns after merge")
    
    print(f"[DEBUG] Using RSSI columns: {rssi_shallow_col} - {rssi_deep_col}")
    
    # Calculate differential RSSI.
    # We keep the signed version for diagnostics, but use the absolute magnitude as the
    # training target to avoid sign-mismatch pathologies between measurements and the
    # attenuation-only differential model.
    df_diff["delta_rssi_signed"] = df_diff[rssi_shallow_col] - df_diff[rssi_deep_col]
    df_diff["delta_rssi"] = np.abs(df_diff["delta_rssi_signed"])
    
    # Calculate combined empirical uncertainty
    sigma_shallow_col = rssi_shallow_col.replace('rssi_mean', 'sigma_obs_emp')
    sigma_deep_col = rssi_deep_col.replace('rssi_mean', 'sigma_obs_emp') 
    
    df_diff["sigma_delta_emp"] = np.sqrt(
        df_diff[sigma_shallow_col]**2 + df_diff[sigma_deep_col]**2
    )
    
    # **COPY THE SAME COLUMN SELECTION LOGIC FROM DRY DATA**
    essential_cols = [
        "distance", "antenna", "power_dbm", "frequencyMHz", 
        "vwc",  # Keep VWC for wet data
        "lambda_shallow",  # Use suffixed name
        "delta_rssi", "delta_rssi_signed", "sigma_delta_emp"
    ]
    
    # Add depth difference
    df_diff["depth_diff"] = df_diff["tag_depth_deep"] - df_diff["tag_depth_shallow"] 
    essential_cols.append("depth_diff")
    
    # Select and clean final columns
    df_final = df_diff[essential_cols].copy()
    
    # Rename lambda_shallow back to lambda for consistency
    df_final = df_final.rename(columns={"lambda_shallow": "lambda"})
    
    # Add validation
    df_final = validate_vwc_levels(df_final)
    
    print(f"[INFO] Final differential wet data: {len(df_final)} measurements")
    print(f"[INFO] Delta RSSI range: {df_final['delta_rssi'].min():.2f} to {df_final['delta_rssi'].max():.2f} dB")
    
    return df_final

# ...existing code...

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
    
    parser = argparse.ArgumentParser(description="Preprocess differential data")
    parser.add_argument("--mode", choices=["dry", "wet", "both"], default="both", 
                       help="Which dataset to process")
    parser.add_argument("--out_dir", default=".", help="Output directory")
    parser.add_argument("--train_split", type=float, default=0.9, help="Training split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--split", action="store_true", help="Create train/test splits")
    
    args = parser.parse_args()
    
    # Process based on mode
    if args.mode in ["dry", "both"]:
        print("Processing differential dry data...")
        df_dry = prepare_differential_dry_data()
        plot_differential_diagnostics(df_dry, Path(args.out_dir), "differential_dry")
        df_dry.to_csv("processed_differential_dry_data.csv", index=False)
        print(f"Saved {len(df_dry)} rows to processed_differential_dry_data.csv")
        
        if args.split:
            train_df, test_df = split_and_save_data(
                df_dry, "processed_differential_dry_data", 
                train_ratio=args.train_split, 
                seed=args.seed,
                group_cols=["distance"]  # Group by distance for dry data
            )
    
    if args.mode in ["wet", "both"]:
        print("Processing differential wet data...")
        df_wet = prepare_differential_wet_data()
        plot_differential_diagnostics(df_wet, Path(args.out_dir), "differential_wet")
        df_wet.to_csv("processed_differential_wet_data.csv", index=False)
        print(f"Saved {len(df_wet)} rows to processed_differential_wet_data.csv")
        
        if args.split:
            train_df, test_df = split_and_save_data(
                df_wet, "processed_differential_wet_data", 
                train_ratio=args.train_split, 
                seed=args.seed,
                group_cols=["vwc", "distance"]  # Group by VWC level and distance
            )
    
    print("Differential preprocessing completed!")