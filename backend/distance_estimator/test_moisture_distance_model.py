# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Test file for training and validating the moisture-aware distance estimation model.                                                 #
# This script loads multi-moisture datasets, trains the PPE_NN model, and evaluates performance across different moisture levels.     #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- PATH DIRECTORY ---------------------------------------------------------- #
import sys                                                                                                                            #
import os                                                                                                                             #                                             
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))                                                                     #                              
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import torch                                                                     # For building and training neural networks.         #
import numpy                            as np                                    # For numerical computations and tensor operations.  #
import pandas                           as pd                                    # For data manipulation.                             #
import matplotlib.pyplot                as plt                                   # For plotting results.                              #
import seaborn                          as sns                                   # For data visualization.                            #
import feature_engineering.data_manager as dm                                    # Custom data loading module.                        #
from sklearn.metrics import mean_squared_error, mean_absolute_error              # Metrics for model evaluation.                      #
from ppe_nn_distance import build_snapshot_features, train_distance_net, PPE_NN  # Custom PPE_NN model and training functions.        #
# =================================================================================================================================== #


# ==================================================================================================================================== #
# --------------------------------------------------- VWC COLUMN ADDITION FUNCTION --------------------------------------------------- #
def add_vwc_column(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """
    Add VWC (Volumetric Water Content) column based on dataset name.
    
    Parameters:
        - df           [pd.DataFrame] : Input dataframe
        - dataset_name [str]          : Name of the dataset to determine VWC level
    
    Returns:
        - pd.DataFrame: DataFrame with added 'moist' column
    """
    df = df.copy()
    
    # Extract VWC level from dataset name
    vwc_mapping = {
        "02-Distance-Soil": 0.00,  # 0% moisture
        "03-VWC-04": 0.04,         # 4% moisture  
        "04-VWC-08": 0.08,         # 8% moisture
        "05-VWC-12": 0.12,         # 12% moisture
        "06-VWC-16": 0.16,         # 16% moisture
        "07-VWC-20": 0.20,         # 20% moisture
    }
    
    # Add moisture level
    if dataset_name in vwc_mapping:
        df['moist'] = vwc_mapping[dataset_name]
    else:
        print(f"Warning: Unknown dataset {dataset_name}, setting moisture to 0.0")
        df['moist'] = 0.0
    
    return df
# ==================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- DATA LOADING ------------------------------------------------------------ #
def load_multi_moisture_data(base_path: str = "../data") -> pd.DataFrame:
    """
    Load and combine all moisture datasets.
    
    Parameters:
        - base_path [str]: Base path to data directory
        
    Returns:
        - pd.DataFrame: Combined dataset with all moisture levels
    """
    print("Loading multi-moisture datasets...")
    
    # Load individual datasets
    datasets = [
        ("02-Distance-Soil", f"{base_path}/02-Distance-Soil"),
        ("03-VWC-04", f"{base_path}/03-VWC-04"),
        ("04-VWC-08", f"{base_path}/04-VWC-08"),
        ("05-VWC-12", f"{base_path}/05-VWC-12"),
        ("06-VWC-16", f"{base_path}/06-VWC-16"),
        ("07-VWC-20", f"{base_path}/07-VWC-20"),
    ]
    
    dataframes = []
    for dataset_name, data_path in datasets:
        if os.path.exists(data_path):
            print(f"Loading {dataset_name}...")
            raw_df = dm.load_measurements(data_path, False)
            raw_df = add_vwc_column(raw_df, dataset_name)
            dataframes.append(raw_df)
            print(f"  - Loaded {len(raw_df)} measurements with moisture level {raw_df['moist'].iloc[0]:.2f}")
        else:
            print(f"Warning: Path {data_path} does not exist, skipping {dataset_name}")
    
    if not dataframes:
        raise ValueError("No datasets were loaded. Check your data paths.")
    
    # Combine all datasets
    combined_df = pd.concat(dataframes, ignore_index=True)
    print(f"\nCombined dataset: {len(combined_df)} total measurements")
    print(f"Moisture levels: {sorted(combined_df['moist'].unique())}")
    
    return combined_df
# =================================================================================================================================== #


# =================================================================================================================================== #
# -------------------------------------------------------- DATA PREPROCESSING ------------------------------------------------------- #
def preprocess_data(raw_df: pd.DataFrame, tag_id: str = "000833b2ddd9014000000000") -> pd.DataFrame:
    """
    Preprocess the raw data: filter power, far-field, and tag.
    
    Parameters:
        - raw_df [pd.DataFrame] : Raw combined dataset
        - tag_id [str]          : Target tag ID to filter
        
    Returns:
        - pd.DataFrame: Preprocessed dataset
    """
    print("\nPreprocessing data...")
    
    # Filter to 29 dBm power
    df = raw_df[np.abs(raw_df['power_dbm'] - 29.0) < 0.1].copy()
    print(f"After power filtering (29 dBm): {len(df)} measurements")
    
    # Far-field filtering
    f_center   = ((865.7 + 867.5)/2) * 1000000  # Center frequency [Hz]
    c          = 3e8                            # Speed of light [m/s]
    wavelength = c / f_center
    far_field_threshold = 2 * wavelength
    
    df = df[df['distance'] >= far_field_threshold].copy()
    print(f"After far-field filtering (>= {far_field_threshold:.3f}m): {len(df)} measurements")
    
    # Filter by tag ID
    df = df[df["EPC"] == tag_id].copy()
    print(f"After tag filtering ({tag_id}): {len(df)} measurements")
    
    # Show distribution by moisture level
    moisture_dist = df.groupby('moist')['distance'].agg(['count', 'min', 'max']).reset_index()
    print(f"\nDistribution by moisture level:")
    print(moisture_dist)
    
    return df
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- MODEL EVALUATION -------------------------------------------------------- #
def evaluate_model_by_moisture(model, scaler, features_df, feature_cols):
    """
    Evaluate model performance across different moisture levels.
    
    Parameters:
        - model        [Torch.Model]  : Trained PPE_NN model
        - scaler       [Torch.Scaler] : Feature scaler dictionary
        - features_df  [pd.Dataframe] : Features dataframe
        - feature_cols [list]         : List of feature column names
    """
    print("\n" + "="*80)
    print("MODEL EVALUATION BY MOISTURE LEVEL")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    results = []
    
    # Evaluate on each moisture level
    moisture_levels = sorted(features_df['moist'].unique()) if 'moist' in features_df.columns else [None]
    
    for moisture in moisture_levels:
        if moisture is not None:
            subset = features_df[features_df['moist'] == moisture].copy()
            print(f"\nMoisture Level: {moisture:.2f} ({moisture*100:.0f}%)")
        else:
            subset = features_df.copy()
            print(f"\nAll Data (No Moisture Info)")
        
        if len(subset) == 0:
            print("  No data available")
            continue
        
        # Extract features and targets
        X = subset[feature_cols].values
        y_true = subset['distance'].values
        
        # Standardize features
        X_std = (X - scaler['mean']) / scaler['std']
        
        # Predict
        with torch.no_grad():
            X_tensor   = torch.from_numpy(X_std.astype(np.float32)).to(device)
            y_pred_log = model(X_tensor).cpu().numpy().squeeze()
            y_pred     = np.exp(y_pred_log) - scaler['log_offset']
        
        # Calculate metrics
        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # Calculate percentage errors
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        print(f"  Samples: {len(subset)}")
        print(f"  Distance range: {y_true.min():.2f}m - {y_true.max():.2f}m")
        print(f"  MAE:  {mae:.4f}m")
        print(f"  RMSE: {rmse:.4f}m") 
        print(f"  MAPE: {mape:.2f}%")
        
        results.append({
            'moisture': moisture if moisture is not None else 'all',
            'samples': len(subset),
            'min_distance': y_true.min(),
            'max_distance': y_true.max(),
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        })
    
    # Create summary table
    results_df = pd.DataFrame(results)
    print(f"\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(results_df.to_string(index=False, float_format='%.4f'))
    
    return results_df
# =================================================================================================================================== #


# =================================================================================================================================== #
# ----------------------------------------------------------- MAIN FUNCTION --------------------------------------------------------- #
def main():
    """
    Main function to train and evaluate the moisture-aware distance estimation model.
    """
    print("="*80)
    print("MOISTURE-AWARE DISTANCE ESTIMATION MODEL TEST")
    print("="*80)
    
    # Configuration
    TAG_ID = "000833b2ddd9014000000000"
    BASE_DATA_PATH = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data"  # Adjust this path as needed
    
    try:
        # STEP 1: Load and preprocess data
        raw_df = load_multi_moisture_data(BASE_DATA_PATH)
        processed_df = preprocess_data(raw_df, TAG_ID)
        
        if len(processed_df) == 0:
            raise ValueError("No data remaining after preprocessing")
        
        # STEP 2: Build features
        print("\nBuilding snapshot features...")
        features_df, feature_cols = build_snapshot_features(
            processed_df, 
            tag_filter=TAG_ID, 
            include_moisture_features=True
        )
        
        print(f"Built {len(features_df)} snapshots with {len(feature_cols)} features")
        
        # Show moisture-related features
        moisture_features = [col for col in feature_cols if 'moisture' in col]
        if moisture_features:
            print(f"Moisture features: {moisture_features}")
        
        # STEP 3: Prepare training data
        X = features_df[feature_cols].values
        y = features_df['distance'].values
        
        print(f"\nTraining data shape: X={X.shape}, y={y.shape}")
        print(f"Distance range: {y.min():.2f}m - {y.max():.2f}m")
        
        # STEP 4: Train model
        print("\nTraining moisture-aware distance estimation model...")
        print("This may take a few minutes...")
        
        model, scaler, metrics = train_distance_net(
            X, y, 
            num_epochs=10000,
            batch_size=64, 
            lr=1e-3, 
            weight_decay=1e-4,
            val_size=0.2, 
            test_size=0.15,
            log_offset=1e-3
        )
        
        print(f"\nOverall Training Results:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # STEP 5: Detailed evaluation by moisture level
        results_df = evaluate_model_by_moisture(model, scaler, features_df, feature_cols)
        
        # STEP 6: Save model and results
        save_path = "moisture_distance_model.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "feature_cols": feature_cols,
            "scaler": scaler,
            "metrics": metrics,
            "moisture_results": results_df.to_dict('records'),
            "tag_id": TAG_ID,
        }, save_path)
        
        print(f"\nModel saved to: {save_path}")
        
        # STEP 7: Create summary plot (if matplotlib available)
        try:
            plt.figure(figsize=(12, 8))
            
            # Plot 1: MAE vs Moisture Level
            plt.subplot(2, 2, 1)
            if 'moisture' in results_df.columns and results_df['moisture'].dtype != 'object':
                plt.plot(results_df['moisture'] * 100, results_df['mae'], 'bo-', linewidth=2, markersize=8)
                plt.xlabel('Moisture Level (%)')
                plt.ylabel('MAE (m)')
                plt.title('MAE vs Moisture Level')
                plt.grid(True, alpha=0.3)
            
            # Plot 2: RMSE vs Moisture Level  
            plt.subplot(2, 2, 2)
            if 'moisture' in results_df.columns and results_df['moisture'].dtype != 'object':
                plt.plot(results_df['moisture'] * 100, results_df['rmse'], 'ro-', linewidth=2, markersize=8)
                plt.xlabel('Moisture Level (%)')
                plt.ylabel('RMSE (m)')
                plt.title('RMSE vs Moisture Level')
                plt.grid(True, alpha=0.3)
            
            # Plot 3: Sample distribution
            plt.subplot(2, 2, 3)
            if 'moisture' in results_df.columns and results_df['moisture'].dtype != 'object':
                plt.bar(results_df['moisture'] * 100, results_df['samples'], alpha=0.7, color='green')
                plt.xlabel('Moisture Level (%)')
                plt.ylabel('Number of Samples')
                plt.title('Sample Distribution')
                plt.grid(True, alpha=0.3)
            
            # Plot 4: Error comparison
            plt.subplot(2, 2, 4)
            if 'moisture' in results_df.columns and results_df['moisture'].dtype != 'object':
                x = np.arange(len(results_df))
                width = 0.35
                plt.bar(x - width/2, results_df['mae'], width, label='MAE', alpha=0.7)
                plt.bar(x + width/2, results_df['rmse'], width, label='RMSE', alpha=0.7)
                plt.xlabel('Moisture Level')
                plt.ylabel('Error (m)')
                plt.title('MAE vs RMSE Comparison')
                plt.xticks(x, [f"{m*100:.0f}%" for m in results_df['moisture']])
                plt.legend()
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('moisture_model_evaluation.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"Evaluation plots saved to: moisture_model_evaluation.png")
            
        except ImportError:
            print("Matplotlib not available - skipping plots")
        except Exception as e:
            print(f"Error creating plots: {e}")
        
        print("\n" + "="*80)
        print("TESTING COMPLETE!")
        print("="*80)
        
        return model, scaler, metrics, results_df
        
    except Exception as e:
        print(f"\nError during testing: {e}")
        import traceback
        traceback.print_exc()
        return None
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- SCRIPT EXECUTION -------------------------------------------------------- #
if __name__ == "__main__":
    main()
# =================================================================================================================================== #