# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Comprehensive VWC-aware synthetic data test using ALL available datasets with detailed validation metrics.                          #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- PATH DIRECTORY ---------------------------------------------------------- #
import sys                                                                                                                            #
import os                                                                                                                             #                                             
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))                                                                     #                              
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import torch                                                                              # PyTorch deep learning library.            #
import json                                                                               # JSON handling.                            #
import traceback                                                                          # Error handling and traceback.             #
import numpy                              as np                                           # Numerical computing library.              #
import pandas                             as pd                                           # Data manipulation and analysis.           #
import matplotlib.pyplot                  as plt                                          # Data handling and plotting.               #
import seaborn                            as sns                                          # Data manipulation and visualization.      #
import data_generator                     as sdg                                          # Custom synthetic data generator module.   #
import data_validation                    as sdv                                          # Custom data validation module.            #
import feature_engineering.data_manager   as dm                                           # Custom data manager module.               #
import distance_estimator.ppe_nn_distance as ppe                                          # Custom PPE-NN module.                     #
from sklearn.metrics                      import mean_squared_error, mean_absolute_error  # Validation metrics.                       #   
from itertools                            import product                                  # Combinatorial functions.                  #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------- HELPER FUNCTIONS -------------------------------------------------------------- #
def make_json_serializable(obj):
    if isinstance(obj, dict):
        return {key: make_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (int, float, str)) or obj is None:
        return obj
    else:
        try:
            return str(obj)
        except:
            return str(type(obj))
# =================================================================================================================================== #


# =================================================================================================================================== #
# ----------------------------------------------------- MULTI-VWC DATA LOADING ------------------------------------------------------ #
def load_all_vwc_datasets(base_path: str = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data", 
                         tag_filter: str = "000833b2ddd9014000000000") -> pd.DataFrame:
    """
    Load all VWC datasets and combine them with proper VWC labeling.

    Parameters:
        - base_path  [str] : Base directory path where VWC datasets are stored.
        - tag_filter [str] : Specific tag ID to filter measurements.
    
    Returns:
        - combined_df  [pd.DataFrame] : Combined DataFrame of all VWC datasets with features.
        - feature_cols [list]         : List of feature column names.
        - dataset_info [list]         : List of dictionaries with dataset summary information.
    """
    
    # Define all your VWC datasets
    vwc_datasets = {
        "02-Distance-Soil": 0.00,                 # 0% VWC (dry soil)
        "03-VWC-04": 0.04,                        # 4% VWC
        "04-VWC-08": 0.08,                        # 8% VWC
        "05-VWC-12": 0.12,                        # 12% VWC
        "06-VWC-16": 0.16,                        # 16% VWC
        "07-VWC-20": 0.20,                        # 20% VWC
    }
    
    all_dataframes = []
    dataset_info   = []
    
    print("📁 Loading all VWC datasets...")
    
    for dataset_name, vwc_level in vwc_datasets.items():
        data_path = f"{base_path}/{dataset_name}"
        
        if os.path.exists(data_path):
            print(f"  Loading {dataset_name} (VWC: {vwc_level:.1%})...")
            try:
                # Load measurements
                measurements_df = dm.load_measurements(data_path, False)
                
                # Add VWC label
                measurements_df['vwc_level'] = vwc_level
                measurements_df['dataset_source'] = dataset_name
                
                # Build features for this dataset
                features_df, feature_cols = ppe.build_snapshot_features(
                    measurements_df, 
                    tag_filter=tag_filter,
                    group_by=None,
                    include_moisture_features=True
                )
                
                # Add VWC information to features
                features_df['vwc_level']      = vwc_level
                features_df['dataset_source'] = dataset_name
                
                all_dataframes.append(features_df)
                dataset_info.append({
                    'dataset': dataset_name,
                    'vwc_level': vwc_level,
                    'n_measurements': len(measurements_df),
                    'n_snapshots': len(features_df),
                    'distance_range': f"{features_df['distance'].min():.2f}-{features_df['distance'].max():.2f}m"
                })
                
                print(f"    ✓ Loaded {len(measurements_df)} measurements → {len(features_df)} snapshots")
                
            except Exception as e:
                print(f"    ❌ Error loading {dataset_name}: {e}")
                continue
        else:
            print(f"    ⚠️  Dataset not found: {data_path}")
    
    if not all_dataframes:
        raise FileNotFoundError("No VWC datasets found! Check your data path.")
    
    # Combine all datasets
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Print summary
    print(f"\n📊 Dataset Summary:")
    summary_df = pd.DataFrame(dataset_info)
    print(summary_df.to_string(index=False))
    
    print(f"\n🎯 Combined Dataset:")
    print(f"  Total snapshots: {len(combined_df)}")
    print(f"  VWC levels: {sorted(combined_df['vwc_level'].unique())}")
    print(f"  Distance range: {combined_df['distance'].min():.2f}-{combined_df['distance'].max():.2f}m")
    print(f"  Features: {len(feature_cols)}")
    
    return combined_df, feature_cols, dataset_info
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------- VWC-SPECIFIC ANALYSIS FUNCTIONS ----------------------------------------------- #
def analyze_vwc_distribution(df: pd.DataFrame):
    """
    Analyze distribution of samples across VWC levels.

    Parameters:
        - df [pd.DataFrame] : DataFrame containing VWC-labeled data.

    Returns:
        - vwc_dist [pd.DataFrame] : DataFrame summarizing sample counts and distance stats per VWC level.
    """
    print(f"\n📈 VWC Distribution Analysis:")
    
    vwc_dist = df.groupby('vwc_level').agg({
        'distance': ['count', 'mean', 'std', 'min', 'max'],
        'dataset_source': 'first'
    }).round(3)
    
    vwc_dist.columns = ['Count', 'Mean_Dist', 'Std_Dist', 'Min_Dist', 'Max_Dist', 'Dataset']
    print(vwc_dist.to_string())
    
    return vwc_dist

def test_vwc_aware_synthetic_generation(real_df: pd.DataFrame, feature_cols: list):
    """
    Test synthetic data generation using real VWC distribution.

    Parameters:
        - real_df      [pd.DataFrame] : Real data DataFrame with VWC labels.
        - feature_cols [list]         : List of feature column names.

    Returns:
        - synthetic_df [pd.DataFrame] : Generated synthetic data DataFrame.
    """
    print(f"\n🧪 Testing VWC-aware synthetic data generation...")
    
    # Moisture input
    real_df_with_vwc = real_df.copy()
    real_df_with_vwc['moist'] = real_df_with_vwc['vwc_level']  # Map to column name
    
    generator = sdg.BayesianRFIDDataGenerator(real_df_with_vwc, feature_cols, vwc_column='moist')
    
    # Generate synthetic data across the full range
    synthetic_df = generator.generate_synthetic_snapshots(
        n_samples=500,
        distance_range=(0.1, 2.0),
        vwc_range=(0.0, 0.20),
        physics_weight=0.75,
        noise_scale=0.15,
        include_vwc_label=True
    )
    
    print(f"  Generated {len(synthetic_df)} synthetic samples")
    print(f"  VWC range in synthetic: {synthetic_df['vwc'].min():.3f} - {synthetic_df['vwc'].max():.3f}")
    
    # Analyze synthetic VWC distribution
    syn_vwc_dist = synthetic_df['vwc'].describe()
    print(f"  Synthetic VWC distribution:")
    print(f"    Mean: {syn_vwc_dist['mean']:.3f}")
    print(f"    Std:  {syn_vwc_dist['std']:.3f}")
    print(f"    Range: {syn_vwc_dist['min']:.3f} - {syn_vwc_dist['max']:.3f}")
    
    return synthetic_df

def test_controlled_vwc_generation(real_df: pd.DataFrame, feature_cols: list):
    """
    Generate controlled experiment data using your exact VWC levels.
    
    Parameters:
        - real_df      [pd.DataFrame] : Real data DataFrame with VWC labels.
        - feature_cols [list]         : List of feature column names.

    Returns:
        - controlled_df [pd.DataFrame] : Generated controlled experiment data DataFrame.
    """
    print(f"\n🔬 Testing controlled VWC experiment with your exact levels...")
    
    # Use a representative subset of real data for generation
    base_df = real_df[real_df['vwc_level'] == 0.08].copy()  # Use 8% VWC as baseline
    if len(base_df) == 0:
        base_df = real_df.sample(n=min(100, len(real_df))).copy()
    
    base_df['moist'] = 0.08  # Set baseline moisture
    
    generator = sdg.BayesianRFIDDataGenerator(base_df, feature_cols, vwc_column='moist')
    
    # VWC levels and distance range
    vwc_levels = [0.00, 0.04, 0.08, 0.12, 0.16, 0.20]
    distances  = [0.2, 0.5, 1.0, 1.5, 2.0]
    
    controlled_df = generator.generate_controlled_experiment(
        distances=distances,
        vwc_levels=vwc_levels,
        samples_per_condition=5
    )
    
    print(f"  Generated {len(controlled_df)} controlled samples")
    print(f"  Conditions: {len(distances)} distances × {len(vwc_levels)} VWC levels × 5 replicates")
    
    # Verify coverage
    coverage = controlled_df.groupby(['distance', 'vwc']).size().reset_index(name='count')
    print(f"  Coverage: {coverage['count'].min()}-{coverage['count'].max()} samples per condition")
    
    return controlled_df

def comprehensive_validation_analysis(real_df: pd.DataFrame, synthetic_df: pd.DataFrame, feature_cols: list):
    """
    Comprehensive validation analysis including all metrics.
    
    Parameters:
        - real_df      [pd.DataFrame] : Real data DataFrame.
        - synthetic_df [pd.DataFrame] : Synthetic data DataFrame.
        - feature_cols [list]         : List of feature column names.

    Returns:
        - report [dict] : Comprehensive validation report.
    """
    print(f"\n📊 COMPREHENSIVE VALIDATION ANALYSIS")
    print("="*60)
    
    # Create validator
    validator = sdv.SyntheticDataValidator(real_df, synthetic_df, feature_cols)
    
    # Generate full report
    report = validator.generate_report()
    
    # Print detailed report
    print(f"\n🔍 DISTRIBUTION SIMILARITY METRICS:")
    print(f"  • BIC Score:           {report['bic_score']:.2f} (lower = better)")
    print(f"  • MMD:                 {report['mmd']:.6f} (0 = identical distributions)")
    print(f"  • Correlation Error:   {report['correlation_error']:.4f} (Frobenius norm)")
    
    print(f"\n📈 STATISTICAL TESTS:")
    # Kolmogorov-Smirnov test summary
    ks_pass_rate = report['quality_summary']['ks_pass_rate']
    print(f"  • KS Test Pass Rate:   {ks_pass_rate:.1%} (>70% is good)")
    
    # Show top 5 features by KS test p-value
    ks_tests = report['ks_tests']
    ks_sorted = sorted(ks_tests.items(), key=lambda x: x[1][1], reverse=True)
    print(f"  • Top 5 features passing KS test:")
    for i, (feature, (stat, pval)) in enumerate(ks_sorted[:5]):
        status = "✓" if pval > 0.05 else "✗"
        print(f"    {i+1}. {status} {feature}: p={pval:.4f}")
    
    print(f"\n📊 FEATURE-WISE METRICS:")
    # Wasserstein distances
    wasserstein = report['wasserstein_distances']
    avg_wasserstein = report['quality_summary']['avg_wasserstein']
    print(f"  • Avg Wasserstein Distance: {avg_wasserstein:.4f}")
    
    # Show features with highest/lowest Wasserstein distances
    wass_sorted = sorted(wasserstein.items(), key=lambda x: x[1])
    print(f"  • Best matching features (lowest Wasserstein):")
    for i, (feature, dist) in enumerate(wass_sorted[:3]):
        print(f"    {i+1}. {feature}: {dist:.4f}")
    print(f"  • Worst matching features (highest Wasserstein):")
    for i, (feature, dist) in enumerate(wass_sorted[-3:]):
        print(f"    {i+1}. {feature}: {dist:.4f}")
    
    print(f"\n📉 MEAN ABSOLUTE PERCENTAGE ERROR:")
    mape = report['mape_per_feature']
    avg_mape = report['quality_summary']['avg_mape']
    print(f"  • Average MAPE: {avg_mape:.2f}%")
    
    # Show features with best/worst MAPE
    mape_sorted = sorted(mape.items(), key=lambda x: x[1])
    print(f"  • Best preserved features (lowest MAPE):")
    for i, (feature, error) in enumerate(mape_sorted[:3]):
        print(f"    {i+1}. {feature}: {error:.2f}%")
    
    print(f"\n✅ QUALITY ASSESSMENT:")
    quality_checks = report['quality_summary']['quality_checks']
    for check, passed in quality_checks.items():
        status = "✓" if passed else "✗"
        check_name = check.replace('_', ' ').title()
        print(f"  {status} {check_name}")
    
    overall_quality = report['quality_summary']['overall_quality']
    print(f"\n🎯 OVERALL QUALITY: {overall_quality}")
    
    return report

def test_nn_performance_across_vwc_levels(real_df: pd.DataFrame, synthetic_df: pd.DataFrame, 
                                        feature_cols: list):
    """
    Test NN performance across different VWC levels and training scenarios.
    
    Parameters:
        - real_df      [pd.DataFrame] : Real data DataFrame.
        - synthetic_df [pd.DataFrame] : Synthetic data DataFrame.
        - feature_cols [list]         : List of feature column names.

    Returns:
        - results [list] : List of dictionaries with performance metrics per scenario.
    """
    print(f"\n🧠 NEURAL NETWORK PERFORMANCE ANALYSIS")
    print("="*60)
    
    results = []
    
    # Test scenarios
    test_scenarios = [
        ("Real Data Only", real_df, None),
        ("Synthetic Data Only", None, synthetic_df),
        ("Real + Synthetic Combined", real_df, synthetic_df),
    ]
    
    for scenario_name, real_data, syn_data in test_scenarios:
        print(f"\n🔄 Testing scenario: {scenario_name}")
        
        # Prepare training data
        if real_data is not None and syn_data is not None:
            # Combined scenario
            X_train = np.vstack([real_data[feature_cols].values, syn_data[feature_cols].values])
            y_train = np.hstack([real_data['distance'].values, syn_data['distance'].values])
        elif real_data is not None:
            # Real only
            X_train = real_data[feature_cols].values
            y_train = real_data['distance'].values
        else:
            # Synthetic only
            X_train = syn_data[feature_cols].values
            y_train = syn_data['distance'].values
        
        print(f"  Training samples: {len(X_train)}")
        
        try:
            # Train model
            model, scaler, metrics = ppe.train_distance_net(
                X_train, y_train,
                num_epochs=2000,
                batch_size=32,
                lr=1e-3,
                weight_decay=1e-4,
                val_size=0.2,
                test_size=0.15,
                log_offset=1e-3
            )
            
            # Store results
            results.append({
                'scenario': scenario_name,
                'n_samples': len(X_train),
                'train_mae': metrics['train_mae'],
                'val_mae': metrics['val_mae'],
                'test_mae': metrics['test_mae'],
                'train_rmse': metrics['train_rmse'],
                'val_rmse': metrics['val_rmse'],
                'test_rmse': metrics['test_rmse']
            })
            
            print(f"    ✓ Test MAE: {metrics['test_mae']:.4f}m")
            print(f"    ✓ Test RMSE: {metrics['test_rmse']:.4f}m")
            
        except Exception as e:
            print(f"    ❌ Training failed: {e}")
            results.append({
                'scenario': scenario_name,
                'n_samples': len(X_train),
                'error': str(e)
            })
    
    return results

def test_vwc_level_specific_performance(real_df: pd.DataFrame, feature_cols: list):
    """
    Test NN performance on individual VWC levels.
    
    Parameters:
        - real_df      [pd.DataFrame] : Real data DataFrame with VWC labels.
        - feature_cols [list]         : List of feature column names.

    Returns:
        - vwc_results [list] : List of dictionaries with performance metrics per VWC level and scenario.
    """
    print(f"\n📊 VWC-LEVEL SPECIFIC PERFORMANCE ANALYSIS")
    print("="*60)
    
    vwc_results = []
    vwc_levels = sorted(real_df['vwc_level'].unique())
    
    for vwc_level in vwc_levels:
        print(f"\n🔬 Testing VWC Level: {vwc_level:.1%}")
        
        # Get data
        vwc_data = real_df[real_df['vwc_level'] == vwc_level].copy()
        
        if len(vwc_data) < 10:  # Minimum samples
            print(f"    ⚠️  Insufficient data ({len(vwc_data)} samples), skipping")
            continue
        
        print(f"    Samples: {len(vwc_data)}")
        print(f"    Distance range: {vwc_data['distance'].min():.2f}-{vwc_data['distance'].max():.2f}m")
        
        # Create synthetic data
        vwc_data_with_moist = vwc_data.copy()
        vwc_data_with_moist['moist'] = vwc_level
        
        try:
            generator = sdg.BayesianRFIDDataGenerator(vwc_data_with_moist, feature_cols, vwc_column='moist')
            
            syn_data = generator.generate_synthetic_snapshots(
                n_samples=min(200, len(vwc_data) * 3),  # Adaptive sample size
                distance_range=(vwc_data['distance'].min(), vwc_data['distance'].max()),
                vwc_range=(vwc_level, vwc_level),
                physics_weight=0.75,
                noise_scale=0.1,
                include_vwc_label=True
            )
            
            print(f"    Generated {len(syn_data)} synthetic samples")
            
            # Test training scenarios
            scenarios = [
                ("Real Only", vwc_data[feature_cols].values, vwc_data['distance'].values),
                ("Synthetic Only", syn_data[feature_cols].values, syn_data['distance'].values),
                ("Combined", 
                 np.vstack([vwc_data[feature_cols].values, syn_data[feature_cols].values]),
                 np.hstack([vwc_data['distance'].values, syn_data['distance'].values]))
            ]
            
            for scenario_name, X, y in scenarios:
                if len(X) < 10:  # Minimum samples for training
                    continue
                    
                try:
                    _, _, metrics = ppe.train_distance_net(
                        X, y,
                        num_epochs=1500,
                        batch_size=min(32, len(X)//3),
                        val_size=0.15,
                        test_size=0.1
                    )
                    
                    vwc_results.append({
                        'vwc_level': vwc_level,
                        'scenario': scenario_name,
                        'n_samples': len(X),
                        'test_mae': metrics['test_mae'],
                        'test_rmse': metrics['test_rmse']
                    })
                    
                    print(f"      {scenario_name}: MAE={metrics['test_mae']:.4f}m")
                    
                except Exception as e:
                    print(f"      {scenario_name}: Failed - {e}")
                    
        except Exception as e:
            print(f"    ❌ Synthetic generation failed: {e}")
            continue
    
    return vwc_results

def comprehensive_parameter_sweep(real_df: pd.DataFrame, feature_cols: list):
    """
    Comprehensive parameter sweep testing different alpha, sigma, N, and VWC configurations.
    
    Parameters:
        - real_df      [pd.DataFrame] : Real data DataFrame with VWC labels.
        - feature_cols [list]         : List of feature column names.

    Returns:
        - sweep_results [list] : List of dictionaries with performance metrics per configuration.
    """
    print(f"\n🔄 COMPREHENSIVE PARAMETER SWEEP")
    print("="*60)
    print("Testing combinations of: physics_weight (α), noise_scale (σ), n_samples (N), and VWC levels")
    
    # Define parameter ranges for sweep
    physics_weights = [0.25, 0.50, 0.75, 0.90]              # Alpha values
    noise_scales    = [0.05, 0.10, 0.15, 0.25]              # Sigma values  
    sample_sizes    = [100, 250, 500, 750]                  # N values
    vwc_levels      = [0.00, 0.04, 0.08, 0.12, 0.16, 0.20]  # VWC levels
    
    # Create all combinations  
    all_configs = list(product(physics_weights, noise_scales, sample_sizes, vwc_levels))
    
    print(f"📊 Total configurations to test: {len(all_configs)}")
    print(f"   • Physics weights (α): {physics_weights}")
    print(f"   • Noise scales (σ):    {noise_scales}")
    print(f"   • Sample sizes (N):    {sample_sizes}")
    print(f"   • VWC levels:          {vwc_levels}")
    
    # For computational efficiency, sample a subset if too many configs
    if len(all_configs) > 64:  # Limit
        print(f"⚡ Sampling 64 random configurations for efficiency...")
        import random
        random.seed(42)
        selected_configs = random.sample(all_configs, 64)
    else:
        selected_configs = all_configs
    
    sweep_results = []
    
    for i, (alpha, sigma, N, vwc_level) in enumerate(selected_configs):
        print(f"\n🔬 Config {i+1}/{len(selected_configs)}: α={alpha:.2f}, σ={sigma:.2f}, N={N}, VWC={vwc_level:.2%}")
        
        try:
            # Get data for this VWC level
            vwc_data = real_df[real_df['vwc_level'] == vwc_level].copy()
            
            if len(vwc_data) < 5:  # Minimum real data
                print(f"    ⚠️  Insufficient real data ({len(vwc_data)} samples), skipping")
                sweep_results.append({
                    'physics_weight': alpha,
                    'noise_scale': sigma,
                    'n_samples': N,
                    'vwc_level': vwc_level,
                    'status': 'insufficient_data',
                    'real_samples': len(vwc_data),
                    'test_mae': np.nan,
                    'test_rmse': np.nan,
                    'bic_score': np.nan,
                    'mmd': np.nan
                })
                continue
            
            # Prepare data for synthetic generation
            vwc_data_with_moist = vwc_data.copy()
            vwc_data_with_moist['moist'] = vwc_level
            
            # Generate synthetic data with current parameters
            generator = sdg.BayesianRFIDDataGenerator(vwc_data_with_moist, feature_cols, vwc_column='moist')
            
            synthetic_df = generator.generate_synthetic_snapshots(
                n_samples=N,
                distance_range=(vwc_data['distance'].min(), vwc_data['distance'].max()),
                vwc_range=(vwc_level, vwc_level),
                physics_weight=alpha,
                noise_scale=sigma,
                include_vwc_label=True
            )
            
            print(f"    ✓ Generated {len(synthetic_df)} synthetic samples")
            
            # Validate synthetic data quality
            try:
                validator = sdv.SyntheticDataValidator(vwc_data, synthetic_df, feature_cols)
                validation_report = validator.generate_report()
                bic_score = validation_report['bic_score']
                mmd_score = validation_report['mmd']
                print(f"    📊 BIC: {bic_score:.2f}, MMD: {mmd_score:.6f}")
            except Exception as e:
                print(f"    ⚠️  Validation failed: {e}")
                bic_score = np.nan
                mmd_score = np.nan
            
            # Test NN performance with combined data
            X_real = vwc_data[feature_cols].values
            y_real = vwc_data['distance'].values
            X_syn = synthetic_df[feature_cols].values
            y_syn = synthetic_df['distance'].values
            
            # Combined training data
            X_combined = np.vstack([X_real, X_syn])
            y_combined = np.hstack([y_real, y_syn])
            
            print(f"    🧠 Training NN with {len(X_combined)} samples...")
            
            # Train neural network
            _, _, metrics = ppe.train_distance_net(
                X_combined, y_combined,
                num_epochs=1000,
                batch_size=min(32, len(X_combined)//4),
                val_size=0.15,
                test_size=0.1
            )
            
            test_mae = metrics['test_mae']
            test_rmse = metrics['test_rmse']
            
            print(f"    ✓ Test MAE: {test_mae:.4f}m, RMSE: {test_rmse:.4f}m")
            
            # Store results
            sweep_results.append({
                'physics_weight': alpha,
                'noise_scale': sigma,
                'n_samples': N,
                'vwc_level': vwc_level,
                'status': 'success',
                'real_samples': len(vwc_data),
                'synthetic_samples': len(synthetic_df),
                'test_mae': test_mae,
                'test_rmse': test_rmse,
                'bic_score': bic_score,
                'mmd': mmd_score,
                'val_mae': metrics.get('val_mae', np.nan),
                'train_mae': metrics.get('train_mae', np.nan)
            })
            
        except Exception as e:
            print(f"    ❌ Configuration failed: {e}")
            sweep_results.append({
                'physics_weight': alpha,
                'noise_scale': sigma,
                'n_samples': N,
                'vwc_level': vwc_level,
                'status': 'failed',
                'error': str(e),
                'test_mae': np.nan,
                'test_rmse': np.nan,
                'bic_score': np.nan,
                'mmd': np.nan
            })
    
    # Analyze results
    print(f"\n📈 PARAMETER SWEEP ANALYSIS")
    print("="*60)
    
    sweep_df = pd.DataFrame(sweep_results)
    successful_results = sweep_df[sweep_df['status'] == 'success'].copy()
    
    if len(successful_results) > 0:
        # Overall best configurations
        best_mae = successful_results.loc[successful_results['test_mae'].idxmin()]
        best_bic = successful_results.loc[successful_results['bic_score'].idxmin()]
        best_mmd = successful_results.loc[successful_results['mmd'].idxmin()]
        
        print(f"\n🏆 BEST CONFIGURATIONS:")
        print(f"  Best Test MAE: {best_mae['test_mae']:.4f}m")
        print(f"    → α={best_mae['physics_weight']:.2f}, σ={best_mae['noise_scale']:.2f}, N={best_mae['n_samples']}, VWC={best_mae['vwc_level']:.1%}")
        
        print(f"  Best BIC Score: {best_bic['bic_score']:.2f}")
        print(f"    → α={best_bic['physics_weight']:.2f}, σ={best_bic['noise_scale']:.2f}, N={best_bic['n_samples']}, VWC={best_bic['vwc_level']:.1%}")
        
        print(f"  Best MMD Score: {best_mmd['mmd']:.6f}")
        print(f"    → α={best_mmd['physics_weight']:.2f}, σ={best_mmd['noise_scale']:.2f}, N={best_mmd['n_samples']}, VWC={best_mmd['vwc_level']:.1%}")
        
        # Parameter impact analysis
        print(f"\n📊 PARAMETER IMPACT ANALYSIS:")
        
        # Physics weight impact
        physics_impact = successful_results.groupby('physics_weight')['test_mae'].agg(['mean', 'std', 'count']).round(4)
        print(f"\n  Physics Weight (α) Impact on MAE:")
        print(physics_impact.to_string())
        
        # Noise scale impact  
        noise_impact = successful_results.groupby('noise_scale')['test_mae'].agg(['mean', 'std', 'count']).round(4)
        print(f"\n  Noise Scale (σ) Impact on MAE:")
        print(noise_impact.to_string())
        
        # Sample size impact
        sample_impact = successful_results.groupby('n_samples')['test_mae'].agg(['mean', 'std', 'count']).round(4)
        print(f"\n  Sample Size (N) Impact on MAE:")
        print(sample_impact.to_string())
        
        # VWC level impact
        vwc_impact = successful_results.groupby('vwc_level')['test_mae'].agg(['mean', 'std', 'count']).round(4)
        print(f"\n  VWC Level Impact on MAE:")
        print(vwc_impact.to_string())
        
        # Correlation analysis
        print(f"\n🔗 PARAMETER CORRELATIONS WITH PERFORMANCE:")
        correlations = successful_results[['physics_weight', 'noise_scale', 'n_samples', 'vwc_level', 'test_mae', 'bic_score', 'mmd']].corr()['test_mae'].round(4)
        print(correlations.to_string())
    
    else:
        print("❌ No successful configurations found!")
    
    return sweep_results

def analyze_parameter_interactions(sweep_results: list):
    """
    Analyze interactions between parameters.
    
    Parameters:
        - sweep_results [list] : List of dictionaries with performance metrics per configuration.

    Returns:
        - interaction_results [dict] : Dictionary with interaction matrices.
    """
    print(f"\n🔄 PARAMETER INTERACTION ANALYSIS")
    print("="*60)
    
    sweep_df = pd.DataFrame(sweep_results)
    successful_results = sweep_df[sweep_df['status'] == 'success'].copy()
    
    if len(successful_results) < 10:
        print("⚠️  Insufficient successful results for interaction analysis")
        return None
    
    # Two-way interaction analysis
    interactions = [
        ('physics_weight', 'noise_scale'),
        ('physics_weight', 'n_samples'),
        ('physics_weight', 'vwc_level'),
        ('noise_scale', 'n_samples'),
        ('noise_scale', 'vwc_level'),
        ('n_samples', 'vwc_level')
    ]
    
    interaction_results = {}
    
    for param1, param2 in interactions:
        print(f"\n📈 {param1.replace('_', ' ').title()} × {param2.replace('_', ' ').title()} Interaction:")
        
        # Create interaction matrix
        interaction_matrix = successful_results.pivot_table(
            index=param1, 
            columns=param2, 
            values='test_mae', 
            aggfunc='mean'
        ).round(4)
        
        print(interaction_matrix.to_string())
        interaction_results[f"{param1}_x_{param2}"] = interaction_matrix
    
    # Find best parameter combinations
    print(f"\n🎯 TOP 10 PARAMETER COMBINATIONS:")
    top_configs = successful_results.nsmallest(10, 'test_mae')[
        ['physics_weight', 'noise_scale', 'n_samples', 'vwc_level', 'test_mae', 'bic_score', 'mmd']
    ].round(4)
    
    for i, (_, config) in enumerate(top_configs.iterrows()):
        print(f"  {i+1:2d}. MAE={config['test_mae']:.4f}m | α={config['physics_weight']:.2f} σ={config['noise_scale']:.2f} N={config['n_samples']:.0f} VWC={config['vwc_level']:.2%}")
    
    return interaction_results
# =================================================================================================================================== #


# =================================================================================================================================== #
# ----------------------------------------------------------- MAIN FUNCTION --------------------------------------------------------- #
def main():
    print("="*80)
    print("COMPREHENSIVE VWC-AWARE SYNTHETIC DATA ANALYSIS")
    print("Using ALL available VWC datasets + Parameter Sweep")
    print("="*80)
    
    # Configuration
    TAG_ID = "000833b2ddd9014000000000"
    BASE_PATH = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data"
    
    try:
        print("🔄 STEP 1: Loading all VWC datasets...")
        real_df, feature_cols, dataset_info = load_all_vwc_datasets(BASE_PATH, TAG_ID)
        
        print("🔄 STEP 2: Analyzing VWC distribution...")
        vwc_distribution = analyze_vwc_distribution(real_df)
        
        print("🔄 STEP 3: Generating VWC-aware synthetic data...")
        synthetic_df = test_vwc_aware_synthetic_generation(real_df, feature_cols)
        
        print("🔄 STEP 4: Generating controlled experiment data...")
        controlled_df = test_controlled_vwc_generation(real_df, feature_cols)
        
        print("🔄 STEP 5: Comprehensive validation analysis...")
        validation_report = comprehensive_validation_analysis(real_df, synthetic_df, feature_cols)
        
        print("🔄 STEP 6: Neural network performance testing...")
        nn_results = test_nn_performance_across_vwc_levels(real_df, synthetic_df, feature_cols)
        
        print("🔄 STEP 7: VWC-level specific performance analysis...")
        vwc_results = test_vwc_level_specific_performance(real_df, feature_cols)
        
        print("🔄 STEP 8: Comprehensive parameter sweep...")
        sweep_results = comprehensive_parameter_sweep(real_df, feature_cols)
        
        print("🔄 STEP 9: Parameter interaction analysis...")
        interaction_results = analyze_parameter_interactions(sweep_results)
        
        print("\n" + "="*80)
        print("COMPREHENSIVE RESULTS SUMMARY + PARAMETER SWEEP")
        print("="*80)
        
        print(f"\n🧠 NEURAL NETWORK PERFORMANCE SUMMARY:")
        nn_df = pd.DataFrame([r for r in nn_results if 'error' not in r])
        if len(nn_df) > 0:
            for _, row in nn_df.iterrows():
                print(f"  {row['scenario']:25}: MAE={row['test_mae']:.4f}m, RMSE={row['test_rmse']:.4f}m ({row['n_samples']} samples)")
        
        print(f"\n📊 VWC-LEVEL SPECIFIC RESULTS:")
        vwc_df = pd.DataFrame(vwc_results)
        if len(vwc_df) > 0:
            summary = vwc_df.groupby(['vwc_level', 'scenario'])['test_mae'].mean().round(4)
            print(summary.to_string())
        
        print(f"\n🔄 PARAMETER SWEEP SUMMARY:")
        sweep_df = pd.DataFrame(sweep_results)
        successful_sweep = sweep_df[sweep_df['status'] == 'success']
        
        if len(successful_sweep) > 0:
            print(f"  • Successful configs: {len(successful_sweep)}/{len(sweep_df)} ({len(successful_sweep)/len(sweep_df)*100:.1f}%)")
            print(f"  • Best MAE achieved: {successful_sweep['test_mae'].min():.4f}m")
            print(f"  • MAE range: {successful_sweep['test_mae'].min():.4f} - {successful_sweep['test_mae'].max():.4f}m")
            print(f"  • Best BIC score: {successful_sweep['bic_score'].min():.2f}")
            print(f"  • Best MMD score: {successful_sweep['mmd'].min():.6f}")
        
        print(f"\n📋 DATA QUALITY SUMMARY:")
        print(f"  • Overall Quality: {validation_report['quality_summary']['overall_quality']}")
        print(f"  • BIC Score: {validation_report['bic_score']:.2f}")
        print(f"  • MMD: {validation_report['mmd']:.6f}")
        print(f"  • KS Test Pass Rate: {validation_report['quality_summary']['ks_pass_rate']:.1%}")
        
        # Save results
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        
        real_df.to_csv(f"real_multi_vwc_data_{timestamp}.csv", index=False)
        synthetic_df.to_csv(f"synthetic_multi_vwc_data_{timestamp}.csv", index=False)
        controlled_df.to_csv(f"controlled_multi_vwc_data_{timestamp}.csv", index=False)
        
        if len(nn_df) > 0:
            nn_df.to_csv(f"nn_performance_results_{timestamp}.csv", index=False)
        if len(vwc_df) > 0:
            vwc_df.to_csv(f"vwc_specific_results_{timestamp}.csv", index=False)
        
        # Save parameter sweep results
        sweep_df.to_csv(f"parameter_sweep_results_{timestamp}.csv", index=False)
        
        # Save validation report
        try:
            with open(f"validation_report_{timestamp}.json", 'w') as f:
                report_serializable = make_json_serializable(validation_report)
                json.dump(report_serializable, f, indent=2)
            print(f"    ✓ Validation report saved as JSON")
        except Exception as e:
            print(f"    ⚠️  JSON save failed: {e}")
            import pickle
            with open(f"validation_report_{timestamp}.pkl", 'wb') as f:
                pickle.dump(validation_report, f)
            print(f"    ✓ Validation report saved as pickle instead")
        
        print(f"\n💾 All results saved with timestamp: {timestamp}")
        print(f"\n✅ COMPREHENSIVE VWC ANALYSIS + PARAMETER SWEEP COMPLETE!")
        
        return {
            'real_data': real_df,
            'synthetic_data': synthetic_df,
            'controlled_data': controlled_df,
            'dataset_info': dataset_info,
            'validation_report': validation_report,
            'nn_results': nn_results,
            'vwc_results': vwc_results,
            'feature_cols': feature_cols,
            'sweep_results': sweep_results,
            'interaction_results': interaction_results
        }
        
    except Exception as e:
        print(f"\n❌ Error during comprehensive analysis: {e}")
        traceback.print_exc()
        return None
# =================================================================================================================================== #
    

# =================================================================================================================================== #
# --------------------------------------------------------- SCRIPT EXECUTION -------------------------------------------------------- #
if __name__ == "__main__":
    results = main()
    
    if results is not None:
        print(f"\n🎉 Analysis complete! Results available in 'results' variable.")
        print(f"📊 Key metrics:")
        print(f"  - Total real snapshots: {len(results['real_data'])}")
        print(f"  - VWC levels tested: {sorted(results['real_data']['vwc_level'].unique())}")
        print(f"  - Synthetic samples generated: {len(results['synthetic_data'])}")
        print(f"  - Overall data quality: {results['validation_report']['quality_summary']['overall_quality']}")
# =================================================================================================================================== #