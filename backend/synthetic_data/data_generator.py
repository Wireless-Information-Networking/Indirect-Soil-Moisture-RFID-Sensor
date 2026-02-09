# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# This module implements a physics-informed Bayesian approach to generate synthetic RFID data.                                        #
# It learns prior distributions from real measurements and uses a hierarchical model to sample new data,                              #
# ensuring physical plausibility (e.g., RSSI decay with distance, VWC effects).                                                       #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- PATH DIRECTORY ---------------------------------------------------------- #
import sys                                                                                                                            #
import os                                                                                                                             #                                             
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))                                                                     #                              
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import warnings                                                             # For warning messages.                                   #
import numpy                            as np                               # Numerical computations.                                 #
import pandas                           as pd                               # Data manipulation.                                      #
import feature_engineering.data_manager as dm                               # Custom data management utility functions.               #  
from scipy.stats                        import multivariate_normal          # For correlated feature sampling.                        #
from sklearn.linear_model               import LinearRegression             # For path loss parameter estimation.                     #
from typing                             import Dict, Tuple, List, Optional  # Data types for type hints.                              #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
class BayesianRFIDDataGenerator:
    """
    Physics-informed Bayesian generator for RFID synthetic data with VWC modeling.
    
    The class is based on the developed Hierarchical Bayesian Model:
    
    1) Priors (learned from real data):
        - Feature correlations : P(X)  ~ MVN(μ_X, Σ_X)
        - Path loss params     : n     ~ N(μ_n, σ_n²) , A ~ N(μ_A, σ_A²)
        - VWC attenuation      : α_vwc ~ N(μ_α, σ_α²)
    
    2) Generative Process:
        1. Sample distance: d ~ Uniform(d_min, d_max)
        2. Sample VWC: θ ~ Uniform(θ_min, θ_max)
        3. Sample physics params: n, A, α from priors
        4. Compute physics models:
            - RSSI_distance = A - 10*n*log₁₀(d)
            - RSSI_vwc_attenuation = -α*θ
            - RSSI_total = RSSI_distance + RSSI_vwc_attenuation + ε
            - Phase = 2π*d/λ + ε_phase(θ)  [VWC increases phase noise]
        5. Blend with learned correlations
    """
    
    def __init__(self, real_data_df: pd.DataFrame, feature_cols: List[str], vwc_column: Optional[str] = None):
        """
        Initialize the Bayesian RFID data generator.
        
        Parameters:
            - real_data_df [pd.DataFrame]  : DataFrame with real measurements (output of build_snapshot_features)
            - feature_cols [List[str]]     : List of feature column names
            - vwc_column   [Optional[str]] : Name of VWC column in real_data_df (if any)
        """
        self.feature_cols = feature_cols
        self.real_data    = real_data_df
        self.vwc_column   = vwc_column
        self.has_vwc_data = vwc_column is not None and vwc_column in real_data_df.columns
        
        # Learn priors from real data
        self._fit_priors()
    
    def _fit_priors(self):
        """
        Learn Bayesian priors from real data.
        
        This estimates:
            1. Feature mean and covariance (for correlation structure)
            2. Path loss model parameters (n, A)
            3. VWC attenuation coefficient (if VWC data available)
            4. Noise characteristics
        """
        X_real = self.real_data[self.feature_cols].values
        y_real = self.real_data['distance'].values

        # Remove any NaN/Inf from real data
        X_real = np.nan_to_num(X_real, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Prior 1: Multivariate Normal for feature correlations
        self.feature_mean = X_real.mean(axis=0)
        raw_cov = np.cov(X_real.T)
        eigvals = np.linalg.eigvalsh(raw_cov)
        reg_strength = max(0.01 * np.median(eigvals), 5e-2)
        self.feature_cov = raw_cov + reg_strength * np.eye(len(self.feature_cols))

        # Verify positive definiteness
        try:
            np.linalg.cholesky(self.feature_cov)
        except np.linalg.LinAlgError:
            warnings.warn("Covariance is not positive definite. Applying eigenvalue clipping.")
            eigvals, eigvecs = np.linalg.eigh(self.feature_cov)
            min_eigval = max(1e-2, 0.01 * np.max(eigvals))
            eigvals = np.maximum(eigvals, min_eigval)
            self.feature_cov = eigvecs @ np.diag(eigvals) @ eigvecs.T
        
        # Prior 2: Path loss model parameters from RSSI vs distance regression
        rssi_cols = [c for c in self.feature_cols if 'rssi_mean' in c]
        if rssi_cols:
            rssi_real = X_real[:, [self.feature_cols.index(c) for c in rssi_cols]].mean(axis=1)
            log_dist  = np.log10(y_real + 1e-3)
            
            reg = LinearRegression()
            reg.fit(log_dist.reshape(-1, 1), rssi_real)
            
            self.path_loss_exponent_mean  = -reg.coef_[0] / 10.0
            self.path_loss_intercept_mean = reg.intercept_
            self.path_loss_exponent_std   = 0.5
            self.path_loss_intercept_std  = 3.0
            
            # Estimate RSSI noise from residuals
            rssi_pred = reg.predict(log_dist.reshape(-1, 1))
            self.rssi_noise_std = float(np.std(rssi_real - rssi_pred))
        else:
            # Fallback to free-space values
            self.path_loss_exponent_mean  = 2.0
            self.path_loss_intercept_mean = -30.0
            self.path_loss_exponent_std   = 0.5
            self.path_loss_intercept_std  = 5.0
            self.rssi_noise_std           = 2.0
        
        # Prior 3 - VWC attenuation (no nested import)
        if self.has_vwc_data:
            vwc_vals = self.real_data[self.vwc_column].dropna().values
            
            if len(vwc_vals) > 0 and rssi_cols:
                # Estimate VWC attenuation from residuals
                rssi_real = X_real[:, [self.feature_cols.index(c) for c in rssi_cols]].mean(axis=1)
                rssi_predicted_from_distance = (self.path_loss_intercept_mean - 
                                               10 * self.path_loss_exponent_mean * np.log10(y_real + 1e-3))
                rssi_residual = rssi_real - rssi_predicted_from_distance
                
                # Align with VWC values
                vwc_aligned = self.real_data[self.vwc_column].fillna(0).values
                
                # Fit: RSSI_residual = -α * VWC (using already imported LinearRegression)
                reg_vwc = LinearRegression()
                reg_vwc.fit(vwc_aligned.reshape(-1, 1), rssi_residual)
                
                self.vwc_attenuation_coeff_mean = -reg_vwc.coef_[0]
                self.vwc_attenuation_coeff_std = 0.1
                
                print(f"Learned VWC attenuation: {self.vwc_attenuation_coeff_mean:.3f} dB per % VWC")
            else:
                self.vwc_attenuation_coeff_mean = 0.2
                self.vwc_attenuation_coeff_std  = 0.1
                if len(vwc_vals) == 0:
                    print("Warning: VWC column exists but has no valid values.")
        else:
            # No VWC data provided
            self.vwc_attenuation_coeff_mean = 0.2
            self.vwc_attenuation_coeff_std  = 0.1
        
        # Prior 4: Phase noise characteristics
        phase_std_cols = [c for c in self.feature_cols if 'phase_std' in c]
        if phase_std_cols:
            phase_std_real = X_real[:, [self.feature_cols.index(c) for c in phase_std_cols]].mean(axis=1)
            self.phase_noise_base = float(np.median(phase_std_real))
        else:
            self.phase_noise_base = 0.3
        
        print(f"Learned priors:")
        print(f"  - Path loss exponent: n = {self.path_loss_exponent_mean:.2f} ± {self.path_loss_exponent_std:.2f}")
        print(f"  - Path loss intercept: A = {self.path_loss_intercept_mean:.2f} ± {self.path_loss_intercept_std:.2f}")
        print(f"  - RSSI noise std: {self.rssi_noise_std:.2f} dB")
        print(f"  - Phase noise base: {self.phase_noise_base:.3f} rad")
    
    def generate_synthetic_snapshots(self, 
                                n_samples: int, 
                                distance_range: Tuple[float, float] = (0.5, 6.0),
                                vwc_range: Tuple[float, float] = (5.0, 40.0),
                                physics_weight: float = 0.7,
                                noise_scale: float = 1.0,
                                include_vwc_label: bool = True) -> pd.DataFrame:
        """
        Generate synthetic RFID snapshots using Bayesian sampling.

        This version explicitly blends:
            1) empirical feature correlations (via MVN over real features)
            2) a simple Friis-based physics model for RSSI + phase

        Parameters:
            - n_samples         [int]                 : Number of synthetic snapshots to generate.
            - distance_range    [Tuple(float, float)] : (min_distance, max_distance) in meters. Used only if the real dataset does not contain a 'distance' column.
            - vwc_range         [Tuple(float, float)] : (min_vwc, max_vwc) in percentage. Used only if VWC data is not present in the real dataset.
            - physics_weight    [float]               : Weight for physics model vs learned correlations (0–1).
            - noise_scale       [float]               : Global multiplier for measurement noise.
            - include_vwc_label [bool]                : Whether to include a 'vwc' column in the output.

        Returns:
            - synthetic_df [pd.DataFrame] : Synthetic snapshots, same feature schema as the real data.
        """
        synthetic_rows: List[Dict[str, float]] = []

        # 1. Wavelength / frequency baseline
        if 'wavelength' in self.real_data.columns:
            wavelength = float(self.real_data['wavelength'].mean())
        else:
            # Fallback
            wavelength = dm.get_lambda(dm.MHz_to_Hz(915.0))

        # 2. Empirical distance / VWC distributions
        real_distance_vals = None
        if 'distance' in self.real_data.columns:
            real_distance_vals = self.real_data['distance'].values.astype(float)

        real_vwc_vals = None
        if self.has_vwc_data and self.vwc_column in self.real_data.columns:
            vals = self.real_data[self.vwc_column].dropna().values.astype(float)
            if len(vals) > 0:
                real_vwc_vals = vals

        # 3. Dataset-level path–loss parameters
        n_eff = float(np.random.normal(
            self.path_loss_exponent_mean,
            max(1e-3, self.path_loss_exponent_std / 2.0)
        ))
        A_eff = float(np.random.normal(
            self.path_loss_intercept_mean,
            max(1e-3, self.path_loss_intercept_std / 2.0)
        ))
        alpha_eff = float(np.random.normal(
            self.vwc_attenuation_coeff_mean,
            max(1e-3, self.vwc_attenuation_coeff_std / 2.0)
        ))

        if real_distance_vals is not None and len(real_distance_vals) > 0:
            max_dist = float(real_distance_vals.max())
        else:
            max_dist = float(distance_range[1])

        # 4. Main sampling loop
        for _ in range(n_samples):
            # 4.1 Sample distance and VWC
            if real_distance_vals is not None and len(real_distance_vals) > 0:
                distance = float(np.random.choice(real_distance_vals))
            else:
                distance = float(np.random.uniform(distance_range[0], distance_range[1]))

            if real_vwc_vals is not None and len(real_vwc_vals) > 0:
                vwc = float(np.random.choice(real_vwc_vals))
            else:
                vwc = float(np.random.uniform(vwc_range[0], vwc_range[1]))

            # 4.2 Sample base correlated feature vector from MVN
            features_mv = multivariate_normal.rvs(
                mean=self.feature_mean,
                cov=self.feature_cov
            )
            if np.ndim(features_mv) == 0:
                features_mv = np.array([features_mv], dtype=float)
            else:
                features_mv = np.array(features_mv, dtype=float)
            features = features_mv.copy()

            # 4.3 Compute simple physics models
            log_dist      = np.log10(distance + 1e-3)
            rssi_distance = A_eff - 10.0 * n_eff * log_dist          # Friis-like path loss
            rssi_vwc_att  = -alpha_eff * vwc                         # extra attenuation due to VWC
            rssi_phys     = rssi_distance + rssi_vwc_att

            phase_phys      = 2.0 * np.pi * distance / wavelength    # deterministic phase
            phase_noise_vwc = self.phase_noise_base * (1.0 + 0.01 * vwc)

            # 4.4 Apply physics + MVN blending for core RF features
            phase_store: Dict[str, float] = {}  # final phase_mean values per column name

            for i, col in enumerate(self.feature_cols):
                val = float(features[i])

                # RSSI mean
                if 'rssi_mean' in col:
                    rssi_mv = val
                    rssi_phys_noisy = rssi_phys + np.random.normal(0.0, noise_scale * self.rssi_noise_std)
                    blended = physics_weight * rssi_phys_noisy + (1.0 - physics_weight) * rssi_mv

                    # Keep in a plausible RFID range
                    features[i] = float(np.clip(blended, -80.0, -20.0))

                # Phase mean
                elif 'phase_mean' in col:
                    phase_mv = val
                    phase_phys_noisy = phase_phys + np.random.normal(0.0, noise_scale * phase_noise_vwc)

                    # Wrap to [-pi, pi] for numerical stability
                    phase_phys_wrapped = (phase_phys_noisy + np.pi) % (2.0 * np.pi) - np.pi
                    blended = physics_weight * phase_phys_wrapped + (1.0 - physics_weight) * phase_mv

                    features[i] = float(blended)
                    phase_store[col] = float(blended)

                # RSSI std
                elif 'rssi_std' in col:
                    rssi_std_mv = max(0.0, val)
                    # RSSI std increase with distance
                    base_std = max(0.05, self.rssi_noise_std * (1.0 + 0.3 * (distance / max_dist)))
                    rssi_std_phys = base_std + np.random.exponential(noise_scale * 0.1)

                    blended = physics_weight * rssi_std_phys + (1.0 - physics_weight) * rssi_std_mv
                    features[i] = float(np.clip(blended, 0.01, 10.0))

                # Phase std: VWC-dependent phase instability
                elif 'phase_std' in col:
                    phase_std_mv = max(0.0, val)
                    phase_std_phys = self.phase_noise_base * (1.0 + 0.01 * vwc) \
                                    + np.random.normal(0.0, noise_scale * 0.05)

                    blended = physics_weight * phase_std_phys + (1.0 - physics_weight) * phase_std_mv
                    features[i] = float(max(0.0, blended))

                # Sine / cosine of phase: handled in second pass
                elif 'phase_sin' in col or 'phase_cos' in col:
                    continue

                # Else: gentle jitter around MVN sample
                else:
                    # Small relative noise to avoid destroying correlations
                    scale  = noise_scale * 0.02
                    jitter = np.random.normal(0.0, scale * max(1.0, abs(val)))
                    features[i] = float(val + jitter)

            # 4.5 Second pass: ensure phase_sin / phase_cos consistent with phase_mean
            for i, col in enumerate(self.feature_cols):
                if 'phase_sin' in col or 'phase_cos' in col:
                    base_col = col
                    base_col = base_col.replace('phase_sin', 'phase_mean')
                    base_col = base_col.replace('phase_cos', 'phase_mean')

                    phase_val = phase_store.get(base_col, None)
                    if phase_val is None:
                        phase_val = float(features_mv[i])

                    if 'phase_sin' in col:
                        features[i] = float(np.sin(phase_val))
                    else:
                        features[i] = float(np.cos(phase_val))

            # 4.6 Build row dictionary
            row = dict(zip(self.feature_cols, features))
            row['distance'] = float(distance)
            if include_vwc_label:
                row['vwc'] = float(vwc)
            row['obstacle'] = 'synthetic'

            synthetic_rows.append(row)

        synthetic_df = pd.DataFrame(synthetic_rows)

        # 5. Light clipping vs real quantiles
        print("\\n📊 Pre-cleaning statistics:")
        for col in ['rssi_mean_a1', 'phase_mean_a1', 'rssi_std_a1']:
            if col in synthetic_df.columns:
                print(f"  {col}: mean={synthetic_df[col].mean():.2f}, std={synthetic_df[col].std():.2f}")

        for col in self.feature_cols:
            if col in synthetic_df.columns and col in self.real_data.columns:
                q01 = self.real_data[col].quantile(0.01)
                q99 = self.real_data[col].quantile(0.99)
                synthetic_df[col] = synthetic_df[col].clip(q01, q99)

        print("\\n📊 Post-cleaning statistics:")
        for col in ['rssi_mean_a1', 'phase_mean_a1', 'rssi_std_a1']:
            if col in synthetic_df.columns:
                print(f"  {col}: mean={synthetic_df[col].mean():.2f}, std={synthetic_df[col].std():.2f}")

        # 6. Final covariance sanity check
        syn_cov = np.cov(synthetic_df[self.feature_cols].T)
        
        min_eigval = float(np.min(np.linalg.eigvalsh(syn_cov)))

        if min_eigval < 1e-6:
            warnings.warn(
                f"Synthetic covariance has small eigenvalue ({min_eigval:.2e}). "
                f"Adding tiny stabilization noise."
            )
            for col in self.feature_cols:
                if col in synthetic_df.columns:
                    std = synthetic_df[col].std()
                    noise = np.random.normal(0.0, 1e-5 * std, size=len(synthetic_df))
                    synthetic_df[col] += noise

        return synthetic_df


    def generate_controlled_experiment(self, 
                                      distances: List[float], 
                                      vwc_levels: List[float],
                                      samples_per_condition: int = 10) -> pd.DataFrame:
        """
        Generate synthetic data for controlled experiments.
        
        Useful for validating that NN can separate distance from VWC effects.
        
        Parameters:
            - distances             [List(float)] : List of distances to test
            - vwc_levels            [List(float)] : List of VWC levels to test
            - samples_per_condition [int]         : Number of samples per (distance, VWC) pair
        
        Returns:
            - DataFrame with systematic variation of distance and VWC
        """
        synthetic_rows = []
        
        wavelength = self.real_data['wavelength'].mean()
        
        for distance in distances:
            for vwc in vwc_levels:
                for _ in range(samples_per_condition):
                    # Sample physics parameters with small variation
                    n = np.random.normal(self.path_loss_exponent_mean, 0.1)  # Less variance
                    A = np.random.normal(self.path_loss_intercept_mean, 0.5)
                    alpha_vwc = np.random.normal(self.vwc_attenuation_coeff_mean, 0.05)
                    
                    # Compute physics
                    rssi_distance = A - 10 * n * np.log10(distance + 1e-3)
                    rssi_vwc = -alpha_vwc * vwc
                    rssi_total = rssi_distance + rssi_vwc + np.random.normal(0, self.rssi_noise_std)
                    
                    phase_mean = 2 * np.pi * distance / wavelength
                    phase_std = self.phase_noise_base * (1 + 0.01 * vwc)
                    
                    # Sample features
                    features = multivariate_normal.rvs(mean=self.feature_mean, cov=self.feature_cov)
                    
                    # Override RSSI and phase features
                    for i, col in enumerate(self.feature_cols):
                        if 'rssi_mean' in col:
                            features[i] = rssi_total + np.random.normal(0, 1.0)
                        elif 'phase_mean' in col:
                            features[i] = phase_mean + np.random.normal(0, 0.3)
                        elif 'phase_std' in col:
                            features[i] = phase_std
                    
                    row = dict(zip(self.feature_cols, features))
                    row['distance'] = distance
                    row['vwc'] = vwc
                    row['obstacle'] = f'vwc_{vwc:.0f}%'
                    synthetic_rows.append(row)
        
        return pd.DataFrame(synthetic_rows)
# =================================================================================================================================== #