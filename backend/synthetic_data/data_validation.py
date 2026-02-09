# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# This module provides functionality to validate synthetic RFID data quality by comparing it                                          #
# to real data using various statistical tests and information criteria.                                                              #                      
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import warnings                                           # For warning messages.                                                     #
import numpy                as np                         # For numerical computations and array manipulations.                       #
import pandas               as pd                         # For data manipulation and analysis.                                       #
from scipy                  import stats                  # For statistical tests and distributions.                                  #
from typing                 import Dict, Tuple, Optional  # Type hints for better code clarity.                                       #
from scipy.spatial.distance import cdist                  # For computing pairwise distances efficiently.                             #
from sklearn.decomposition  import PCA                    # For dimensionality reduction if needed.                                   #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- DATA VALIDATION --------------------------------------------------------- #
class SyntheticDataValidator:
    """
    Validate quality of synthetic RFID data using statistical tests and information criteria.
    
    Metrics:
        - BIC-like score    : Measures how well synthetic data fits real data distribution
        - KS test           : Tests if marginal distributions match (per feature)
        - MMD               : Non-parametric test for distributional similarity
        - Wasserstein       : Earth mover's distance (per feature)
        - Correlation error : Preserves feature relationships
    """
    
    def __init__(self, real_data: pd.DataFrame, synthetic_data: pd.DataFrame, feature_cols: list):
        """
        Initialize validator.
        
        Parameters:
            - real_data      [pd.DataFrame] : Real data DataFrame
            - synthetic_data [pd.DataFrame] : Synthetic data DataFrame
            - feature_cols   [list]         : List of feature column names to validate
        """
        self.real_data      = real_data[feature_cols].copy()
        self.synthetic_data = synthetic_data[feature_cols].copy()
        self.feature_cols   = feature_cols
        
        # Check for NaNs or Infs
        if self.real_data.isnull().any().any():
            warnings.warn("Real data contains NaN values. These will be dropped.")
            self.real_data = self.real_data.dropna()
        
        if self.synthetic_data.isnull().any().any():
            warnings.warn("Synthetic data contains NaN values. These will be dropped.")
            self.synthetic_data = self.synthetic_data.dropna()

        var_real  = self.real_data.var()
        keep_mask = var_real > 1e-9   # hardcoded threshold

        if not keep_mask.all():
            dropped = list(var_real.index[~keep_mask])
            warnings.warn(f"Dropping near-constant features from validation: {dropped}")

        self.real_data      = self.real_data.loc[:, keep_mask]
        self.synthetic_data = self.synthetic_data.loc[:, keep_mask]
        self.feature_cols   = list(self.real_data.columns)
    
    def compute_bic_score(self) -> float:
        """
        Compute penalized log-likelihood score comparing distributions.
        
        Measures how well synthetic data fits the real data distribution, with a penalty for model complexity.
        Lower is better (synthetic matches real).
        
        Returns:
            - BIC-like score
        """
        n_syn      = len(self.synthetic_data)
        n_features = len(self.feature_cols)
        
        # Fit multivariate Gaussian to real data
        real_mean = self.real_data.mean().values
        real_cov  = np.cov(self.real_data.T)

        # Strong regularization
        real_cov += np.eye(n_features) * 1e-4
        
        # Make positive definite if needed
        try:
            np.linalg.cholesky(real_cov)
        except np.linalg.LinAlgError:
            warnings.warn("Covariance is not positive definite. Using eigenvalue clipping.")
            eigvals, eigvecs = np.linalg.eigh(real_cov)
            min_eigval       = 1e-3
            eigvals          = np.maximum(eigvals, min_eigval)
            real_cov         = eigvecs @ np.diag(eigvals) @ eigvecs.T
        
        # Compute log-likelihood with fallback
        from scipy.stats import multivariate_normal
        try:
            log_likelihood = multivariate_normal.logpdf(
                self.synthetic_data.values, 
                mean=real_mean, 
                cov=real_cov,
                allow_singular=False
            ).sum()
        except np.linalg.LinAlgError:
            # Fallback to allowing singular matrices
            warnings.warn("Using allow_singular=True for BIC computation")
            log_likelihood = multivariate_normal.logpdf(
                self.synthetic_data.values, 
                mean=real_mean, 
                cov=real_cov,
                allow_singular=True
            ).sum()
        
        # BIC-like penalty: penalize based on synthetic sample size
        # k = number of parameters in multivariate Gaussian
        k   = n_features + n_features * (n_features + 1) / 2
        bic = -2 * log_likelihood + k * np.log(n_syn)
        
        return float(bic)
    
    def kolmogorov_smirnov_test(self) -> Dict[str, Tuple[float, float]]:
        """
        KS test for each feature dimension.
        
        Tests null hypothesis: synthetic and real data come from same distribution.
        
        Returns:
            - Dictionary: {feature_name: (statistic, p_value)}
              p_value > 0.05 → distributions are similar (cannot reject H0)
        """
        ks_results = {}
        for col in self.feature_cols:
            stat, p_value = stats.ks_2samp(
                self.real_data[col].values,
                self.synthetic_data[col].values
            )
            ks_results[col] = (float(stat), float(p_value))
        return ks_results
    
    def maximum_mean_discrepancy(self, kernel_bandwidth: Optional[float] = None) -> float:
        """
        MMD test - measures distributional difference using kernel trick.
        
        Uses RBF (Gaussian) kernel to compare distributions in feature space.
        
        Parameters:
            - kernel_bandwidth [Optional[float]] : Bandwidth for RBF kernel (if None, uses median heuristic)
        
        Returns:
            - MMD value (0 = identical distributions, higher = more different)
        """
        X_real = self.real_data.values
        X_syn  = self.synthetic_data.values
        
        # Median heuristic for bandwidth selection
        if kernel_bandwidth is None:
            # Compute pairwise distances and use median
            sample_real = X_real[np.random.choice(len(X_real), min(100, len(X_real)), replace=False)]
            sample_syn  = X_syn[np.random.choice(len(X_syn), min(100, len(X_syn)), replace=False)]
            pairwise_dists = cdist(sample_real, sample_syn, metric='euclidean')
            kernel_bandwidth = float(np.median(pairwise_dists))
            if kernel_bandwidth == 0:
                kernel_bandwidth = 1.0  # Fallback
        
        def rbf_kernel(X, Y, bandwidth):
            dists = cdist(X, Y, metric='sqeuclidean')
            return np.exp(-dists / (2 * bandwidth**2))
        
        n_real = len(X_real)
        n_syn  = len(X_syn)
        
        K_rr = rbf_kernel(X_real, X_real, kernel_bandwidth)
        K_ss = rbf_kernel(X_syn, X_syn, kernel_bandwidth)
        K_rs = rbf_kernel(X_real, X_syn, kernel_bandwidth)
        
        # Remove diagonal from K_rr and K_ss (self-comparisons)
        np.fill_diagonal(K_rr, 0)
        np.fill_diagonal(K_ss, 0)
        
        mmd = (K_rr.sum() / (n_real * (n_real - 1)) + 
               K_ss.sum() / (n_syn * (n_syn - 1)) - 
               2 * K_rs.sum() / (n_real * n_syn))
        
        return float(max(0, mmd))  # MMD should be non-negative
    
    def wasserstein_distance(self) -> Dict[str, float]:
        """
        Compute 1D Wasserstein distance for each feature.
        
        Measures the minimum cost to transform one distribution into another.
        
        Returns:
            - Dictionary: {feature_name: wasserstein_distance}. Lower = better (0 = identical distributions)
        """
        wasserstein_results = {}
        for col in self.feature_cols:
            dist = stats.wasserstein_distance(
                self.real_data[col].values,
                self.synthetic_data[col].values
            )
            wasserstein_results[col] = float(dist)
        return wasserstein_results
    
    def feature_correlation_error(self) -> float:
        """
        Compare correlation matrices between real and synthetic data.
        
        Uses Frobenius norm: ||C_real - C_syn||_F
        
        Returns:
            - Correlation matrix difference (0 = perfect match)
        """
        corr_real = np.nan_to_num(self.real_data.corr().values)
        corr_syn  = np.nan_to_num(self.synthetic_data.corr().values)
        return float(np.linalg.norm(corr_real - corr_syn, 'fro'))
    
    def chi_squared_test(self, n_bins: int = 10) -> Dict[str, Tuple[float, float]]:
        """
        Chi-squared test for goodness of fit (per feature).
        
        Discretizes continuous features into bins and tests if frequencies match.
        
        Parameters:
            - n_bins: Number of bins for discretization
        
        Returns:
            - Dictionary: {feature_name: (chi2_statistic, p_value)}
        """
        chi2_results = {}
        
        for col in self.feature_cols:
            real_vals = self.real_data[col].values
            syn_vals  = self.synthetic_data[col].values
            
            # Create bins based on real data range
            bins = np.linspace(real_vals.min(), real_vals.max(), n_bins + 1)
            
            # Compute histograms
            real_counts, _ = np.histogram(real_vals, bins=bins)
            syn_counts, _  = np.histogram(syn_vals, bins=bins)
            
            # Avoid division by zero
            real_counts = real_counts + 1
            syn_counts  = syn_counts + 1
            
            # Normalize to same scale
            syn_counts_normalized = syn_counts * (real_counts.sum() / syn_counts.sum())
            
            # Chi-squared test
            chi2_stat = np.sum((real_counts - syn_counts_normalized)**2 / syn_counts_normalized)
            p_value   = 1 - stats.chi2.cdf(chi2_stat, df=n_bins - 1)
            
            chi2_results[col] = (float(chi2_stat), float(p_value))
        
        return chi2_results
    
    def mean_absolute_percentage_error(self) -> Dict[str, float]:
        """
        Compare mean and std of each feature between real and synthetic.
        
        Returns:
            - Dictionary: {feature_name: MAPE_percentage}
        """
        mape_results = {}
        
        for col in self.feature_cols:
            real_mean = self.real_data[col].mean()
            syn_mean  = self.synthetic_data[col].mean()
            
            if abs(real_mean) > 1e-6:
                mape = abs(real_mean - syn_mean) / abs(real_mean) * 100
            else:
                mape = 0.0
            
            mape_results[col] = float(mape)
        
        return mape_results
    
    def generate_report(self) -> Dict:
        """
        Generate comprehensive validation report.
        
        Returns:
            - Dictionary with all validation metrics and quality assessment
        """
        print("Computing validation metrics...")
        
        # Compute all metrics
        bic = self.compute_bic_score()
        mmd = self.maximum_mean_discrepancy()
        corr_error = self.feature_correlation_error()
        ks_tests = self.kolmogorov_smirnov_test()
        wasserstein = self.wasserstein_distance()
        chi2_tests = self.chi_squared_test()
        mape = self.mean_absolute_percentage_error()
        
        # Extract p-values from KS tests
        ks_pvalues = {k: v[1] for k, v in ks_tests.items()}
        
        # Summary statistics
        ks_pass_rate = np.mean([p > 0.05 for p in ks_pvalues.values()])
        avg_wasserstein = np.mean(list(wasserstein.values()))
        avg_mape = np.mean(list(mape.values()))
        
        # Quality assessment
        quality_checks = {
            'ks_pass_rate': ks_pass_rate > 0.7,  # >70% features pass KS test
            'mmd_good': mmd < 0.1,                # MMD < 0.1
            'correlation_good': corr_error < 2.0, # Frobenius norm < 2
            'mape_good': avg_mape < 10.0          # <10% average error
        }
        
        quality_score = sum(quality_checks.values()) / len(quality_checks)
        
        if quality_score >= 0.75:
            overall_quality = 'Excellent'
        elif quality_score >= 0.5:
            overall_quality = 'Good'
        elif quality_score >= 0.25:
            overall_quality = 'Acceptable'
        else:
            overall_quality = 'Needs Improvement'
        
        report = {
            'bic_score': bic,
            'mmd': mmd,
            'correlation_error': corr_error,
            'ks_tests': ks_tests,
            'chi2_tests': chi2_tests,
            'wasserstein_distances': wasserstein,
            'mape_per_feature': mape,
            'quality_summary': {
                'ks_pass_rate': ks_pass_rate,
                'avg_wasserstein': avg_wasserstein,
                'avg_mape': avg_mape,
                'quality_checks': quality_checks,
                'quality_score': quality_score,
                'overall_quality': overall_quality
            }
        }
        
        return report
    
    def print_report(self, report: Optional[Dict] = None):
        """
        Pretty-print validation report.
        
        Parameters:
            - report: Report dictionary (if None, generates new report)
        """
        if report is None:
            report = self.generate_report()
        
        print("\n" + "="*70)
        print(" "*20 + "SYNTHETIC DATA VALIDATION REPORT")
        print("="*70)
        
        print(f"\n📊 DISTRIBUTION SIMILARITY METRICS:")
        print(f"  • BIC Score:           {report['bic_score']:.2f} (lower is better)")
        print(f"  • MMD:                 {report['mmd']:.4f} (0 = identical)")
        print(f"  • Correlation Error:   {report['correlation_error']:.4f} (0 = perfect)")
        
        print(f"\n📈 PER-FEATURE METRICS:")
        print(f"  • KS Test Pass Rate:   {report['quality_summary']['ks_pass_rate']:.1%}")
        print(f"  • Avg Wasserstein:     {report['quality_summary']['avg_wasserstein']:.4f}")
        print(f"  • Avg MAPE:            {report['quality_summary']['avg_mape']:.2f}%")
        
        print(f"\n✅ QUALITY CHECKS:")
        for check, passed in report['quality_summary']['quality_checks'].items():
            status = "✓" if passed else "✗"
            print(f"  {status} {check.replace('_', ' ').title()}")
        
        print(f"\n🎯 OVERALL QUALITY: {report['quality_summary']['overall_quality']}")
        print("="*70 + "\n")
# =================================================================================================================================== #