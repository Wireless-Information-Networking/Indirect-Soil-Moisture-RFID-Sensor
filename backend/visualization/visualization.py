# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Contains helper functions and classes to plot data.                                                                                 #               
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import os                                                # Operating system dependent functionality.                                  #
import pyro                                              # Probabilistic programming library built on PyTorch.                        #
import torch                                             # Tensor computation library with GPU acceleration.                          #
import pandas                                   as pd    # Data manipulation and analysis.                                            #
import matplotlib.pyplot                        as plt   # Data visualization.                                                        #
import seaborn                                  as sns   # Statistical data visualization based on matplotlib.                        #
import numpy                                    as np    # Mathematical functions.                                                    #
import backend.vwc_estimator.regression1        as reg1  # Regression module for the first regression model.                          #
import backend.vwc_estimator.regression2_2      as reg2  # Regression module for the second regression model.                         #
from   matplotlib.gridspec import GridSpec               # Flexible grid layout for subplots.                                         #
from   pyro                import distributions as dist  # Probabilistic distributions.                                               #
from   scipy.stats         import gaussian_kde           # Kernel Density Estimation for continuous distributions.                    #
from   sklearn.metrics     import r2_score               # R² score for regression evaluation.                                        #
from   scipy.stats         import norm                   # Normal distribution functions.                                             #
from   pathlib             import Path                   # Object-oriented filesystem paths.                                          #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- COLOR PALETTE ----------------------------------------------------------- #
COLOR_PRIMARY    = '#DC143C'   # Crimson red                                                                                          #
COLOR_SECONDARY  = '#8B0000'   # Dark red                                                                                             #
COLOR_TERTIARY   = '#000000'   # Black                                                                                                #
COLOR_GRAY       = '#4A4A4A'   # Dark gray                                                                                            #
COLOR_LIGHT_GRAY = '#808080'   # Medium gray                                                                                          #
# =================================================================================================================================== #


# =================================================================================================================================== #
# -------------------------------------------------------- PLOTTING FUNCTIONS ------------------------------------------------------- #
def plot_rssi_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:            
    """                                                                                                                               
    Plots RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of RSSI as the distance changes, so visualy see if a Friis-like behavior is observed.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Calculate far-field distances
    if 'lambda' in filtered_df.columns:
        min_wavelength = filtered_df['lambda'].min()
        far_field_2lambda = 2 * min_wavelength
        far_field_3lambda = 3 * min_wavelength
    else:
        far_field_2lambda = None
        far_field_3lambda = None

    # STEP 3: Create the plot with red/black palette
    fig = plt.figure(figsize=(6, 4))
    
    # Custom red/black palette for antennas
    antenna_colors = {1: COLOR_PRIMARY, 2: COLOR_TERTIARY}
    antenna_markers = {1: 'o', 2: 's'}
    
    for ant in filtered_df['antenna'].unique():
        ant_data = filtered_df[filtered_df['antenna'] == ant]
        plt.scatter(ant_data['distance'], ant_data['rssi'], 
                   color=antenna_colors.get(ant, COLOR_GRAY),
                   marker=antenna_markers.get(ant, 'o'),
                   label=f'Antenna {ant}', s=30, alpha=0.7, edgecolors='k', linewidths=0.5)
    
    # Add far-field distance markers
    if far_field_2lambda is not None:
        plt.axvline(far_field_2lambda, color=COLOR_SECONDARY, linestyle='--', 
                   linewidth=1.5, alpha=0.7, label=f'Far-field (2$\lambda$ = {far_field_2lambda:.2f} m)')
    if far_field_3lambda is not None:
        plt.axvline(far_field_3lambda, color=COLOR_GRAY, linestyle=':', 
                   linewidth=1.5, alpha=0.7, label=f'3$\lambda$ = {far_field_3lambda:.2f} m')
    
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    
    plt.title(f'RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('RSSI [dBm]')
    plt.legend(title='', frameon=True, loc='best')
    plt.grid(True, alpha=0.3, color=COLOR_LIGHT_GRAY, linestyle=':')
    plt.tight_layout()

    return fig


def plot_rssi_vs_distance_log(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:            
    """                                                                                                                               
    Plots RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of RSSI as the distance changes, so visualy see if a Friis-like behavior is observed.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Calculate far-field distances
    if 'lambda' in filtered_df.columns:
        min_wavelength = filtered_df['lambda'].min()
        far_field_2lambda = 2 * min_wavelength
        far_field_3lambda = 3 * min_wavelength
    else:
        far_field_2lambda = None
        far_field_3lambda = None

    # STEP 3: Create the plot with red/black palette
    fig = plt.figure(figsize=(6, 4))
    
    # Custom palette for antennas
    antenna_colors = {1: COLOR_PRIMARY, 2: COLOR_TERTIARY}
    antenna_markers = {1: 'o', 2: 's'}
    
    for ant in filtered_df['antenna'].unique():
        ant_data = filtered_df[filtered_df['antenna'] == ant]
        plt.scatter(ant_data['distance'], ant_data['rssi'], 
                   color=antenna_colors.get(ant, COLOR_GRAY),
                   marker=antenna_markers.get(ant, 'o'),
                   label=f'Antenna {ant}', s=30, alpha=0.7, edgecolors='k', linewidths=0.5)
    
    # Add far-field distance markers
    if far_field_2lambda is not None:
        plt.axvline(far_field_2lambda, color=COLOR_SECONDARY, linestyle='--', 
                   linewidth=1.5, alpha=0.7, label=f'Far-field (2$\lambda$ = {far_field_2lambda:.2f} m)')
    if far_field_3lambda is not None:
        plt.axvline(far_field_3lambda, color=COLOR_GRAY, linestyle=':', 
                   linewidth=1.5, alpha=0.7, label=f'3$\lambda$ = {far_field_3lambda:.2f} m')
    
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'

    plt.xscale('log')
    
    plt.title(f'RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('RSSI [dBm]')
    plt.legend(title='', frameon=True, loc='best')
    plt.grid(True, alpha=0.3, color=COLOR_LIGHT_GRAY, linestyle=':')
    plt.tight_layout()

    return fig


def plot_rssi_vs_distance_log2(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:            
    """                                                                                                                               
    Plots RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of RSSI as the distance changes, so visualy see if a Friis-like behavior is observed.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Calculate far-field distances
    if 'lambda' in filtered_df.columns:
        min_wavelength = filtered_df['lambda'].min()
        far_field_2lambda = 2 * min_wavelength
        far_field_3lambda = 3 * min_wavelength
    else:
        far_field_2lambda = None
        far_field_3lambda = None

    # STEP 3: Create the plot with red/black palette
    fig = plt.figure(figsize=(6, 4))
    
    # Custom palette for antennas
    antenna_colors = {1: COLOR_PRIMARY, 2: COLOR_TERTIARY}
    antenna_markers = {1: 'o', 2: 's'}
    
    for ant in filtered_df['antenna'].unique():
        ant_data = filtered_df[filtered_df['antenna'] == ant]
        plt.scatter(np.log10(ant_data['distance']), ant_data['rssi'], 
                   color=antenna_colors.get(ant, COLOR_GRAY),
                   marker=antenna_markers.get(ant, 'o'),
                   label=f'Antenna {ant}', s=30, alpha=0.7, edgecolors='k', linewidths=0.5)
    
    # Add far-field distance markers
    if far_field_2lambda is not None:
        plt.axvline(np.log10(far_field_2lambda), color=COLOR_SECONDARY, linestyle='--', 
                   linewidth=1.5, alpha=0.7, label=f'Far-field (2$\lambda$ = {far_field_2lambda:.2f} m)')
    if far_field_3lambda is not None:
        plt.axvline(np.log10(far_field_3lambda), color=COLOR_GRAY, linestyle=':', 
                   linewidth=1.5, alpha=0.7, label=f'3$\lambda$ = {far_field_3lambda:.2f} m')
    
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    
    plt.title(f'RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [log10(m)]')
    plt.ylabel('RSSI [dBm]')
    plt.legend(title='', frameon=True, loc='best')
    plt.grid(True, alpha=0.3, color=COLOR_LIGHT_GRAY, linestyle=':')
    plt.tight_layout()

    return fig
    

def plot_phase_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:
    """
    Plots Phase vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of Phase as the distance changes.
    
    There are optional filtering parameters available.
    
    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].
        
    Returns:
            - None
    """

    # STEP 1: Filter the DataFrame
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Calculate far-field distances
    if 'lambda' in filtered_df.columns:
        min_wavelength    = filtered_df['lambda'].min()
        far_field_2lambda = 2 * min_wavelength
        far_field_3lambda = 3 * min_wavelength
    else:
        far_field_2lambda = None
        far_field_3lambda = None

    # STEP 3: Calculate expected phase if frequency is known
    expected_phase_deg = None
    expected_phase_unwrapped_deg = None
    
    if frequencyMHz is not None and len(filtered_df) > 0:
        # Get wavelength from data or calculate it
        if 'lambda' in filtered_df.columns:
            wavelength = filtered_df['lambda'].iloc[0]
        else:
            c = 3e8  # Speed of light in m/s
            wavelength = c / (frequencyMHz * 1e6)
        
        # Sort by distance for smooth plotting
        distances_sorted = np.sort(filtered_df['distance'].unique())
        
        # Expected phase = (4π * distance / λ) for round-trip
        expected_phase_rad = 4 * np.pi * distances_sorted / wavelength
        
        # Convert to degrees and wrap to [-180, 180] range
        expected_phase_deg = np.degrees(expected_phase_rad)
        expected_phase_deg = ((expected_phase_deg + 180) % 360) - 180  # Wrap to [-180, 180]
        
        # Compute unwrapped phase (continuous)
        expected_phase_unwrapped_deg = np.degrees(expected_phase_rad)

    # STEP 4: Create the plot
    plt.figure(figsize=(8, 5))
    
    antenna_colors = {1: COLOR_PRIMARY, 2: COLOR_TERTIARY}
    antenna_markers = {1: 'o', 2: 's'}
    
    for ant in filtered_df['antenna'].unique():
        ant_data = filtered_df[filtered_df['antenna'] == ant]
        plt.scatter(ant_data['distance'], ant_data['phase'], 
                   color=antenna_colors.get(ant, COLOR_GRAY),
                   marker=antenna_markers.get(ant, 'o'),
                   label=f'Antenna {ant}', s=30, alpha=0.7, edgecolors='k', linewidths=0.5)
    
    # Plot expected phase if calculated
    if expected_phase_deg is not None:
        # Wrapped phase (-180 to +180°)
        plt.plot(distances_sorted, expected_phase_deg, 
                linewidth=2, linestyle='--', color=COLOR_SECONDARY, 
                label=f'Expected (wrapped, λ={wavelength*1000:.1f} mm)', 
                alpha=0.8, zorder=1)
        
        # Unwrapped phase (wrapped to [-180, 180] for comparison)
        plt.plot(distances_sorted, ((expected_phase_unwrapped_deg + 180) % 360) - 180, 
                linewidth=1.5, linestyle=':', color=COLOR_GRAY, 
                label='Expected (unwrapped, wrapped to ±180°)', 
                alpha=0.6, zorder=0)
    
    # Add far-field markers
    if far_field_2lambda is not None:
        plt.axvline(far_field_2lambda, color=COLOR_SECONDARY, linestyle='--', 
                   linewidth=1.5, alpha=0.5, label=f'Far-field (2λ = {far_field_2lambda:.2f} m)', zorder=0)
    if far_field_3lambda is not None:
        plt.axvline(far_field_3lambda, color=COLOR_GRAY, linestyle=':', 
                   linewidth=1.5, alpha=0.5, label=f'3λ = {far_field_3lambda:.2f} m', zorder=0)
    
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    
    plt.title(f'Phase vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('Phase [degrees]')
    
    # Set y-axis limits
    plt.ylim(-180, 180)
    
    # Add horizontal lines at phase boundaries
    plt.axhline(0, color=COLOR_LIGHT_GRAY, linestyle='-', linewidth=0.5, alpha=0.5)
    plt.axhline(-180, color=COLOR_LIGHT_GRAY, linestyle=':', linewidth=0.5, alpha=0.5)
    plt.axhline(180, color=COLOR_LIGHT_GRAY, linestyle=':', linewidth=0.5, alpha=0.5)
    
    plt.legend(title='', frameon=True, loc='best', fontsize=9)
    plt.grid(True, alpha=0.3, color=COLOR_LIGHT_GRAY, linestyle=':')
    plt.tight_layout()


def plot_differential_rssi_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None) -> None:
    """
    Plots Differential RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of Differential RSSI as the distance changes.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]

    # STEP 2: Obtain differential RSSI
    antenna1_df = filtered_df[filtered_df['antenna'] == 1][['distance', 'rssi', 'lambda']].rename(columns={'rssi': 'rssi_antenna1'})
    antenna2_df = filtered_df[filtered_df['antenna'] == 2][['distance', 'rssi', 'lambda']].rename(columns={'rssi': 'rssi_antenna2'})
    merged_df = pd.merge(antenna1_df, antenna2_df, on=['distance', 'lambda'])
    merged_df['differential_rssi'] = merged_df['rssi_antenna1'] - merged_df['rssi_antenna2']

    # STEP 3: Calculate far-field distances
    if 'lambda' in merged_df.columns:
        min_wavelength = merged_df['lambda'].min()
        far_field_2lambda = 2 * min_wavelength
        far_field_3lambda = 3 * min_wavelength
    else:
        far_field_2lambda = None
        far_field_3lambda = None

    # STEP 4: Create the plot
    plt.figure(figsize=(6, 4))
    plt.scatter(merged_df['distance'], merged_df['differential_rssi'], 
               color=COLOR_PRIMARY, s=30, alpha=0.7, edgecolors='k', linewidths=0.5)
    
    # Add zero reference line
    plt.axhline(0, color=COLOR_TERTIARY, linestyle='-', linewidth=1, alpha=0.5)
    
    # Add far-field markers
    if far_field_2lambda is not None:
        plt.axvline(far_field_2lambda, color=COLOR_SECONDARY, linestyle='--', 
                   linewidth=1.5, alpha=0.7, label=f'Far-field (2$\lambda$ = {far_field_2lambda:.2f} m)')
    if far_field_3lambda is not None:
        plt.axvline(far_field_3lambda, color=COLOR_GRAY, linestyle=':', 
                   linewidth=1.5, alpha=0.7, label=f'3$\lambda$ = {far_field_3lambda:.2f} m')
    
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    
    plt.title(f'Differential RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('Differential RSSI [dB]')
    plt.legend(frameon=True, loc='best')
    plt.grid(True, alpha=0.3, color=COLOR_LIGHT_GRAY, linestyle=':')
    plt.tight_layout()


def plot_all_combinations(dataFrame: pd.DataFrame, tagID: str, output_dir: str = None) -> None:
    """
    Generate plots for all combinations of frequency, power, and antenna for a specific tag.
    
    Parameters:
        - dataFrame   [pd.DataFrame] : The DataFrame containing the data to plot.
        - tagID       [str]          : The ID of the tag to filter and plot.
        - output_dir  [str | None]   : Optional. Directory to save the plots. If None, plots are displayed.
        
    Returns:
        - None
    """
    # Filter data
    tag_data = dataFrame[dataFrame['EPC'] == tagID]
    
    if tag_data.empty:
        print(f"No data found for tag {tagID}")
        return
    
    # Get unique values for each parameter
    frequencies = sorted(tag_data['frequencyMHz'].unique())
    powers = sorted(tag_data['power_dbm'].unique())
    antennas = sorted(tag_data['antenna'].unique())
    print(f"Plotting for tag: {tagID}")
    print(f"Frequencies: {frequencies}")
    print(f"Powers: {powers}")
    print(f"Antennas: {antennas}")
    
    # Create output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # PLOT 1: Individual combinations of frequency and power (all antennas together)
    for freq in frequencies:
        for power in powers:
            # RSSI vs Distance
            plot_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
            
            # Phase vs Distance
            plot_phase_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
            
            # Differential RSSI vs Distance
            plot_differential_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'diff_rssi_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
    
    # PLOT 2: Individual combinations of frequency, power, and antenna
    for freq in frequencies:
        for power in powers:
            for ant in antennas:
                # RSSI vs Distance (per antenna)
                plot_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq, antenna=ant)
                if output_dir:
                    plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_freq{freq}_pow{power}_ant{ant}.png'), dpi=300)
                    plt.close()
                else:
                    plt.show()
                
                # Phase vs Distance (per antenna)
                plot_phase_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq, antenna=ant)
                if output_dir:
                    plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_freq{freq}_pow{power}_ant{ant}.png'), dpi=300)
                    plt.close()
                else:
                    plt.show()
    
    # PLOT 3: All data together (no filtering)
    plot_rssi_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    plot_phase_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    plot_differential_rssi_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'diff_rssi_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    print(f"Completed plotting for tag {tagID}")


def plot_beta_posterior(guide, show_prior=True, ns=10000):
    """
    Plot the posterior distribution of beta parameter with continuous PDF.

    Parameters:
        - guide      [Pyro.guide] : The variational guide used for inference.
        - show_prior [bool]       : Whether to plot the prior distribution.
        - ns         [int]        : Number of samples to draw from the posterior.

    Returns:
        - fig        [matplotlib.figure.Figure] : The generated plot figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Sample beta from the posterior
    with torch.no_grad():
        beta_samples = []
        for _ in range(ns):
            sample = guide()
            if "beta" in sample:
                beta_samples.append(sample["beta"].item())
        beta_samples = np.array(beta_samples)
    
    # Posterior
    post_kde  = gaussian_kde(beta_samples)
    post_mean = beta_samples.mean()
    post_sd   = beta_samples.std()
    
    x_min = post_mean - 4*post_sd
    x_max = post_mean + 4*post_sd
    xs    = np.linspace(x_min, x_max, 500)
    
    pdf_post = post_kde(xs)
    ax.plot(xs, pdf_post, label=rf'Posterior ($\mu={post_mean:.2f}, \sigma={post_sd:.2f}$)', linewidth=2.5, color='blue')
    ax.fill_between(xs, pdf_post, alpha=0.3, color='blue')
    
    # Prior: N(2, 0.5) from model definition
    if show_prior:
        prior_mean = 2.0
        prior_sd   = 0.5
        xs_prior   = np.linspace(prior_mean - 4*prior_sd, prior_mean + 4*prior_sd, 500)
        pdf_prior  = norm.pdf(xs_prior, loc=prior_mean, scale=prior_sd)
        ax.plot(xs_prior, pdf_prior, label=r'Prior ($\mu=2.0, \sigma=0.5$)', linewidth=2, linestyle='--', color='gray', alpha=0.8)
    
    ax.set_xlabel(r'$\beta$ (path loss exponent)')
    ax.set_ylabel(r'Probability density')
    ax.set_title(r'Posterior Distribution of $\beta$')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_prior_vs_posterior_scalar(prior_samples, guide, name, plot_name, ns=10000):
    """
    Plot prior vs posterior for a scalar parameter using continuous PDFs.
    
    Parameters:
        - prior_samples [dict]          : Dictionary of prior samples for parameters.
        - guide         [Pyro.guide]    : The variational guide used for inference.
        - name          [str]           : The name of the parameter to plot.
        - plot_name     [str]           : The display name of the parameter for labeling.
        - ns            [int]           : Number of samples to draw from the posterior.

    Returns:
        - fig           [matplotlib.figure.Figure] : The generated plot figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Prior
    if name in prior_samples:
        prior        = prior_samples[name].detach().cpu().numpy().flatten()
        prior_kde    = gaussian_kde(prior)
        x_min, x_max = prior.min(), prior.max()
        x_range      = x_max - x_min
        xs           = np.linspace(x_min - 0.2*x_range, x_max + 0.2*x_range, 500)
        ax.plot(xs, prior_kde(xs), label=r'Prior', linewidth=2, alpha=0.8, color='gray', linestyle='--')
        ax.fill_between(xs, prior_kde(xs), alpha=0.15, color='gray')
    
    # Posterior
    with torch.no_grad():
        posterior_samples = []
        for _ in range(ns):
            sample = guide()
            if name in sample:
                val = sample[name]
                if val.dim() == 0:
                    posterior_samples.append(val.item())
                elif val.numel() == 1:
                    posterior_samples.append(val.flatten()[0].item())
                else:
                    posterior_samples.append(val.mean().item())
        
        if posterior_samples:
            post_array = np.array(posterior_samples)
            post_kde   = gaussian_kde(post_array)
            post_mean  = post_array.mean()
            post_sd    = post_array.std()
            
            x_min, x_max = post_array.min(), post_array.max()
            x_range      = x_max - x_min
            xs           = np.linspace(x_min - 0.2*x_range, x_max + 0.2*x_range, 500)
            ax.plot(xs, post_kde(xs), label=rf'Posterior ($\mu={post_mean:.2f}, \sigma={post_sd:.2f}$)', linewidth=2.5, alpha=0.9, color='blue')
            ax.fill_between(xs, post_kde(xs), alpha=0.3, color='blue')
    
    # Format name for LaTeX
    latex_name = plot_name
    ax.set_xlabel(rf'${latex_name}$')
    ax.set_ylabel(r'Probability Density')
    ax.set_title(rf'Prior vs Posterior: {latex_name}')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_predicted_vs_observed(y_true, y_mean):
    """
    Plot predicted vs observed with LaTeX formatting.

    Parameters:
        - y_true [torch.Tensor] : True observed values.
        - y_mean [torch.Tensor] : Predicted mean values.

    Returns:
        - fig    [matplotlib.figure.Figure] : The generated plot figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    yt      = y_true.detach().cpu().numpy()
    ym      = y_mean.detach().cpu().numpy()
    
    ax.scatter(yt, ym, s=30, alpha=0.6, edgecolors='k', linewidth=0.25)
    
    # Perfect prediction line
    lo = min(yt.min(), ym.min())
    hi = max(yt.max(), ym.max())
    ax.plot([lo, hi], [lo, hi], 'r--', linewidth=2, label=r'Perfect prediction')
    
    # Compute R²
    r2 = r2_score(yt, ym)
    
    ax.set_xlabel(r'Observed RSSI (dBm)')
    ax.set_ylabel(r'Predicted mean (dBm)')
    ax.set_title(r'Calibration: Predicted vs Observed')
    ax.text(0.05, 0.95, rf'$R^2 = {r2:.3f}$', transform=ax.transAxes, fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    return fig


def plot_residuals_vs_base(resid, base_term):
    """
    Plot residuals with LaTeX formatting.
    
    Parameters:
        - resid     [torch.Tensor] : Residuals (observed - predicted).
        - base_term [torch.Tensor] : Base term (20 * log10(4 * pi * D / lambda)).

    Returns:
        - fig       [matplotlib.figure.Figure] : The generated plot figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    r       = resid.detach().cpu().numpy()
    b       = base_term.detach().cpu().numpy()
    
    ax.scatter(b, r, s=30, alpha=0.6, edgecolors='k', linewidth=0.25)
    ax.axhline(0, color='r', linestyle='--', linewidth=2, label=r'Zero residual')
    
    # Add ±1 std lines
    std_r = r.std()
    ax.axhline(std_r, color='orange', linestyle=':', linewidth=1.5, label=rf'$\pm 1\sigma$ ({std_r:.2f} dB)')
    ax.axhline(-std_r, color='orange', linestyle=':', linewidth=1.5)
    
    ax.set_xlabel(r'Base term $= 20 \cdot \log_{10}\left(\frac{4\pi D}{\lambda}\right)$ [dB]')
    ax.set_ylabel(r'Residual (obs $-$ pred) [dB]')
    ax.set_title(r'Residuals vs Distance/Frequency Geometry')
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_posterior_predictive(df, guide, mapping, tie_rx_to_tx=True, filter_power=None, filter_freq=None, ns=10000):
    """
    Plot observed vs predicted RSSI with 95% credible intervals (LaTeX-ready).
    
    Parameters:
        - df            [pd.DataFrame]  : DataFrame containing the data.
        - guide         [Pyro.guide]    : The variational guide used for inference.
        - mapping       [dict]          : Mapping dictionary for data preprocessing.
        - tie_rx_to_tx  [bool]          : Whether to tie RX gain to TX gain.
        - filter_power  [float | None]  : Optional. Filter data by transmission power.
        - filter_freq   [float | None]  : Optional. Filter data by frequency in MHz.
        - ns            [int]           : Number of posterior predictive samples.

    Returns:
        - fig           [matplotlib.figure.Figure] : The generated plot figure.
    """
    # Filter data
    df_plot = df.copy()
    if filter_power is not None:
        df_plot = df_plot[np.abs(df_plot['power_dbm'] - filter_power) < 0.1]
    if filter_freq is not None:
        df_plot = df_plot[np.abs(df_plot['frequencyMHz'] - filter_freq) < 1.0]
    if len(df_plot) == 0:
        print("No data after filtering!")
        return
    
    # Get predictions
    (y_mean, y_lo, y_hi, _), _ = reg1.posterior_predictive(
        df_plot, guide, mapping, ns, 
        tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=True,
        force_monostatic=True,
        keep_only_ant=mapping.get("keep_only_ant", None),
        require_tx_eq_rx=False
    )
    y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
    distances = df_plot['distance'].values
    
    # Sort by distance
    sort_idx = np.argsort(distances)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Predicted vs Observed
    ax = axes[0]
    ax.plot(y_true[sort_idx].numpy(), 'o', label=r'Observed', alpha=0.6, markersize=4, markeredgewidth=0.3, markeredgecolor='k')
    ax.plot(y_mean[sort_idx].numpy(), '-', label=r'Predicted (mean)', linewidth=2)
    ax.fill_between(range(len(sort_idx)), y_lo[sort_idx].numpy(), y_hi[sort_idx].numpy(), alpha=0.3, label=r'95\% CI')
    ax.set_xlabel(r'Measurement (sorted by distance)')
    ax.set_ylabel(r'RSSI (dBm)')
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    title = r'Posterior Predictive Check'
    if filter_power: 
        title += rf' ($P_{{TX}}={filter_power}$ dBm)'
    if filter_freq: 
        title += rf' ($f={filter_freq}$ MHz)'
    ax.set_title(title)
    
    # Plot 2: Residuals vs Distance
    ax = axes[1]
    residuals = (y_true - y_mean).numpy()
    ax.scatter(distances, residuals, alpha=0.5, s=15, edgecolors='k', linewidth=0.3)
    ax.axhline(0, color='r', linestyle='--', linewidth=2, label=r'Zero residual')
    std_resid = residuals.std()
    ax.axhline(std_resid, color='orange', linestyle=':', linewidth=1.5, label=rf'$\pm 1\sigma$ ({std_resid:.2f} dB)')
    ax.axhline(-std_resid, color='orange', linestyle=':', linewidth=1.5)
    ax.set_xlabel(r'Distance (m)')
    ax.set_ylabel(r'Residual (dBm)')
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_title(r'Residuals vs Distance')
    
    plt.tight_layout()
    return fig


@torch.no_grad()
def plot_single_sample_posterior_pdf(df, guide, mapping, sample_idx, ns=10000, tie_rx_to_tx=True, learn_rssi_offset=True, force_monostatic=True):
    """
    For a single measurement, plot the posterior predictive PDF of RSSI.
    
    Parameters:
        - df                [pd.DataFrame]  : DataFrame containing the data.
        - guide             [Pyro.guide]    : The variational guide used for inference.
        - mapping           [dict]          : Mapping dictionary for data preprocessing.
        - sample_idx        [int]           : Index of the sample in df to plot.
        - ns                [int]           : Number of posterior predictive samples.
        - tie_rx_to_tx      [bool]          : Whether to tie RX gain to TX gain.
        - learn_rssi_offset [bool]          : Whether to learn RSSI offset.
        - force_monostatic  [bool]          : Whether to force monostatic configuration.
    
    Returns:
        - fig                [matplotlib.figure.Figure] : The generated plot figure."""
    
    df_single  = df.iloc[[sample_idx]].copy()
    y_true_val = df_single['rssi'].values[0]

    # Get posterior predictive samples
    (_, _, _, y_samples), _ = reg1.posterior_predictive(
        df_single, guide, mapping, ns, 
        tie_rx_to_tx=tie_rx_to_tx, 
        learn_rssi_offset=learn_rssi_offset, 
        force_monostatic=force_monostatic,
        keep_only_ant=mapping.get("keep_only_ant", None),
        require_tx_eq_rx=False
    )
    y_samples_np = y_samples.squeeze().detach().cpu().numpy()

    # Create KDE
    kde = gaussian_kde(y_samples_np)
    
    # Statistics
    mean_pred = y_samples_np.mean()
    std_pred  = y_samples_np.std()
    lo_95     = np.percentile(y_samples_np, 2.5)
    hi_95     = np.percentile(y_samples_np, 97.5)
    
    # X-axis range: ±4 std from mean
    x_min = mean_pred - 4*std_pred
    x_max = mean_pred + 4*std_pred
    xs    = np.linspace(x_min, x_max, 500)
    pdf   = kde(xs)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot smooth PDF curve
    ax.plot(xs, pdf, linewidth=3, color='steelblue', label='Posterior predictive', zorder=3)
    ax.fill_between(xs, pdf, alpha=0.25, color='steelblue', zorder=1)
    
    # Highlight 95% credible interval
    mask = (xs >= lo_95) & (xs <= hi_95)
    ax.fill_between(xs[mask], pdf[mask], alpha=0.4, color='dodgerblue', label=f'95\% CI: [{lo_95:.2f}, {hi_95:.2f}]', zorder=2)
    
    # Add vertical lines for key statistics
    ax.axvline(y_true_val, color='red', linewidth=2.5, linestyle='--', label=f'Observed: {y_true_val:.2f} dBm', zorder=4)
    ax.axvline(mean_pred, color='darkblue', linewidth=2, linestyle='-', alpha=0.7, label=f'Mean: {mean_pred:.2f} dBm', zorder=4)
    
    # Annotations
    ax.set_xlabel('RSSI (dBm)', fontsize=12)
    ax.set_ylabel('Probability density', fontsize=12)
    ax.set_title(f'Posterior Predictive Distribution (Sample {sample_idx})', fontsize=13, fontweight='bold')
    ax.legend(frameon=True, loc='best', fontsize=10)
    ax.grid(True, alpha=0.25, linestyle=':', linewidth=0.5)
    
    # Add text box with statistics
    textstr = f'$\mu$ = {mean_pred:.2f} dBm\n$\sigma$ = {std_pred:.2f} dB\n' \
              f'Residual = {y_true_val - mean_pred:.2f} dB'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    return fig


@torch.no_grad()
def plot_single_sample_posterior_pdf2(df, guide, mapping, sample_idx, ns=10000, tie_rx_to_tx=True, learn_rssi_offset=True, force_monostatic=True):
    """
    For a single measurement, plot the posterior predictive PDF of RSSI.
    
    Parameters:
        - df                [pd.DataFrame]  : DataFrame containing the data.
        - guide             [Pyro.guide]    : The variational guide used for inference.
        - mapping           [dict]          : Mapping dictionary for data preprocessing.
        - sample_idx        [int]           : Index of the sample in df to plot.
        - ns                [int]           : Number of posterior predictive samples.
        - tie_rx_to_tx      [bool]          : Whether to tie RX gain to TX gain.
        - learn_rssi_offset [bool]          : Whether to learn RSSI offset.
        - force_monostatic  [bool]          : Whether to force monostatic configuration.
    
    Returns:
        - fig                [matplotlib.figure.Figure] : The generated plot figure."""
    
    df_single = df.iloc[[sample_idx]].copy()
    y_true_val = df_single['rssi'].values[0]

    # Get posterior predictive samples
    (_, _, _, y_samples), _ = reg2.posterior_predictive(
        df_single, guide, mapping, ns, 
        tie_rx_to_tx=tie_rx_to_tx, 
        learn_rssi_offset=learn_rssi_offset, 
        force_monostatic=force_monostatic,
        keep_only_ant=mapping.get("keep_only_ant", None),
        require_tx_eq_rx=False
    )
    y_samples_np = y_samples.squeeze().detach().cpu().numpy()

    # Create KDE
    kde = gaussian_kde(y_samples_np)
    
    # Statistics
    mean_pred = y_samples_np.mean()
    std_pred  = y_samples_np.std()
    lo_95     = np.percentile(y_samples_np, 2.5)
    hi_95     = np.percentile(y_samples_np, 97.5)
    
    # X-axis range: ±4 std from mean
    x_min = mean_pred - 4*std_pred
    x_max = mean_pred + 4*std_pred
    xs    = np.linspace(x_min, x_max, 500)
    pdf   = kde(xs)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot smooth PDF curve
    ax.plot(xs, pdf, linewidth=3, color='steelblue', label='Posterior predictive', zorder=3)
    ax.fill_between(xs, pdf, alpha=0.25, color='steelblue', zorder=1)
    
    # Highlight 95% credible interval
    mask = (xs >= lo_95) & (xs <= hi_95)
    ax.fill_between(xs[mask], pdf[mask], alpha=0.4, color='dodgerblue', label=f'95\% CI: [{lo_95:.2f}, {hi_95:.2f}]', zorder=2)
    
    # Add vertical lines for key statistics
    ax.axvline(y_true_val, color='red', linewidth=2.5, linestyle='--', label=f'Observed: {y_true_val:.2f} dBm', zorder=4)
    ax.axvline(mean_pred, color='darkblue', linewidth=2, linestyle='-', alpha=0.7, label=f'Mean: {mean_pred:.2f} dBm', zorder=4)
    
    # Annotations
    ax.set_xlabel('RSSI (dBm)', fontsize=12)
    ax.set_ylabel('Probability density', fontsize=12)
    ax.set_title(f'Posterior Predictive Distribution (Sample {sample_idx})', fontsize=13, fontweight='bold')
    ax.legend(frameon=True, loc='best', fontsize=10)
    ax.grid(True, alpha=0.25, linestyle=':', linewidth=0.5)
    
    # Add text box with statistics
    textstr = f'$\mu$ = {mean_pred:.2f} dBm\n$\sigma$ = {std_pred:.2f} dB\n' \
              f'Residual = {y_true_val - mean_pred:.2f} dB'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    return fig


def plot_distance_sweep_with_friis_prior(df, guide, mapping, filter_power, filter_freq, 
                                          ns=2000, tie_rx_to_tx=True, 
                                          learn_rssi_offset=True,
                                          force_monostatic=True):
    """
    Plot RSSI vs distance with observed, posterior, and Friis prior.

    Parameters:
        - df                [pd.DataFrame]  : DataFrame containing the data.
        - guide             [Pyro.guide]    : The variational guide used for inference.
        - mapping           [dict]          : Mapping dictionary for data preprocessing.
        - filter_power      [float]         : Transmission power to filter data.
        - filter_freq       [float]         : Frequency in MHz to filter data.
        - ns                [int]           : Number of posterior predictive samples.
        - tie_rx_to_tx      [bool]          : Whether to tie RX gain to TX gain.
        - learn_rssi_offset [bool]          : Whether to learn RSSI offset.
        - force_monostatic  [bool]          : Whether to force monostatic configuration.

    Returns:
        - fig               [matplotlib.figure.Figure] : The generated plot figure.
    """
    # Filter data
    df_plot = df[
        (np.abs(df['power_dbm'] - filter_power) < 0.1) & 
        (np.abs(df['frequencyMHz'] - filter_freq) < 1.0)
    ].copy()
    
    if len(df_plot) == 0:
        print("No data matching filters!")
        return None
    
    # Sort and reset index for clean indexing
    df_plot = df_plot.sort_values('distance').reset_index(drop=True)
    
    print(f"DEBUG: Filtered df_plot has {len(df_plot)} rows")
    
    keep_only_ant = mapping.get("keep_only_ant", None)
    print(f"DEBUG: Using keep_only_ant = {keep_only_ant}")
    
    # Get posterior predictions
    (y_mean, y_lo, y_hi, _), _ = reg1.posterior_predictive(
        df_plot, 
        guide, 
        mapping, 
        ns, 
        tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=learn_rssi_offset,
        force_monostatic=force_monostatic,
        keep_only_ant=keep_only_ant,
        require_tx_eq_rx=False
    )
    
    y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
    distances = df_plot['distance'].values
    
    if keep_only_ant is not None:
        df_plot = df_plot[df_plot['antenna'] == keep_only_ant].reset_index(drop=True)
        y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
        distances = df_plot['distance'].values
    
    # Verify shapes match
    print(f"DEBUG: After antenna filter - distances.shape = {distances.shape}")
    print(f"DEBUG: y_mean.shape = {y_mean.shape}")
    print(f"DEBUG: y_true.shape = {y_true.shape}")
    
    assert len(distances) == len(y_mean) == len(y_true), \
        f"Shape mismatch: distances={len(distances)}, y_mean={len(y_mean)}, y_true={len(y_true)}"
    
    # Compute Friis with PRIOR parameters
    wavelength = 3e8 / (filter_freq * 1e6)  # meters
    
    prior_GTX  = 6.0
    prior_GRX  = 6.0
    prior_CL   = 1.0
    prior_beta = 2.0
    prior_RCS  = -5.0
    
    # Path loss terms
    L_forward = 20.0 * prior_beta * np.log10(distances) + 20.0 * np.log10(4.0 * np.pi / wavelength)
    L_return  = 20.0 * prior_beta * np.log10(distances) + 20.0 * np.log10(4.0 * np.pi / wavelength)
    
    # Full Friis equation
    friis_prior = (
        filter_power + prior_GTX - prior_CL - L_forward + 
        prior_RCS - L_return + prior_GRX - prior_CL
    )
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(distances, y_true.numpy(), s=40, alpha=0.7, 
               edgecolors='k', linewidths=0.5, label='Observed', zorder=3)
    ax.plot(distances, y_mean.numpy(), linewidth=2.5, color='blue',
            label='Posterior predictive (mean)', zorder=2)
    ax.fill_between(distances, y_lo.numpy(), y_hi.numpy(), 
                     alpha=0.3, color='blue', label='95% CI', zorder=1)
    ax.plot(distances, friis_prior, linewidth=2, linestyle='--', 
            color='orange', label='Friis equation (prior params)', 
            zorder=2, alpha=0.8)
    
    ax.set_xlabel('Distance [m]')
    ax.set_ylabel('RSSI [dBm]')
    ax.set_title(f'RSSI vs Distance (Antenna {keep_only_ant}): '
                 f'$P_{{TX}}={filter_power:.1f}$ dBm, '
                 f'$f={filter_freq:.0f}$ MHz')
    ax.legend(frameon=True, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig


@torch.no_grad()
def plot_single_sample_posterior_pdf_r2(df, guide, mapping, sample_idx, ns=10000, tie_rx_to_tx=True, learn_rssi_offset=True, force_monostatic=True, ci_method='hdi'):
    """
    For a single measurement, plot the posterior predictive PDF of RSSI for regression 2.
    
    Parameters:
        - df                [pd.DataFrame]  : DataFrame containing the data.
        - guide             [Pyro.guide]    : The variational guide used for inference.
        - mapping           [dict]          : Mapping dictionary for data preprocessing.
        - sample_idx        [int]           : Index of the sample in df to plot.
        - ns                [int]           : Number of posterior predictive samples.
        - tie_rx_to_tx      [bool]          : Whether to tie RX gain to TX gain.
        - learn_rssi_offset [bool]          : Whether to learn RSSI offset.
        - force_monostatic  [bool]          : Whether to force monostatic configuration.
    
    Returns:
        - fig                [matplotlib.figure.Figure] : The generated plot figure.
    """
    
    df_single = df.iloc[[sample_idx]].copy()
    y_true_val = df_single['rssi'].values[0]

    # Get posterior predictive samples
    (_, _, _, y_samples), _ = reg2.posterior_predictive(
        df_single, guide, mapping, ns, 
        tie_rx_to_tx=tie_rx_to_tx, 
        learn_rssi_offset=learn_rssi_offset, 
        force_monostatic=force_monostatic,
        keep_only_ant=mapping.get("keep_only_ant", None),
        require_tx_eq_rx=False,
        ci_method=ci_method
    )
    y_samples_np = y_samples.squeeze().detach().cpu().numpy()

    # Create KDE
    kde = gaussian_kde(y_samples_np)
    
    # Statistics
    mean_pred = y_samples_np.mean()
    std_pred  = y_samples_np.std()
    lo_95     = np.percentile(y_samples_np, 2.5)
    hi_95     = np.percentile(y_samples_np, 97.5)
    
    # X-axis range: ±4 std from mean
    x_min = mean_pred - 4*std_pred
    x_max = mean_pred + 4*std_pred
    xs    = np.linspace(x_min, x_max, 500)
    pdf   = kde(xs)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Plot smooth PDF curve
    ax.plot(xs, pdf, linewidth=2.5, color='blue', label='Posterior predictive', alpha=0.9)
    ax.fill_between(xs, pdf, alpha=0.3, color='blue')
    
    # Highlight 95% credible interval
    mask = (xs >= lo_95) & (xs <= hi_95)
    ax.fill_between(xs[mask], pdf[mask], alpha=0.5, color='lightblue', 
                    label=fr'95\% CI: [{lo_95:.2f}, {hi_95:.2f}]')
    
    # Add vertical lines for key statistics
    ax.axvline(y_true_val, color='red', linewidth=2, linestyle='--', 
               label=f'Observed: {y_true_val:.2f} dBm', alpha=0.8)
    ax.axvline(mean_pred, color='green', linewidth=2, linestyle='-', 
               alpha=0.7, label=f'Mean: {mean_pred:.2f} dBm')
    
    # Annotations
    ax.set_xlabel('RSSI [dBm]')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'Posterior Predictive Distribution (Sample {sample_idx})', fontweight='bold')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    
    # Add text box with statistics
    textstr = f'$\mu$ = {mean_pred:.2f} dBm\n$\sigma$ = {std_pred:.2f} dB\n' \
              f'Residual = {y_true_val - mean_pred:.2f} dB'
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)

    ax.set_ylim(bottom=0)
    ax.margins(y=0)
    
    plt.tight_layout()
    return fig


def plot_distance_sweep_r2(df, guide, mapping, filter_power, filter_freq, 
                          ns=2000, tie_rx_to_tx=True, 
                          learn_rssi_offset=True,
                          force_monostatic=True):
    """
    Plot RSSI vs distance with observed and posterior predictive for Regression 2.

    Parameters:
        - df                [pd.DataFrame]  : DataFrame containing the data.
        - guide             [Pyro.guide]    : The variational guide used for inference.
        - mapping           [dict]          : Mapping dictionary for data preprocessing.
        - filter_power      [float]         : Transmission power to filter data.
        - filter_freq       [float]         : Frequency in MHz to filter data.
        - ns                [int]           : Number of posterior predictive samples.
        - tie_rx_to_tx      [bool]          : Whether to tie RX gain to TX gain.
        - learn_rssi_offset [bool]          : Whether to learn RSSI offset.
        - force_monostatic  [bool]          : Whether to force monostatic configuration.

    Returns:
        - fig               [matplotlib.figure.Figure] : The generated plot figure.
    """
    # Filter data
    df_plot = df[
        (np.abs(df['power_dbm'] - filter_power) < 0.1) & 
        (np.abs(df['frequencyMHz'] - filter_freq) < 1.0)
    ].copy()
    
    if len(df_plot) == 0:
        print("No data matching filters!")
        return None
    
    # Sort and reset index for clean indexing
    df_plot = df_plot.sort_values('distance').reset_index(drop=True)
    
    keep_only_ant = mapping.get("keep_only_ant", None)
    
    # Get posterior predictions
    (y_mean, y_lo, y_hi, _), _ = reg2.posterior_predictive(
        df_plot, 
        guide, 
        mapping, 
        ns, 
        tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=learn_rssi_offset,
        force_monostatic=force_monostatic,
        keep_only_ant=keep_only_ant,
        require_tx_eq_rx=False
    )
    
    y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
    distances = df_plot['distance'].values
    
    if keep_only_ant is not None:
        df_plot = df_plot[df_plot['antenna'] == keep_only_ant].reset_index(drop=True)
        y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
        distances = df_plot['distance'].values
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(distances, y_true.numpy(), s=40, alpha=0.7, 
               edgecolors='k', linewidths=0.5, label='Observed', zorder=3)
    ax.plot(distances, y_mean.numpy(), linewidth=2.5, color='blue',
            label='Posterior predictive (mean)', zorder=2)
    ax.fill_between(distances, y_lo.numpy(), y_hi.numpy(), 
                     alpha=0.3, color='blue', label='95% CI', zorder=1)
    
    ax.set_xlabel('Distance [m]')
    ax.set_ylabel('RSSI [dBm]')
    ax.set_title(f'RSSI vs Distance (Antenna {keep_only_ant}): '
                 f'$P_{{TX}}={filter_power:.1f}$ dBm, '
                 f'$f={filter_freq:.0f}$ MHz')
    ax.legend(frameon=True, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig


def plot_alpha_posterior(guide, show_prior=True, ns=10000):
    """
    Plot the posterior distribution of alpha parameter (soil attenuation) with continuous PDF.

    Parameters:
        - guide      [Pyro.guide] : The variational guide used for inference.
        - show_prior [bool]       : Whether to plot the prior distribution.
        - ns         [int]        : Number of samples to draw from the posterior.

    Returns:
        - fig        [matplotlib.figure.Figure] : The generated plot figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Sample alpha from the posterior
    with torch.no_grad():
        alpha_samples = []
        for _ in range(ns):
            sample = guide()
            if "alpha" in sample:
                alpha_samples.append(sample["alpha"].item())
        alpha_samples = np.array(alpha_samples)
    
    # Posterior
    post_kde  = gaussian_kde(alpha_samples)
    post_mean = alpha_samples.mean()
    post_sd   = alpha_samples.std()
    
    x_min = post_mean - 4*post_sd
    x_max = post_mean + 4*post_sd
    xs    = np.linspace(x_min, x_max, 500)
    
    pdf_post = post_kde(xs)
    ax.plot(xs, pdf_post, label=rf'Posterior ($\mu={post_mean:.2f}, \sigma={post_sd:.2f}$)', linewidth=2.5, color='blue')
    ax.fill_between(xs, pdf_post, alpha=0.3, color='blue')
    
    # Prior: N(0, 10)
    if show_prior:
        prior_mean = 0.0
        prior_sd   = 10.0
        xs_prior   = np.linspace(prior_mean - 4*prior_sd, prior_mean + 4*prior_sd, 500)
        pdf_prior  = norm.pdf(xs_prior, loc=prior_mean, scale=prior_sd)
        ax.plot(xs_prior, pdf_prior, label=r'Prior ($\mu=0.0, \sigma=10.0$)', linewidth=2, linestyle='--', color='gray', alpha=0.8)
    
    ax.set_xlabel(r'$\alpha$ (soil attenuation coefficient)')
    ax.set_ylabel(r'Probability density')
    ax.set_title(r'Posterior Distribution of $\alpha$')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_distance_sweep2(df, guide, mapping, filter_power, filter_freq, 
                                          ns=2000, tie_rx_to_tx=True, 
                                          learn_rssi_offset=True,
                                          force_monostatic=True, ci_method='hdi'):
    """
    Plot RSSI vs distance with observed, posterior, and Friis prior.

    Parameters:
        - df                [pd.DataFrame]  : DataFrame containing the data.
        - guide             [Pyro.guide]    : The variational guide used for inference.
        - mapping           [dict]          : Mapping dictionary for data preprocessing.
        - filter_power      [float]         : Transmission power to filter data.
        - filter_freq       [float]         : Frequency in MHz to filter data.
        - ns                [int]           : Number of posterior predictive samples.
        - tie_rx_to_tx      [bool]          : Whether to tie RX gain to TX gain.
        - learn_rssi_offset [bool]          : Whether to learn RSSI offset.
        - force_monostatic  [bool]          : Whether to force monostatic configuration.
        - ci_method         [str]           : Method for credible interval calculation.

    Returns:
        - fig               [matplotlib.figure.Figure] : The generated plot figure.
    """
    # Filter data
    df_plot = df[
        (np.abs(df['power_dbm'] - filter_power) < 0.1) & 
        (np.abs(df['frequencyMHz'] - filter_freq) < 1.0)
    ].copy()
    
    if len(df_plot) == 0:
        print("No data matching filters!")
        return None
    
    # Sort and reset index for clean indexing
    df_plot = df_plot.sort_values('distance').reset_index(drop=True)
    
    print(f"DEBUG: Filtered df_plot has {len(df_plot)} rows")
    
    keep_only_ant = mapping.get("keep_only_ant", None)
    print(f"DEBUG: Using keep_only_ant = {keep_only_ant}")
    
    # Get posterior predictions
    (y_mean, y_lo, y_hi, _), _ = reg2.posterior_predictive(
        df_plot, 
        guide, 
        mapping, 
        ns, 
        tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=learn_rssi_offset,
        force_monostatic=force_monostatic,
        keep_only_ant=keep_only_ant,
        require_tx_eq_rx=False,
        ci_method=ci_method
    )
    
    y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
    distances = df_plot['distance'].values

    if keep_only_ant is not None:
        df_plot = df_plot[df_plot['antenna'] == keep_only_ant].reset_index(drop=True)
        y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
        distances = df_plot['distance'].values
    
    # Verify shapes match
    print(f"DEBUG: After antenna filter - distances.shape = {distances.shape}")
    print(f"DEBUG: y_mean.shape = {y_mean.shape}")
    print(f"DEBUG: y_true.shape = {y_true.shape}")
    
    assert len(distances) == len(y_mean) == len(y_true), \
        f"Shape mismatch: distances={len(distances)}, y_mean={len(y_mean)}, y_true={len(y_true)}"
    
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(distances, y_true.numpy(), s=40, alpha=0.7, 
               edgecolors='k', linewidths=0.5, label='Observed', zorder=3)
    ax.plot(distances, y_mean.numpy(), linewidth=2.5, color='blue',
            label='Posterior predictive (mean)', zorder=2)
    ax.fill_between(distances, y_lo.numpy(), y_hi.numpy(), 
                     alpha=0.3, color='blue', label=r'95\% CI', zorder=1)
    
    ax.set_xlabel('Distance [m]')
    ax.set_ylabel('RSSI [dBm]')
    ax.set_title(f'RSSI vs Distance (Antenna {keep_only_ant}): '
                 f'$P_{{TX}}={filter_power:.1f}$ dBm, '
                 f'$f={filter_freq:.0f}$ MHz')
    ax.legend(frameon=True, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig


def plot_distance_sweep_optimized(df, guide, mapping, filter_power, filter_freq, 
                                 ns=3000, tie_rx_to_tx=True, 
                                 learn_rssi_offset=True, force_monostatic=True, ci_method='hdi'):
    """
    Enhanced distance sweep plot with optimized uncertainty quantification.

    Parameters:
        - df                [pd.DataFrame]  : DataFrame containing the data.
        - guide             [Pyro.guide]    : The variational guide used for inference.
        - mapping           [dict]          : Mapping dictionary for data preprocessing.
        - filter_power      [float]         : Transmission power to filter data.
        - filter_freq       [float]         : Frequency in MHz to filter data.
        - ns                [int]           : Number of posterior predictive samples.
        - tie_rx_to_tx      [bool]          : Whether to tie RX gain to TX gain.
        - learn_rssi_offset [bool]          : Whether to learn RSSI offset.
        - force_monostatic  [bool]          : Whether to force monostatic configuration.
        - ci_method         [str]           : Method for credible interval calculation.

    Returns:
        - fig               [matplotlib.figure.Figure] : The generated plot figure.
    """
    # Filter data
    df_plot = df[
        (np.abs(df['power_dbm'] - filter_power) < 0.1) & 
        (np.abs(df['frequencyMHz'] - filter_freq) < 1.0)
    ].copy()
    
    if len(df_plot) == 0:
        print("No data after filtering!")
        return None
    
    # Sort and reset index for clean indexing
    df_plot = df_plot.sort_values('distance').reset_index(drop=True)
    
    print(f"DEBUG: Filtered df_plot has {len(df_plot)} rows")
    
    keep_only_ant = mapping.get("keep_only_ant", None)
    print(f"DEBUG: Using keep_only_ant = {keep_only_ant}")
    
    # Get posterior predictions
    results = reg2.posterior_predictive(
        df_plot, guide, mapping, ns,
        tie_rx_to_tx=tie_rx_to_tx,
        learn_rssi_offset=learn_rssi_offset,
        force_monostatic=force_monostatic,
        keep_only_ant=keep_only_ant,
        require_tx_eq_rx=False,
        return_full_samples=True,
        ci_method=ci_method
    )

    y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
    distances = df_plot['distance'].values
    
    # Filter for antenna consistency
    if keep_only_ant is not None:
        mask = df_plot['antenna'] == keep_only_ant
        y_true = y_true[mask]
        distances = distances[mask]
    
    y_mean, y_lo, y_hi, y_samples = results['y']
    epistemic_mean, epistemic_lo, epistemic_hi = results['epistemic']
    aleatoric_mean = results['aleatoric']
    
    # Verify shapes match
    print(f"DEBUG: After antenna filter - distances.shape = {distances.shape}")
    print(f"DEBUG: y_mean.shape = {y_mean.shape}")
    print(f"DEBUG: y_true.shape = {y_true.shape}")
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Main plot: epistemic + total uncertainty
    ax1.fill_between(distances, y_lo.numpy(), y_hi.numpy(), 
                     alpha=0.25, color='lightsteelblue', label=r'Total (95\% CI)', zorder=1)
    
    # Epistemic uncertainty
    ax1.fill_between(distances, epistemic_lo.numpy(), epistemic_hi.numpy(), 
                     alpha=0.35, color='lightcoral', label=r'Epistemic (95\% CI)', zorder=2)
    
    # Mean prediction
    ax1.plot(distances, y_mean.numpy(), linewidth=3, color='crimson',
            label=r'Posterior Mean ($\mu$)', zorder=4)
    
    # Observed data points on top
    ax1.scatter(distances, y_true.numpy(), s=40, alpha=0.8, color='black',
               edgecolors='white', linewidths=0.8, label='Observed', zorder=5)
    
    ax1.set_xlabel('Distance [m]')
    ax1.set_ylabel('RSSI [dBm]')
    ax1.set_title(f'Posterior Predictive with Uncertainty (Antenna {keep_only_ant})')
    ax1.legend(frameon=True, loc='best')
    ax1.grid(True, alpha=0.3)

    ax1.set_xlim(left=0.7)
    ax1.margins(x=0)
    
    # Uncertainty decomposition plot
    epistemic_width = (epistemic_hi - epistemic_lo).numpy()
    aleatoric_width = 2 * 1.96 * aleatoric_mean.numpy()
    total_width = (y_hi - y_lo).numpy()
    
    ax2.plot(distances, epistemic_width, 'o-', color='coral', 
             label='Epistemic width', markersize=5, linewidth=2)
    ax2.plot(distances, aleatoric_width, 's-', color='forestgreen', 
             label='Aleatoric width', markersize=5, linewidth=2)
    ax2.plot(distances, total_width, '^-', color='steelblue', 
             label='Total width', markersize=5, linewidth=2)
    
    ax2.set_xlabel('Distance [m]')
    ax2.set_ylabel(r'95\% CI Width [dB]')
    ax2.set_title('Uncertainty Decomposition')
    ax2.legend(frameon=True, loc='best')
    ax2.grid(True, alpha=0.3)

    ax2.set_xlim(left=0.7)
    ax2.set_ylim(bottom=0)
    ax2.margins(x=0, y=0)
    
    plt.tight_layout()
    return fig


def vwc_attenuation_dbm(vwc_percent):
    """
    Quadratic VWC attenuation function.
    
    Parameters:
        vwc_percent    [float] : VWC in percentage (0-100%)
    
    Returns:
        attenuation_db [float] : Additional attenuation in dB due to VWC
    """
    return 0.008164143316 * vwc_percent**2 + 0.454804866231 * vwc_percent - 0.102465327123


def plot_vwc_validation(results_df, output_dir=None):
    """
    Create comprehensive VWC validation plots.

    Parameters:
        - results_df   [pd.DataFrame] : DataFrame containing validation results with columns:
                                        'true_vwc', 'estimated_vwc', 'vwc_lo', 'vwc_hi', 'coverage', 'attenuation'.
        - output_dir   [Path or str]  : Directory to save the plot. If None, plot is not saved.

    Returns:
        - fig          [matplotlib.figure.Figure] : The generated plot figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. True vs Estimated VWC
    ax1 = axes[0, 0]
    ax1.scatter(results_df['true_vwc'], results_df['estimated_vwc'], 
               alpha=0.7, s=50, edgecolors='black', linewidth=0.5)
    ax1.plot([0, 25], [0, 25], 'r--', linewidth=2, label='Perfect estimation')
    ax1.set_xlabel(r'True VWC (\%)')
    ax1.set_ylabel(r'Estimated VWC (\%)')
    ax1.set_title('VWC Estimation Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Credible intervals
    ax2 = axes[0, 1]
    for i, row in results_df.iterrows():
        color = 'green' if row['coverage'] else 'red'
        ax2.plot([row['true_vwc'], row['true_vwc']], 
                [row['vwc_lo'], row['vwc_hi']], 
                color=color, alpha=0.7, linewidth=2)
        ax2.scatter(row['true_vwc'], row['estimated_vwc'], 
                   color=color, s=30, alpha=0.8)
    
    ax2.plot([0, 25], [0, 25], 'k--', linewidth=1, label='Perfect Estimation')
    ax2.set_xlabel(r'True VWC (\%)')
    ax2.set_ylabel(r'Estimated VWC (\%) with 95\% CI')
    ax2.set_title('Credible Interval Coverage')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Attenuation vs VWC
    ax3 = axes[1, 0]
    ax3.scatter(results_df['true_vwc'], results_df['attenuation'], 
               alpha=0.7, s=50, edgecolors='black', linewidth=0.5)
    
    # Theoretical curve
    vwc_theory = np.linspace(0, 25, 100)
    atten_theory = vwc_attenuation_dbm(vwc_theory)
    ax3.plot(vwc_theory, atten_theory, 'r-', linewidth=2, 
            label='Theoretical VWC curve')
    
    ax3.set_xlabel(r'True VWC (\%)')
    ax3.set_ylabel('Measured Attenuation (dB)')
    ax3.set_title('VWC vs Attenuation')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Residuals
    ax4 = axes[1, 1]
    residuals = results_df['estimated_vwc'] - results_df['true_vwc']
    ax4.scatter(results_df['true_vwc'], residuals, 
               alpha=0.7, s=50, edgecolors='black', linewidth=0.5)
    ax4.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax4.set_xlabel(r'True VWC (\%)')
    ax4.set_ylabel(r'Estimation Error (\%)')
    ax4.set_title('VWC Estimation Residuals')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_dir:
        plt.savefig(output_dir / 'vwc_validation_comprehensive.png', 
                   dpi=600, bbox_inches='tight')
    
    return fig


def plot_vwc_estimation_results(results_df, output_dir=None, save_name="vwc_estimation_results"):
    """
    Create a single comprehensive VWC estimation results plot with perfect estimation line and credible intervals.

    Parameters:
        - results_df   [pd.DataFrame] : DataFrame containing validation results with columns:
                                        'true_vwc', 'estimated_vwc', 'vwc_lo', 'vwc_hi', 'coverage'.
        - output_dir   [Path or str]  : Directory to save the plot. If None, plot is not saved.
        - save_name    [str]          : Filename for saving the plot (without extension).

    Returns:
        - fig          [matplotlib.figure.Figure] : The generated plot figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Sort by true VWC
    results_sorted = results_df.sort_values('true_vwc')
    
    # Perfect estimation line
    vwc_range = [0, max(20, results_df['true_vwc'].max() + 2)]
    ax.plot(vwc_range, vwc_range, 'k--', linewidth=2, label='Perfect Estimation', alpha=0.7, zorder=1)
    
    # Plot credible intervals as bands
    vwc_stats = results_sorted.groupby('true_vwc').agg({
        'estimated_vwc': ['mean', 'std'],
        'vwc_lo': 'mean',
        'vwc_hi': 'mean',
        'coverage': 'mean'
    }).reset_index()
    
    # Flatten column names
    vwc_stats.columns = ['true_vwc', 'est_mean', 'est_std', 'vwc_lo_mean', 'vwc_hi_mean', 'coverage_rate']
    
    # Plot confidence bands
    ax.fill_between(vwc_stats['true_vwc'], vwc_stats['vwc_lo_mean'], vwc_stats['vwc_hi_mean'], 
                    alpha=0.3, color='lightblue', label=r'95\% Credible Intervals', zorder=2)
        
    # Plot mean estimates as a line
    ax.plot(vwc_stats['true_vwc'], vwc_stats['est_mean'], 'o-', 
            color=COLOR_PRIMARY, linewidth=2, markersize=6, 
            label='Mean Estimates', zorder=4)
    
    # Calculate and display metrics
    mae = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']))
    rmse = np.sqrt(np.mean((results_df['estimated_vwc'] - results_df['true_vwc'])**2))
    coverage = np.mean(results_df['coverage'])
    
    # Formatting
    ax.set_xlabel(r'True VWC (\%)')
    ax.set_ylabel(r'Estimated VWC (\%)')
    ax.set_title('VWC Estimation Results')
    ax.legend(frameon=True, loc='upper left')
    ax.grid(True, alpha=0.3, color=COLOR_LIGHT_GRAY, linestyle=':')
    
    # Add statistics text box
    textstr = f'MAE: {mae:.2f}\\%\nRMSE: {rmse:.2f}\\%\nCoverage: {coverage:.1%}\nN: {len(results_df)}'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.98, 0.02, textstr, transform=ax.transAxes, 
            verticalalignment='bottom', horizontalalignment='right', bbox=props)
    
    # Set limits
    max_val = max(vwc_range[1], 20)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, max_val)
    
    plt.tight_layout()
    
    # Save
    if output_dir:
        save_path = Path(output_dir) / f"{save_name}.png"
        fig.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✅ Plot saved: {save_path}")
    
    return fig
# =================================================================================================================================== #