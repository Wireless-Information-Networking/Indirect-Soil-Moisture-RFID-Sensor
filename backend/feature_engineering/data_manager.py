# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Contains helper functions and classes to manage real data.                                                                          #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import os                                       # Operating system dependent functionality.                                           #
import re                                       # Regular expression operations.                                                      #
import pickle                                   # Python object serialization.                                                        #
import pandas          as pd                    # Data manipulation and analysis.                                                     #
import numpy           as np                    # Mathematical functions.                                                             #
import scipy.constants as sc                    # Physical and mathematical constants.                                                #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------- CONVERSIONS & PARAMETER EXTRACTIONS --------------------------------------------- #
#   ----------------------------------------------------- FREQUENCY CONVERSIONS ---------------------------------------------------   #
def MHz_to_Hz(frequency: float) -> float:                                                                                             #
    """                                                                                                                               #                                   
    Convert the frequency from MHz to Hz.                                                                                             #
                                                                                                                                      #
    Parameters:                                                                                                                       #
        frequency [float]: The frequency to convert from MHz to Hz.                                                                   #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The frequency in Hz. [float]                                                                                                  #
    """                                                                                                                               #
    return frequency * 1e6                                                                                                            #
                                                                                                                                      #
def get_lambda(frequency: float) -> float:                                                                                            #
    """                                                                                                                               #
    Calculate the wavelength (lambda) from the frequency.                                                                             #
                                                                                                                                      #
    Parameters:                                                                                                                       #
        frequency [float]: The frequency to calculate the wavelength from [Hz].                                                       #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The wavelength (lambda) from the frequency. [float]                                                                           #
    """                                                                                                                               #
    return sc.speed_of_light / frequency                                                                                              #
#   ------------------------------------------------------- POWER CONVERSIONS -----------------------------------------------------   #
def dB_to_dBm(power: float) -> float:                                                                                                 #
    """                                                                                                                               #
    Convert the power from dB to dBm.                                                                                                 #
                                                                                                                                      # 
    Parameters:                                                                                                                       #
        power [float]: The power to convert from dB to dBm.                                                                           #
                                                                                                                                      #       
    Returns:                                                                                                                          #
        The power in dBm. [float]                                                                                                     #
    """                                                                                                                               #
    return power + 30                                                                                                                 #
                                                                                                                                      #
def dBm_to_dB(power: float) -> float:                                                                                                 #
    """                                                                                                                               #
    Convert the power from dBm to dB.                                                                                                 #
                                                                                                                                      # 
    Parameters:                                                                                                                       #
        power [float]: The power to convert from dBm to dB.                                                                           #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The power in dB. [float]                                                                                                      #
    """                                                                                                                               #
    return power - 30                                                                                                                 #
                                                                                                                                      #
def dBm_to_W(power: float) -> float:                                                                                                  #
    """                                                                                                                               #
    Convert the power from dBm to W.                                                                                                  #
                                                                                                                                      #
    Parameters:                                                                                                                       #
        power [float]: The power to convert from dBm to W.                                                                            #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The power in W. [float]                                                                                                       #
    """                                                                                                                               #
    return 10 ** (power / 10) / 1000                                                                                                  #
# =================================================================================================================================== #


# =================================================================================================================================== #
# -------------------------------------------------------- IMPORT DATA FUNCTIONS ---------------------------------------------------- #
def process_file(file_path, data_list) -> None:                                                                                       #                                   
    """                                                                                                                               #
    Process a single file and add all its data points to the appropriate list.                                                        #                                
                                                                                                                                      # 
    Parameters:                                                                                                                       #
        - file_path [str]: Path to the CSV file to process.                                                                           #
        - data_list [list]: List to append processed data points.                                                                     #
                                                                                                                                      # 
    Returns:                                                                                                                          #
        - None: The function modifies data_list in place.                                                                             #
    """                                                                                                                               #
    try:                                                                                                                              #
        filename = os.path.basename(file_path)                                                                                        #
        pattern = r'(\d{8}_\d+)gui_([a-zA-Z]+)_M\d+_(\d+\.\d+)MHz_(\d+\.\d+)m_(.+?)_(\d+\.\d+)dBm\.csv'
        match = re.match(pattern, filename)                                                                                          #
        if not match:                                                                                                                 #
            print(f"Warning: Filename {filename} doesn't match expected pattern.")                                                    #
            return                                                                                                                    #
                                                                                                                                      #
        # Extract groups from the regex match                                                                                         #
        timestamp, tag_name, freq_filename, distance_str, obstacle, power_filename = match.groups()                                   #
                                                                                                                                      #
        # Convert to appropriate types                                                                                                #
        distance = float(distance_str)  # Vertical distance in meters                                                                 #
                                                                                                                                      #
        # Read the CSV file into a DataFrame                                                                                          #
        df = pd.read_csv(file_path)                                                                                                   #
                                                                                                                                      # 
        # Check for required columns in the DataFrame                                                                                 #
        required_cols = ['peakRssi', 'phase', 'channel', 'idHex', 'antenna', 'moist', 'depth']                                                          #
        if not all(col in df.columns for col in required_cols):                                                                       #
            missing = [col for col in required_cols if col not in df.columns]                                                         #
            print(f"Warning: Missing columns {missing} in {filename}")                                                                #
            return                                                                                                                    #
        has_power_col = 'power' in df.columns or 'transmitPower' in df.columns                                                        #
        has_freq_col  = 'channel' in df.columns     
        has_vwc       = 'moist' in df.columns                                                                                 #
                                                                                                                                      #
        # For each row in the CSV, create a data point                                                                                #
        for _, row in df.iterrows():                                                                                                  #
            if has_power_col:                                                                                                         #
                power = row.get('power', row.get('transmitPower', float(power_filename)))                                             #                 
            else:                                                                                                                     #
                power = float(power_filename)                                                                                         #
                                                                                                                                      #
            if has_freq_col:                                                                                                          #
                frequency_mhz = row['channel']                                                                                        #
            else:                                                                                                                     #
                frequency_mhz = float(freq_filename)                                                                                  #
                                                                                                                                      #
            frequency_hz = MHz_to_Hz(frequency_mhz)     
            
            vwc = None
            if has_vwc:
                vwc_raw = row['moist']
                if isinstance(vwc_raw, (int, float)):
                    vwc = float(vwc_raw) * 100.00                                                                              #
                                                                                                                                      #
            # Create a row with metadata and measurements                                                                             #
            row_data = {                                                                                                              #                                        
                'EPC': row['idHex'].strip(),                                                                                          #
                'rssi': row['peakRssi'],                                                                                              #
                'phase': row['phase'],                                                                                                #
                'channel': row['channel'],                                                                                            #
                'frequencyHz': frequency_hz,                                                                                          #
                'frequencyMHz': frequency_mhz,                                                                                        #                                       
                'lambda': get_lambda(frequency_hz),                                                                                   #
                'antenna': row['antenna'],                                                                                            #
                'distance': distance,
                'depth': row['depth'],                                                                                                 #
                'obstacle': obstacle,
                'vwc':vwc,                                                                                                 #
                'tag_name': tag_name,                                                                                                 #
                'power_dbm': power,                                                                                                   #
                'filename': filename,                                                                                                 #
                'timestamp': timestamp                                                                                                #
            }                                                                                                                         #
            data_list.append(row_data)                                                                                                #
    except Exception as e:                                                                                                            #
        print(f"Error processing {file_path}: {e}")                                                                                   #
# ----------------------------------------------------------------------------------------------------------------------------------- #
                                                                                                                                      #
def load_measurements(data_directory:str, create_pickle:bool) -> pd.DataFrame:                                                        #
    """                                                                                                                               #
    Load real dataset (measurements) from the obtained CSV files in the specified directory.                                          #
                                                                                                                                      # 
    Parameters:                                                                                                                       #
        data_directory [str]: Path to the directory containing the CSV files.                                                         #
                                                                                                                                      # 
    Returns:                                                                                                                          #
        A DataFrame containing all the measurements from the CSV files. [pd.DataFrame]                                                #
    """                                                                                                                               #
                                                                                                                                      #
    # STEP 1: Initialize a list with all CSV file paths                                                                               #
    csv_files = [os.path.join(data_directory, f) for f in os.listdir(data_directory) if f.endswith('.csv')]                           #
                                                                                                                                      # 
    # STEP 2: Initialize an empty list to hold all data points                                                                        #
    all_data = []                                                                                                                     #
                                                                                                                                      #
    # STEP 3: Process each file and collect data points                                                                               #
    for file_path in csv_files:                                                                                                       #
        process_file(file_path, all_data)                                                                                             #
                                                                                                                                      #
    # STEP 4: Convert the list of data points to a DataFrame                                                                          #
    measurements_df = pd.DataFrame(all_data)                                                                                          #
                                                                                                                                      #
    # STEP 5: Optionally, create a pickle file for faster future loading                                                              #
    if create_pickle:                                                                                                                 #
        pickle_path = os.path.join(data_directory, 'measurements.pkl')                                                                #
        with open(pickle_path, 'wb') as f:                                                                                            #
            pickle.dump(measurements_df, f)                                                                                           #
                                                                                                                                      #
    return measurements_df                                                                                                            #
# =================================================================================================================================== #