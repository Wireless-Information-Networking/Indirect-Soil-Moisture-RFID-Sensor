# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Physics-aware Neural Network for Distance Estimation. This module defines a neural network architecture that incorporates           #
# physical principles into its design to enhance distance estimation accuracy. It leverages domain knowledge to inform the network's  #
# structure and training process.                                                                                                     #
#                                                                                                                                     #
# The pipeline is as follows:                                                                                                         #
#       1. Load a measurements DataFrame.                                                                                             #
#       2. Build snapshot-level features (per distance, per file, per moist level, etc.).                                             #
#       3. Train a tiny NN on GPU.                                                                                                    #
#       4. Output: trained model + feature normalization stats for MCU deployment.                                                    #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- PATH DIRECTORY ---------------------------------------------------------- #
import sys                                                                                                                            #
import os                                                                                                                             #
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))                                                                     #       
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import os                                                          # For operating system functionalities.                            #
import torch                                                       # For tensor operations and neural network functionalities.        #           
import torch.nn                         as nn                      # For building neural network architectures.                       #
import numpy                            as np                      # For numerical operations.                                        #
import pandas                           as pd                      # For data manipulation and analysis.                              #
import scipy.constants                  as sc                      # For physical constants like speed of light.                      #
import feature_engineering.data_manager as dm                      # Custom data manager for handling dataset operations.             #
from typing                             import Tuple               # For type hinting.                                                #
from typing                             import List                # For type hinting.                                                #
from typing                             import Dict                # For type hinting.                                                #
from typing                             import Optional            # For type hinting.                                                #
from torch.utils.data                   import Dataset             # For creating custom datasets for training and validation.        #
from torch.utils.data                   import DataLoader          # For creating data loaders for training and validation.           #
from sklearn.model_selection            import train_test_split    # For splitting dataset into training and validation sets.         #
from sklearn.metrics                    import mean_squared_error  # Mean Squared Error (MSE) metrics for validation.                 #
from sklearn.metrics                    import mean_absolute_error # Mean Absolute Error (MAE) metrics for validation.                #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------- FEATURE ENGINEERING ------------------------------------------------------- #
def build_snapshot_features(measurement_df: pd.DataFrame, tag_filter: Optional[str] = None, group_by: Optional[List[str]] = None, 
                            include_moisture_features: bool = True) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build snapshot-level features for the distance estimation NN (Physical Parameter Extraction NN).

    Each snapshot is a group of raw measurements (multiple reads) taken under the same conditions: same distance,
    same moisture level, same tag, and same experiment file.

    For each snapshot, we compute:

        - Per-antenna (i = 1, 2):
            - Mean Signal Strength (RSSI_i)
            - Std. Signal Strength (RSSI_std_i)
            - Unwrapped Phase Mean (Phase_i)
            - Std. Unwrapped Phase (Phase_std_i)
            - Sine and Cosine of Phase (Phase_sin_i, Phase_cos_i)
            - Transmission Power

        - Cross-antenna:
            - Difference in Mean RSSI between antennas (RSSI_diff)
            - Difference in Unwrapped Phase between antennas (Phase_diff)
            - Average RSSI across antennas (RSSI_avg)
            - Average Unwrapped Phase across antennas (Phase_avg)

        - Frequency Features:
            - Frequency (one-hot encoded for discrete channels)
            - Wavelength

    Parameters:
        - measurement_df [pd.DataFrame]: Raw measurements with columns: ['peakRssi', 'phase', 'channel', 'antenna', 'power_dbm', 
                                                                         'idHex', 'obstacle', 'distance', 'filename']
        - tag_filter     [Optional[str]]: If provided, filter the DataFrame to include only rows with this tag.
        - group_by       [Optional[List[str]]]: List of columns to group by. A reasonable default is: ['distance', 'obstacle', 'filename']

    Returns:
        - features_df  [pd.DataFrame] : DataFrame where each row is a snapshot and columns are distance (target), obstacle, features.
        - feature_cols [List[str]]    : Names of feature columns (in the order they appear).
    """
    # STEP 1: Create a copy of the input DataFrame to avoid modifying the original data.
    df = measurement_df.copy()

    # STEP 2: Column Normalization (rename columns for consistency).
    col_map = {'peakRssi':'rssi', 'idHex': 'EPC'}
    df.rename(columns=col_map, inplace=True)
    
    # Verify all required columns are present
    required_cols = ['rssi', 'phase', 'channel', 'antenna', 'power_dbm', 'EPC', 'distance', 'filename']

    # Add moisture column to requirements if we want to use it as a feature
    if include_moisture_features and 'moist' in measurement_df.columns:
        required_cols.append('moist')
    elif 'obstacle' in measurement_df.columns:
        required_cols.append('obstacle')

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: '{col}' in DataFrame. Available columns: {df.columns.tolist()}")
    
    # STEP 3: (Optional) Filter by tag
    if tag_filter is not None:
        df = df[df['EPC'].str.strip() == tag_filter.strip()].copy()

    # STEP 4: (Optional) Define grouping columns
    if group_by is None:
        base_groups = ["distance", "EPC", "filename", "channel"]
        
        if include_moisture_features and 'moist' in df.columns:
            # Group by moisture levels
            group_by = base_groups + ["moist"]
        elif 'obstacle' in df.columns:
            group_by = base_groups + ["obstacle"]
        else:
            group_by = base_groups

    # STEP 5: Get unique frequency channels for one-hot encoding
    unique_channels = sorted(df['channel'].unique())
    
    # STEP 6: Group by the specified columns to create snapshots
    rows: List[Dict] = []
    for group_keys, group in df.groupby(group_by):
        group_dict = dict(zip(group_by, group_keys))

        distance = float(group_dict['distance'])
        channel  = group_dict['channel']
        
        # Extract moisture information
        moisture_level = None
        if 'moist' in group_dict:
            moisture_level = float(group_dict['moist'])
        elif 'obstacle' in group_dict:
            moisture_level = group_dict['obstacle'] 

        # Frequency Features
        freq_mhz = float(channel)
        freq_hz  = dm.MHz_to_Hz(freq_mhz)
        lam      = dm.get_lambda(freq_hz)

        feature_row: Dict[str, float] = {
            'distance': distance,
            'wavelength': lam
        }

        # Add moisture as a continuous feature
        if include_moisture_features and moisture_level is not None:
            if isinstance(moisture_level, (int, float)):
                feature_row['moisture_level'] = float(moisture_level)
                # Add polynomial moisture features for non-linear effects
                feature_row['moisture_squared'] = float(moisture_level ** 2)
                feature_row['moisture_cubed'] = float(moisture_level ** 3)
            else:
                # Keep the obstacle for metadata
                feature_row['obstacle'] = moisture_level

        # One-hot encode frequency channels
        for ch in unique_channels:
            feature_row[f'freq_ch_{ch:.1f}'] = 1.0 if ch == channel else 0.0

        # Per-antenna features
        antenna_features_complete = True
        for ant in [1, 2]:
            group_ant = group[group['antenna'] == ant]
            if len(group_ant) == 0:
                antenna_features_complete = False
                break
            
            # Power Features
            rssi_vals = group_ant['rssi'].values.astype(float)
            rssi_mean = float(np.mean(rssi_vals))
            rssi_std  = float(np.std(rssi_vals))
            
            # Phase Features
            phase_degs = group_ant['phase'].values.astype(float)
            phase_rads = np.deg2rad(phase_degs)
            phase_unwrapped = np.unwrap(phase_rads)
            phase_mean = float(np.mean(phase_unwrapped))
            phase_std  = float(np.std(phase_unwrapped))
            phase_sin  = float(np.sin(phase_mean))
            phase_cos  = float(np.cos(phase_mean))
            
            # Transmission Power
            tx_power = float(group_ant['power_dbm'].mean())

            # Store features
            feature_row[f"rssi_mean_a{ant}"]    = rssi_mean
            feature_row[f"rssi_std_a{ant}"]     = rssi_std
            feature_row[f"phase_mean_a{ant}"]   = phase_mean
            feature_row[f"phase_std_a{ant}"]    = phase_std
            feature_row[f"phase_sin_a{ant}"]    = phase_sin
            feature_row[f"phase_cos_a{ant}"]    = phase_cos
            feature_row[f"tx_power_a{ant}"]     = tx_power

        # Skip this snapshot if we don't have both antennas
        if not antenna_features_complete:
            continue

        # Cross-antenna features
        if not all(key in feature_row for key in ['rssi_mean_a1', 'rssi_mean_a2', 'phase_mean_a1', 'phase_mean_a2']):
            continue
        
        feature_row['rssi_diff']  = feature_row['rssi_mean_a1'] - feature_row['rssi_mean_a2']
        feature_row['phase_diff'] = feature_row['phase_mean_a1'] - feature_row['phase_mean_a2']
        feature_row['rssi_avg']   = 0.5 * (feature_row['rssi_mean_a1'] + feature_row['rssi_mean_a2'])
        feature_row['phase_avg']  = 0.5 * (feature_row['phase_mean_a1'] + feature_row['phase_mean_a2'])

        # Append the feature row to the list
        rows.append(feature_row)

    # STEP 7: Build the final DataFrame
    features_df = pd.DataFrame(rows)
    
    # Define feature columns (exclude target and metadata)
    feature_cols = [col for col in features_df.columns if col not in ['distance', 'obstacle']]

    return features_df, feature_cols
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- PYTORCH DATASET --------------------------------------------------------- #
class DistanceDataset(Dataset):
    """
    PyTorch Dataset for Distance Estimation using engineered features. Simple Dataset wrapping feature matrix and distance targets.
    """

    def __init__(self, X:np.ndarray, y_log: np.ndarray):
        """
        Initialize the DistanceDataset.

        Parameters:
            - X      [np.ndarray]: Feature matrix of shape (num_samples, num_features).
            - y_log  [np.ndarray]: Log-distance targets of shape (num_samples,).
        """
        super().__init__()
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y_log.astype(np.float32)).view(-1, 1)

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.
        """
        return self.X.shape[0]
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve a sample and its corresponding target.

        Parameters:
            - idx [int]: Index of the sample to retrieve.

        Returns:
            - Tuple[torch.Tensor, torch.Tensor]: Feature tensor and log-distance target tensor.
        """
        return self.X[idx], self.y[idx]
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------ NEURAL NETWORK MODEL ------------------------------------------------------- #
class PPE_NN(nn.Module):
    """
    Physics-aware Neural Network for Distance Estimation - Physical Parameter Extraction Neural Network (PPE-NN).
    """

    def __init__(self, input_dim: int):
        """
        Initialize the PPE_NN model.

        Parameters:
            - input_dim [int]: Dimension of the input feature vector.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),  # First hidden layer with 16 neurons
            nn.ReLU(),                 # ReLU activation
            nn.Linear(16, 8),          # Second hidden layer with 8 neurons
            nn.ReLU(),                 # ReLU activation
            nn.Linear(8, 1)            # Output layer with 1 neuron (log-distance)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------- UTILITY FUNCTIONS --------------------------------------------------------- #
def standardize_features(X_train: np.ndarray, X_val: np.ndarray, X_test:np.ndarray)-> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                                                                            np.ndarray, np.ndarray]:
    """
    Standardize features using training set statistics.

    Parameters:
        - X_train [np.ndarray]: Training feature matrix.
        - X_val   [np.ndarray]: Validation feature matrix.
        - X_test  [np.ndarray]: Test feature matrix.
    
    Returns:
        - X_train_std [np.ndarray]: Standardized training features.
        - X_val_std   [np.ndarray]: Standardized validation features.
        - X_test_std  [np.ndarray]: Standardized test features.
        - mean        [np.ndarray]: Mean of training features.
        - std         [np.ndarray]: Std deviation of training features.
    """
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-8  # Avoid division by zero

    X_train_std = (X_train - mean) / std
    X_val_std   = (X_val   - mean) / std
    X_test_std  = (X_test  - mean) / std

    return X_train_std, X_val_std, X_test_std, mean, std


def train_distance_net(X: np.ndarray, y: np.ndarray, num_epochs: int = 200, batch_size: int = 64, lr: float = 1e-3, 
                       weight_decay:float = 1e-4, val_size: float = 0.2, test_size: float = 0.1, log_offset: float = 1e-3):
    """
    Train the Physics-aware Neural Network for Distance Estimation.

    Parameters:
        - X            [np.ndarray] : Feature matrix.
        - y            [np.ndarray] : Distance targets.
        - num_epochs   [int]        : Number of training epochs.
        - batch_size   [int]        : Batch size for training.
        - lr           [float]      : Learning rate.
        - weight_decay [float]      : Weight decay (L2 regularization).
        - val_size     [float]      : Fraction of data to use for validation.
        - test_size    [float]      : Fraction of data to use for testing.
        - log_offset   [float]      : Offset added before taking log to avoid log(0).

    Returns:
        - model        [PPE_NN]     : Trained PPE_NN model.
        - feature_mean [np.ndarray] : Mean of training features (for standardization).
        - feature_std  [np.ndarray] : Std deviation of training features (for standardization).
    """ 

    # STEP 1: Split data into train, validation, and test sets
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    val_ratio                      = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio, random_state=42)

    # STEP 2: Standardize features
    X_train_std, X_val_std, X_test_std, mean, std = standardize_features(X_train, X_val, X_test)

    # STEP 3: Convert targets --> distances to log-distance
    y_train_log = np.log(y_train + log_offset)
    y_val_log   = np.log(y_val + log_offset)
    y_test_log  = np.log(y_test + log_offset)

    # STEP 4: Create PyTorch Datasets and DataLoaders
    train_ds     = DistanceDataset(X_train_std, y_train_log)
    val_ds       = DistanceDataset(X_val_std, y_val_log)
    test_ds      = DistanceDataset(X_test_std, y_test_log)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False) 

    # STEP 5: Initialize model, loss function, and optimizer
    device          = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_dim       = X.shape[1]
    model           = PPE_NN(input_dim).to(device)
    optimizer       = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion       = nn.MSELoss()
    best_val_loss   = float('inf')
    best_state_dict = None

    # STEP 6: Training loop
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            y_pred = model(xb)
            loss   = criterion(y_pred, yb)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                y_pred = model(xb)
                loss   = criterion(y_pred, yb)
                val_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss   = float(np.mean(val_losses))

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | "
                f"Train loss (log-space): {train_loss:.4f} | "
                f"Val loss (log-space): {val_loss:.4f}"
            )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss   = val_loss
            best_state_dict = model.state_dict()

    # STEP 7: Load best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # STEP 8: Evaluate on test set
    def evaluate(loader, split_name: str) -> Tuple[float, float]:
        model.eval()
        preds = []
        targets = []

        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                y_pred_log = model(xb)
                preds.append(y_pred_log.cpu().numpy())
                targets.append(yb.cpu().numpy())

        y_pred_log = np.vstack(preds).squeeze()
        y_true_log = np.vstack(targets).squeeze()

        # Convert from log-space back to distance
        y_pred = np.exp(y_pred_log) - log_offset
        y_true = np.exp(y_true_log) - log_offset

        mae  = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        print(
            f"{split_name} | MAE: {mae:.4f} m | RMSE: {rmse:.4f} m"
        )
        return mae, rmse

    train_mae, train_rmse = evaluate(train_loader, "Train")
    val_mae, val_rmse     = evaluate(val_loader, "Val")
    test_mae, test_rmse   = evaluate(test_loader, "Test")

    # STEP 9: Return model and scaler stats
    scaler = {
        "mean": mean,  # shape (1, D)
        "std": std,    # shape (1, D)
        "log_offset": log_offset,
    }

    metrics = {
        "train_mae": train_mae,
        "train_rmse": train_rmse,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
    }

    return model, scaler, metrics
# =================================================================================================================================== #


# =================================================================================================================================== #
# ----------------------------------------------------------- MAIN FUNCTION --------------------------------------------------------- #
if __name__ == "__main__":
    
    data_dir = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data/01-Distance-No-Obstacle-29p2dBm"
    TAG_ID   = "000833b2ddd9014000000000"

    print("Loading measurements...")
    measurements_df = dm.load_measurements(data_dir, False)
    measurements_df['power_dbm'] = 29.2 # because of an issue in data logging, set power manually
    print(f"Loaded {len(measurements_df)} measurements.")

    features_df, feature_cols = build_snapshot_features(measurements_df, tag_filter=TAG_ID, group_by=None)

    print(f"Built {len(features_df)} snapshots with {len(feature_cols)} features.")

    # Extract X and y
    X = features_df[feature_cols].values
    y = features_df["distance"].values

    # Train the distance estimation NN
    model, scaler, metrics = train_distance_net(X, y, num_epochs=5000, batch_size=64, lr=1e-3, weight_decay=1e-4, 
                                                val_size=0.2, test_size=0.1, log_offset=1e-3)
    
    print("Training complete.")
    print("Metrics:", metrics)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_cols": feature_cols,
            "scaler": scaler,
        },
        "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/backend/distance_estimator/distance_net.pt",
    )
    print("Saved trained model.")
# =================================================================================================================================== #