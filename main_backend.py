# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Main function of the Back-End. It receives distance estimates from the Front-End via MQTT and performs Bayesian VWC estimation      #
# using the trained regression model. Displays comprehensive VWC results with confidence intervals and soil condition assessment.     #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import json                                    # JSON operations.                                                                     #
import sys                                     # System operations.                                                                   #
import os                                      # Operating system interactions.                                                       #
import torch                                   # PyTorch for model loading.                                                           #
import numpy as np                             # Numerical operations.                                                                #
import pandas as pd                            # Data manipulation and analysis.                                                      #
from   datetime import datetime                # Date and time handling.                                                              # 
import paho.mqtt.client as mqtt                # MQTT client for communication.                                                       #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- CUSTOM IMPORTS --------------------------------------------------------- #
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

try:
    from backend.vwc_estimator import regression2_2 as r2
    VWC_AVAILABLE = True
    print("✅ VWC estimation modules loaded successfully")
except ImportError as e:
    print(f"⚠️ VWC estimation unavailable: {e}")
    VWC_AVAILABLE = False
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- CONFIGURATION ---------------------------------------------------------- #
BACKEND_MQTT_BROKER = "localhost"                    # Back-End IP address (MQTT broker)                                              #
BACKEND_MQTT_PORT   = 1883                           # MQTT port for Back-End                                                         #
FRONTEND_TOPIC      = "rfid/distance_estimation"     # Match frontend's BACKEND_TOPIC                                                 #

# VWC Model Configuration
VWC_MODEL_PATH = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/notebooks/artifacts/reg2_complete_model.pt"
VWC_MODEL_FALLBACKS = [
    "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/notebooks/artifacts/dry_soil_model.pt",
    "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/notebooks/artifacts/reg2_guide_mapping_only.pt",
    "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/notebooks/artifacts/quick_dry_soil_model.pt"
]
# =================================================================================================================================== #


# =================================================================================================================================== #
# ----------------------------------------------------------- VWC ESTIMATOR CLASS --------------------------------------------------- #
class VWCEstimator:
    """
    VWC estimation using trained Bayesian model from regression2_2.py
    """
    
    def __init__(self, model_path: str):
        """
        Initialize VWC estimator with trained model.
        
        Parameters:
            - model_path [str]: Path to the trained VWC model file    
        """
        self.guide = None
        self.mapping = None
        self.model_loaded = False
        self.model_path = model_path
        self.load_model()
    
    def load_model(self):
        """
        Load the trained VWC model.
        
        Returns:
            bool: True if model loaded successfully, False otherwise
        """
        if not VWC_AVAILABLE:
            print("❌ VWC estimation modules not available")
            return False
        
        # Try primary model path first, then fallbacks
        model_paths = [self.model_path] + VWC_MODEL_FALLBACKS
        
        for path in model_paths:
            try:
                if os.path.exists(path):
                    print(f"📁 Loading VWC model from: {path}")
                    
                    # Load model artifacts
                    artifacts = torch.load(path, map_location='cpu', weights_only=False)
                    
                    self.guide = artifacts['guide']
                    self.mapping = artifacts['mapping']
                    self.model_loaded = True
                    
                    print(f"✅ VWC model loaded successfully from {path}")
                    print(f"   Model type: {type(self.guide)}")
                    print(f"   Antenna configuration: {self.mapping.get('monostatic', 'Unknown')}")
                    return True
                    
            except Exception as e:
                print(f"❌ Failed to load {path}: {e}")
                continue
        
        print("❌ No VWC model could be loaded from any path")
        return False
    
    def estimate_vwc_from_rfid_data(self, grouped_data, distance_m, ns=1500):
        """
        Estimate VWC from RFID measurements using the provided distance
        
        Parameters:
            - grouped_data [list]  : List of grouped measurements from frontend
            - distance_m   [float] : Distance estimate from frontend (meters)
            - ns           [int]   : Number of posterior samples for uncertainty quantification
            
        Returns:
            - dict: VWC estimation results
        """
        if not self.model_loaded:
            return {"error": "VWC model not loaded"}
        
        try:
            # Convert grouped data to DataFrame
            measurements = []
            
            for group in grouped_data:
                measurement = {
                    'rssi': group['rssi_mean'],
                    'power_dbm': group.get('tx_power', 29.0),
                    'antenna': group['antenna'],
                    'frequencyMHz': group['channel'],
                    'distance': distance_m,
                    'lambda': 3e8 / (group['channel'] * 1e6),
                    'EPC': '000833b2ddd9014000000000',
                    'sigma_obs_emp': 0.5,
                    'vwc': 0.0  # Placeholder; not used in estimation
                }
                measurements.append(measurement)
            
            if not measurements:
                return {"error": "No valid measurements to process"}
            
            df_measurements = pd.DataFrame(measurements)
            
            print(f"🔬 Estimating VWC from {len(df_measurements)} measurements at {distance_m:.3f}m")
            
            # Perform VWC estimation using trained Bayesian model
            vwc_result = r2.estimate_vwc_from_measurements(
                df_measurements,
                self.guide,
                self.mapping,
                ns=ns,
                target_distance=distance_m,
                tie_rx_to_tx=True,
                learn_rssi_offset=True,
                force_monostatic=True,
                keep_only_ant=2
            )
            
            return {
                "success": True,
                "vwc_mean": vwc_result['vwc_mean'],
                "vwc_confidence_interval": [vwc_result['vwc_lo'], vwc_result['vwc_hi']],
                "vwc_uncertainty": vwc_result['vwc_hi'] - vwc_result['vwc_lo'],
                "attenuation_db": vwc_result['attenuation_mean'],
                "observed_rssi": vwc_result['observed_rssi'],
                "predicted_dry_rssi": vwc_result['predicted_dry_rssi'],
                "n_measurements": vwc_result['n_measurements'],
                "n_samples": ns
            }
            
        except Exception as e:
            print(f"❌ VWC estimation failed: {e}")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}


# =================================================================================================================================== #
# --------------------------------------------------------- BACKEND CLASS ----------------------------------------------------------- #
class RFIDBackend:
    """
    Backend processor for VWC estimation from frontend RFID data and distance estimates.
    """
    
    def __init__(self, broker: str, port: int, vwc_model_path: str = None):
        """
        Initialize backend with VWC estimation capability.
        
        Parameters:
            - broker         [str]: MQTT broker address
            - port           [int]: MQTT broker port
            - vwc_model_path [str]: Path to trained VWC model file
        """
        self.broker = broker
        self.port = port
        self.client = None
        self.cycle_count = 0
        
        # Initialize VWC estimator
        if vwc_model_path and VWC_AVAILABLE:
            self.vwc_estimator = VWCEstimator(vwc_model_path)
        else:
            self.vwc_estimator = None
            if not VWC_AVAILABLE:
                print("⚠️  VWC estimation disabled: modules not available")
            else:
                print("⚠️  VWC estimation disabled: no model path provided")
    
    def on_connect(self, client, userdata, flags, reason_code, properties=None):
        """
        Callback when connected to MQTT broker.
        
        Parameters:
            - client       : MQTT client instance
            - userdata     : User data (not used)
            - flags        : Connection flags
            - reason_code  : Connection result code
            - properties   : MQTT v5 properties (not used)
        """
        print(f"[Backend] Connected to MQTT broker: {reason_code}")
        client.subscribe(FRONTEND_TOPIC)
        print(f"[Backend] ✓ Subscribed to topic: {FRONTEND_TOPIC}")
        
        if self.vwc_estimator and self.vwc_estimator.model_loaded:
            print(f"[Backend] ✓ VWC estimation enabled")
        else:
            print(f"[Backend] ⚠️  VWC estimation disabled")
        
        print(f"[Backend] Waiting for data from frontend...\n")
    
    def on_message(self, client, userdata, msg):
        """
        Process incoming frontend data and perform VWC estimation.
        
        Parameters:
            - client   : MQTT client instance
            - userdata : User data (not used)
            - msg      : Incoming MQTT message
        """
        try:
            # Parse incoming message from frontend
            data = json.loads(msg.payload.decode())
            self.cycle_count += 1
            
            print("="*70)
            print(f"[Backend] CYCLE #{data.get('cycle', self.cycle_count)} - VWC ESTIMATION")
            print(f"[Backend] Timestamp: {data.get('timestamp', 'N/A')}")
            print("="*70)
            
            # Extract data components
            grouped_data = data.get('grouped_data', [])
            inference = data.get('inference')
            metadata = data.get('metadata', {})
            
            # Display received distance estimation from frontend
            if inference:
                distance_m = inference['distance_meters']
                distance_cm = inference['distance_cm']
                inference_time = inference['inference_time_ms']
                
                print(f"\n📏 DISTANCE (from Frontend):")
                print(f"  Distance: {distance_cm:.1f} cm ({distance_m:.3f} m)")
                print(f"  Frontend inference time: {inference_time:.2f} ms")
                
                if self.vwc_estimator and self.vwc_estimator.model_loaded:
                    print(f"\n🌱 VWC ESTIMATION:")
                    
                    # Perform VWC estimation
                    vwc_start_time = datetime.now()
                    vwc_result = self.vwc_estimator.estimate_vwc_from_rfid_data(
                        grouped_data, 
                        distance_m,
                        ns=1500
                    )
                    vwc_estimation_time = (datetime.now() - vwc_start_time).total_seconds() * 1000
                    
                    if vwc_result.get('success', False):
                        vwc_mean = vwc_result['vwc_mean']
                        vwc_ci = vwc_result['vwc_confidence_interval']
                        uncertainty = vwc_result['vwc_uncertainty']
                        attenuation = vwc_result['attenuation_db']
                        
                        print(f"  ✅ VWC Estimate:       {vwc_mean:.1f}%")
                        print(f"  📊 95% Confidence:     [{vwc_ci[0]:.1f}%, {vwc_ci[1]:.1f}%]")
                        print(f"  📏 Uncertainty:        ±{uncertainty/2:.1f}%")
                        print(f"  📉 Attenuation:        {attenuation:.2f} dB")
                        print(f"  ⏱️  Estimation Time:    {vwc_estimation_time:.1f} ms")
                        
                        # Soil condition interpretation
                        if vwc_mean < 2:
                            moisture_level = "Very Dry 🏜️"
                            irrigation_advice = "Immediate irrigation recommended"
                        elif vwc_mean < 6:
                            moisture_level = "Dry 🌵"
                            irrigation_advice = "Consider irrigation soon"
                        elif vwc_mean < 12:
                            moisture_level = "Moderate 🌱"
                            irrigation_advice = "Adequate moisture levels"
                        elif vwc_mean < 18:
                            moisture_level = "Moist 🌿"
                            irrigation_advice = "Good moisture levels"
                        else:
                            moisture_level = "Very Moist 💧"
                            irrigation_advice = "Excellent moisture - no irrigation needed"
                        
                        print(f"  🌡️  Soil Condition:     {moisture_level}")
                        print(f"  💡 Recommendation:     {irrigation_advice}")
                        
                        # Technical details
                        print(f"\n📡 Technical Details:")
                        print(f"  Observed RSSI:     {vwc_result['observed_rssi']:.2f} dBm")
                        print(f"  Dry soil RSSI:     {vwc_result['predicted_dry_rssi']:.2f} dBm")
                        print(f"  RSSI difference:   {vwc_result['observed_rssi'] - vwc_result['predicted_dry_rssi']:.2f} dB")
                        print(f"  Measurements used: {vwc_result['n_measurements']}")
                        print(f"  Bayesian samples:  {vwc_result['n_samples']}")
                        
                    else:
                        print(f"  ❌ VWC estimation failed: {vwc_result.get('error', 'Unknown error')}")
                
                else:
                    print(f"\n🌱 VWC ESTIMATION: ❌ Disabled (no model loaded)")
                    print(f"   To enable: Run VWC estimation notebook and place model in artifacts/")
                    
            else:
                print("\n⚠️  No distance data received from frontend - cannot estimate VWC")
            
            print(f"\n📊 Input Data Summary:")
            print(f"  Tag ID:              {metadata.get('tag_id', 'N/A')}")
            print(f"  Total Measurements:  {metadata.get('total_measurements', 0)}")
            print(f"  Measurement Duration: {metadata.get('duration', 0)}s")
            print(f"  RFID Groups:         {len(grouped_data)}")
            
            if grouped_data:
                print(f"\n📡 RFID Signal Quality:")
                for i, group in enumerate(grouped_data, 1):
                    freq_mhz = group['channel']
                    print(f"  Group {i} (Ant {group['antenna']}, {freq_mhz:.1f}MHz):")
                    print(f"    RSSI: {group['rssi_mean']:6.2f} ± {group['rssi_std']:5.2f} dBm ({group['count']} samples)")
            
            print(f"\n[Backend] ✓ Cycle #{data.get('cycle', self.cycle_count)} processed")
            print("="*70 + "\n")
            
        except Exception as e:
            print(f"[Backend] ❌ Error processing message: {e}")
            import traceback
            traceback.print_exc()
    
    def run(self):
        """
        Start the backend VWC estimation service
        """
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        
        print("="*70)
        print("🌱 RFID BACKEND - VWC ESTIMATION SERVICE")
        print("="*70)
        print(f"MQTT Broker: {self.broker}:{self.port}")
        print(f"Input Topic: {FRONTEND_TOPIC}")
        
        if self.vwc_estimator and self.vwc_estimator.model_loaded:
            print(f"VWC Model:   {os.path.basename(self.vwc_estimator.model_path)}")
            print("Status:      ✅ VWC Estimation ENABLED")
        else:
            print("Status:      ❌ VWC Estimation DISABLED")
        
        print("="*70)
        print("Function:    Receives distance + RFID data → Estimates soil moisture")
        print("Output:      VWC percentage with confidence intervals")
        print("="*70)
        
        print(f"\n[Backend] Connecting to MQTT broker...")
        self.client.connect(self.broker, self.port, 60)
        
        try:
            self.client.loop_forever()
        except KeyboardInterrupt:
            print("\n\n" + "="*70)
            print("🌱 VWC ESTIMATION SERVICE SHUTDOWN")
            print("="*70)
            print(f"Total cycles processed: {self.cycle_count}")
            if self.vwc_estimator and self.vwc_estimator.model_loaded:
                print("VWC estimations: ✅ Completed")
            print("="*70)
            print("\n[Backend] Disconnecting...")
            self.client.disconnect()
            print("[Backend] VWC service stopped cleanly.")


# =================================================================================================================================== #
# ---------------------------------------------------------- MAIN FUNCTION ---------------------------------------------------------- #
if __name__ == "__main__":
    # Find VWC model
    vwc_model_path = None
    possible_paths = [
        VWC_MODEL_PATH,
        "artifacts/reg2_complete_model.pt", 
        "notebooks/artifacts/reg2_complete_model.pt",
        "backend/vwc_estimator/artifacts/reg2_complete_model.pt"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            vwc_model_path = path
            break
    
    if not vwc_model_path:
        print("⚠️  No VWC model found. Backend will run in display-only mode.")
        print("   To enable VWC estimation:")
        print("   1. Run the VWC estimation notebook (06-VWC_Estimation.ipynb)")
        print("   2. Ensure model is saved to one of these locations:")
        for path in possible_paths:
            print(f"      - {path}")
    
    # Create and run VWC estimation backend
    backend = RFIDBackend(
        broker=BACKEND_MQTT_BROKER,
        port=BACKEND_MQTT_PORT,
        vwc_model_path=vwc_model_path
    )
    backend.run()
# =================================================================================================================================== #