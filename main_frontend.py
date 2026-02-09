# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Main function of the Front-End. Currently, it is a Front-End MQTT subscriber for the RFID Sensor System. It receives the raw RFID   #
# measurements from the RFID reader, processes them (feature engineering), and performs distance estimation using an ONNX NN model.   #
# It then sends the grouped data and distance estimation results to the Back-End via MQTT for Bayesian VWC inference.                 #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import time                                 # Time handling.                                                                          #
import psutil                               # System and process utilities (memory, CPU).                                             #
import os                                   # Operating system interactions.                                                          #
import json                                 # JSON operations.                                                                        #
import numpy            as np               # Numerical operations.                                                                   #
import paho.mqtt.client as mqtt             # MQTT client for communication.                                                          #
import onnxruntime      as ort              # ONNX Runtime for NN inference.                                                          #
from   collections      import defaultdict  # For grouping measurements.                                                              #
from   datetime         import datetime     # Date and time handling.                                                                 #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- CONFIGURATION ---------------------------------------------------------- #
FRONTEND_MQTT_BROKER = "localhost"                                                                                                    #
FRONTEND_MQTT_PORT   = 18300                                                                                                          #
BACKEND_MQTT_BROKER  = "158.109.66.170"                                                                                               #
BACKEND_MQTT_PORT    = 1883                                                                                                           #
BACKEND_TOPIC        = "rfid/distance_estimation"                                                                                     #
MEASUREMENT_DURATION = 5                             # Duration of each measurement cycle [seconds]                                   #
CYCLE_DELAY          = 20                            # Delay between measurement cycles   [seconds]                                   #
FRONTEND_MODEL_PATH  = "distance_net.onnx"                                                                                            #
METADATA_PATH        = "distance_net_metadata.json"                                                                                   #
SPEED_OF_LIGHT       = 299792458                     # [m/s]                                                                          #
TARGET_TAG_ID        = "000833b2ddd9014000000000"                                                                                     #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- HELPER FUNCTIONS -------------------------------------------------------- #
def MHz_to_Hz(freq_mhz):
    return freq_mhz * 1e6

def get_lambda(freq_hz):
    return SPEED_OF_LIGHT / freq_hz

def monitor_resources():
    """Monitor memory and CPU usage"""
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    cpu_percent = process.cpu_percent(interval=0.1)
    return memory_mb, cpu_percent
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- FRONT-END CLASS --------------------------------------------------------- #
class FrontendDataCollector:
    """
    Collects and processes RFID measurements from the reader, and estimated distance with the deployed, trained neural network 
    through ONNX inference. 
    """
    
    def __init__(self, frontend_broker, frontend_port, backend_broker, backend_port, model_path, metadata_path):
        """
        Initialize frontend data collector.

        Parameters:
            - frontend_broker [str]: Frontend MQTT broker IP address
            - frontend_port   [int]: Frontend MQTT broker port
            - backend_broker  [str]: Backend MQTT broker IP address
            - backend_port    [int]: Backend MQTT broker port
            - model_path      [str]: Path to ONNX model file
            - metadata_path   [str]: Path to model metadata JSON file
        """
        self.frontend_broker = frontend_broker
        self.frontend_port   = frontend_port
        self.backend_broker  = backend_broker
        self.backend_port    = backend_port
        self.model_path      = model_path
        self.metadata_path   = metadata_path
        
        self.measurements    = []
        self.frontend_client = None
        self.backend_client  = None
        
        # ONNX components
        self.session         = None
        self.feature_cols    = []
        self.scaler_mean     = None
        self.scaler_std      = None
        self.log_offset      = None
        self.unique_channels = []  # For one-hot encoding
        
        # Timing tracking
        self.timing = {
            'collection_start': 0,
            'collection_end': 0,
            'grouping_start': 0,
            'grouping_end': 0,
            'inference_start': 0,
            'inference_end': 0,
            'transmission_start': 0,
            'transmission_end': 0,
            'total_start': 0,
            'total_end': 0
        }
        
        # Cycle tracking
        self.cycle_count        = 0
        self.total_measurements = 0
        
        # Load model at initialization
        self._load_model()
        
    def _load_model(self):
        """
        Load the ONNX model and metadata
        """
        try:
            print(f"[Frontend] Loading ONNX model from {self.model_path}...")
            
            # Load ONNX model
            self.session = ort.InferenceSession(self.model_path)
            
            # Load metadata
            with open(self.metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.feature_cols = metadata['feature_cols']
            scaler            = metadata['scaler']
            
            # Convert scaler lists to numpy arrays
            self.scaler_mean = np.array(scaler['mean']).reshape(1, -1)
            self.scaler_std  = np.array(scaler['std']).reshape(1, -1)
            self.log_offset  = scaler['log_offset']
            
            # Extract unique channels from feature_cols (for one-hot encoding)
            self.unique_channels = sorted([
                float(col.replace('freq_ch_', ''))
                for col in self.feature_cols 
                if col.startswith('freq_ch_')
            ])
            
            print(f"[Frontend] ✓ ONNX model loaded successfully")
            print(f"[Frontend]   - Input features: {len(self.feature_cols)}")
            print(f"[Frontend]   - Frequency channels: {self.unique_channels}")
            print(f"[Frontend]   - ONNX Runtime version: {ort.__version__}")
            
        except Exception as e:
            print(f"[Frontend] ✗ Error loading model: {e}")
            import traceback
            traceback.print_exc()
            print(f"[Frontend] Continuing without NN inference...")
            self.session = None
    
    def on_frontend_connect(self, client, userdata, flags, reason_code, properties=None):
        """
        Callback when connected to frontend MQTT broker. Subscribe to RFID data topic.
        
        Parameters:
            - client [paho.mqtt.client.Client]: MQTT client instance
            - userdata: User data (not used)
            - flags: Connection flags (not used)
            - reason_code: Connection result code
            - properties: MQTT v5 properties (not used)
        """
        print(f"[Frontend] Connected to frontend broker: {reason_code}")
        client.subscribe("rfid/tde")
        
    def on_frontend_message(self, client, userdata, msg):
        """
        Callback when receiving RFID data from reader.
        
        Parameters:
            - client [paho.mqtt.client.Client]: MQTT client instance
            - userdata: User data (not used)
            - msg [paho.mqtt.client.MQTTMessage]: Received MQTT message
        """
        try:
            data = json.loads(msg.payload.decode())
            
            if 'data' in data:
                tag_id = data['data'].get('idHex')
                if TARGET_TAG_ID is not None and tag_id != TARGET_TAG_ID:
                    return 
                power = data['data'].get('power', data['data'].get('transmitPower', 0))
                
                measurement = {
                    'timestamp': data.get('timestamp'),
                    'antenna': data['data'].get('antenna'),
                    'channel': data['data'].get('channel'),
                    'peakRssi': data['data'].get('peakRssi'),
                    'phase': data['data'].get('phase'),
                    'idHex': data['data'].get('idHex'),
                    'power': power
                }
                
                self.measurements.append(measurement)
                
        except Exception as e:
            print(f"[Frontend] Error parsing message: {e}")
    
    def on_backend_connect(self, client, userdata, flags, reason_code, properties=None):
        """
        Callback when connected to backend MQTT broker.
        
        Parameters:
            - client [paho.mqtt.client.Client]: MQTT client instance
            - userdata: User data (not used)
            - flags: Connection flags (not used)
            - reason_code: Connection result code
            - properties: MQTT v5 properties (not used)
        """
        print(f"[Frontend] Connected to backend broker: {reason_code}")
    
    def group_measurements(self):
        """
        Group measurements by antenna and channel.
        
        Returns:
            - grouped_data [list]: List of grouped measurement dictionaries
        """
        if not self.measurements:
            return []
        
        # Group by antenna and channel
        groups = defaultdict(list)
        
        for m in self.measurements:
            key = (m['antenna'], m['channel'])
            groups[key].append(m)
        
        grouped_data = []
        for (antenna, channel), data_list in groups.items():
            rssi_values  = [d['peakRssi'] for d in data_list if d['peakRssi'] is not None]
            phase_values = [d['phase'] for d in data_list if d['phase'] is not None]
            power_values = [d['power'] for d in data_list if d['power'] is not None]
            
            if rssi_values and phase_values and power_values:
                grouped_data.append({
                    'antenna': antenna,
                    'channel': channel,
                    'rssi_mean': float(np.mean(rssi_values)),
                    'rssi_std': float(np.std(rssi_values)),
                    'phase_mean': float(np.mean(phase_values)),
                    'phase_std': float(np.std(phase_values)),
                    'tx_power': float(np.mean(power_values)),
                    'count': len(data_list)
                })
        
        return grouped_data
    
    def build_feature_vector(self, grouped_data):
        """
        Build feature vector matching ppe_nn_distance.py feature engineering.
        
        Parameters:
            - grouped_data [list]: List of grouped measurement dictionaries.
        """
        if not grouped_data:
            return None
        
        # Get channel
        channel = grouped_data[0]['channel']
        
        # Calculate frequency features
        freq_hz    = MHz_to_Hz(channel)
        wavelength = get_lambda(freq_hz)
        
        # Initialize feature dictionary
        features = {
            'wavelength': wavelength
        }
        
        # One-hot encode frequency channels
        for ch in self.unique_channels:
            features[f'freq_ch_{ch:.1f}'] = 1.0 if abs(ch - channel) < 0.1 else 0.0
        
        # Per-antenna features
        antenna_data = {g['antenna']: g for g in grouped_data}
        
        for ant in [1, 2]:
            if ant not in antenna_data:
                # Missing antenna - fill with zeros
                features[f'rssi_mean_a{ant}']  = 0.0
                features[f'rssi_std_a{ant}']   = 0.0
                features[f'phase_mean_a{ant}'] = 0.0
                features[f'phase_std_a{ant}']  = 0.0
                features[f'phase_sin_a{ant}']  = 0.0
                features[f'phase_cos_a{ant}']  = 0.0
                features[f'tx_power_a{ant}']   = 0.0
            else:
                group = antenna_data[ant]
                
                # RSSI features
                features[f'rssi_mean_a{ant}'] = group['rssi_mean']
                features[f'rssi_std_a{ant}']  = group['rssi_std']
                
                # Phase features (convert to radians for sin/cos)
                phase_mean_deg = group['phase_mean']
                phase_std_deg  = group['phase_std']
                phase_mean_rad = np.deg2rad(phase_mean_deg)
                phase_std_rad  = np.deg2rad(phase_std_deg)
                features[f'phase_mean_a{ant}'] = phase_mean_rad
                features[f'phase_std_a{ant}']  = phase_std_rad
                features[f'phase_sin_a{ant}']  = float(np.sin(phase_mean_rad))
                features[f'phase_cos_a{ant}']  = float(np.cos(phase_mean_rad))
                
                # Power feature
                features[f'tx_power_a{ant}'] = 29.0
        
        # Cross-antenna features (only if both antennas present)
        if 1 in antenna_data and 2 in antenna_data:
            features['rssi_diff']  = features['rssi_mean_a1'] - features['rssi_mean_a2']
            features['phase_diff'] = features['phase_mean_a1'] - features['phase_mean_a2']
            features['rssi_avg']   = 0.5 * (features['rssi_mean_a1'] + features['rssi_mean_a2'])
            features['phase_avg']  = 0.5 * (features['phase_mean_a1'] + features['phase_mean_a2'])
        else:
            features['rssi_diff']  = 0.0
            features['phase_diff'] = 0.0
            features['rssi_avg']   = 0.0
            features['phase_avg']  = 0.0
        
        if any('moisture' in col for col in self.feature_cols):
            moisture_level = 0.08  # Default assumption
            
            features['moisture_level'] = moisture_level
            features['moisture_squared'] = moisture_level ** 2
            features['moisture_cubed'] = moisture_level ** 3
            
            print(f"[DEBUG] Added moisture features with default level: {moisture_level:.2%}")
        
        return features
        
    def run_inference(self, grouped_data):
        """
        Run ONNX inference with complete feature engineering
        
        Parameters:
            - grouped_data [list]: List of grouped measurement dictionaries.

        Returns:
            - inference_result [dict]: Dictionary with distance estimation results
        """
        if self.session is None or not grouped_data:
            return None
        
        self.timing['inference_start'] = time.time()
        
        try:
            # Build feature vector
            features = self.build_feature_vector(grouped_data)
            
            if features is None:
                return None
            
            # Create feature vector in correct order
            X = np.array([features.get(col, 0.0) for col in self.feature_cols])
            
            print(f"\n{'='*70}")
            print(f"DEBUG: RAW FEATURES (before standardization)")
            print(f"{'='*70}")
            for i, col in enumerate(self.feature_cols):
                print(f"{i:2d}. {col:20s} = {X[i]:12.6f}")
            
            X_std = np.zeros_like(X)
            
            for i, col in enumerate(self.feature_cols):
                mean_val = self.scaler_mean.flatten()[i]
                std_val = self.scaler_std.flatten()[i]
                
                # Check if this is a constant feature (std = 0)
                if std_val < 1e-6:
                    X_std[i] = X[i] - mean_val
                else:
                    # Normal standardization
                    X_std[i] = (X[i] - mean_val) / std_val
            
            print(f"\n{'='*70}")
            print(f"DEBUG: STANDARDIZED FEATURES")
            print(f"{'='*70}")
            print(f"Statistics:")
            print(f"  Min:  {X_std.min():10.3f}")
            print(f"  Max:  {X_std.max():10.3f}")
            print(f"  Mean: {X_std.mean():10.3f}")
            print(f"\nDetailed values:")
            for i, col in enumerate(self.feature_cols):
                print(f"{i:2d}. {col:20s} = {X_std[i]:12.6f}  (μ={self.scaler_mean.flatten()[i]:.3f}, σ={self.scaler_std.flatten()[i]:.6f})")
            
            # Prepare for ONNX
            X_input = X_std.astype(np.float32).reshape(1, -1)
            
            # ONNX Inference
            input_name  = self.session.get_inputs()[0].name
            output_name = self.session.get_outputs()[0].name
            y_pred_log  = self.session.run([output_name], {input_name: X_input})[0][0][0]
            
            print(f"\n{'='*70}")
            print(f"Model Prediction:")
            print(f"  Log-space output:    {y_pred_log:.6f}")
            print(f"  exp({y_pred_log:.6f}) = {np.exp(y_pred_log):.6f}")
            print(f"  Log offset:          {self.log_offset:.6f}")
            
            # Convert from log-space to meters
            distance_meters = np.exp(y_pred_log) - self.log_offset
            
            print(f"  Final distance:      {distance_meters:.6f} m = {distance_meters*100:.2f} cm")
            print(f"{'='*70}\n")
            
            self.timing['inference_end'] = time.time()
            inference_time = self.timing['inference_end'] - self.timing['inference_start']
            
            return {
                'distance_meters': float(distance_meters),
                'distance_cm': float(distance_meters * 100),
                'inference_time_ms': inference_time * 1000
            }
            
        except Exception as e:
            print(f"[Frontend] Inference error: {e}")
            import traceback
            traceback.print_exc()
            self.timing['inference_end'] = time.time()
            return None
    
    def send_to_backend(self, grouped_data, inference_result):
        """
        Send processed data and inference results to backend
        
        Parameters:
            - grouped_data     [list]: List of grouped measurement dictionaries
            - inference_result [dict]: Dictionary with distance estimation results
        """
        if not grouped_data:
            print("[Frontend] No data to send")
            return
        
        self.timing['transmission_start'] = time.time()
        
        payload = {
            'timestamp': datetime.now().isoformat(),
            'cycle': self.cycle_count,
            'grouped_data': grouped_data,
            'inference': inference_result,
            'metadata': {
                'total_measurements': len(self.measurements),
                'duration': MEASUREMENT_DURATION,
                'tag_id': self.measurements[0].get('idHex') if self.measurements else None,
                'frontend_timing': {
                    'collection_time': self.timing['collection_end'] - self.timing['collection_start'],
                    'grouping_time': self.timing['grouping_end'] - self.timing['grouping_start'],
                    'inference_time': (self.timing['inference_end'] - self.timing['inference_start']) * 1000 if inference_result else 0
                }
            }
        }
        
        try:
            payload_json    = json.dumps(payload)
            payload_size_kb = len(payload_json.encode('utf-8')) / 1024
            
            self.backend_client.publish(BACKEND_TOPIC, payload_json)
            
            self.timing['transmission_end'] = time.time()
            transmission_time = self.timing['transmission_end'] - self.timing['transmission_start']
            
            print(f"[Frontend] Sent results to backend")
            if inference_result:
                print(f"[Frontend]   → Estimated distance: {inference_result['distance_cm']:.1f} cm ({inference_result['distance_meters']:.3f} m)")
                print(f"[Frontend]   → Inference time: {inference_result['inference_time_ms']:.2f} ms")
            print(f"[Frontend]   → Payload size: {payload_size_kb:.2f} KB")
            print(f"[Frontend]   → Transmission time: {transmission_time*1000:.2f} ms")
            
        except Exception as e:
            print(f"[Frontend] Error sending to backend: {e}")
    
    def run_single_cycle(self, duration):
        """
        Run a single measurement cycle.
        
        Parameters:
            - duration [int]: Duration of measurement collection in seconds
        """
        # Clear measurements from previous cycle
        self.measurements = []
        
        # Reset timing for this cycle
        self.timing = {key: 0 for key in self.timing}
        self.timing['total_start'] = time.time()
        
        self.cycle_count += 1
        
        print(f"\n{'='*60}")
        print(f"CYCLE #{self.cycle_count} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}")
        
        print(f"[1/4] Starting RFID reader...")
        self.frontend_client.publish('rfid/c', 
            json.dumps({"command": "start", "command_id": f"{self.cycle_count}23", 
                    "payload": {"doNotPersistState": True}}))
        
        # Collect data
        self.timing['collection_start'] = time.time()
        print(f"[2/4] Collecting measurements for {duration} seconds...")
        start_time = time.time()
        
        while time.time() - start_time < duration:
            time.sleep(0.1)
        
        self.timing['collection_end'] = time.time()
        collection_time = self.timing['collection_end'] - self.timing['collection_start']
        
        # Stop reader
        self.frontend_client.publish('rfid/c', 
            json.dumps({"command": "stop", "command_id": f"{self.cycle_count}21", "payload": {}}))
        
        print(f"[3/4] Processing data...")
        print(f"  → Collected {len(self.measurements)} measurements in {collection_time:.3f}s")
        
        # Update total
        self.total_measurements += len(self.measurements)
        
        # Group
        self.timing['grouping_start'] = time.time()
        grouped_data = self.group_measurements()
        self.timing['grouping_end'] = time.time()
        grouping_time = self.timing['grouping_end'] - self.timing['grouping_start']
        
        print(f"  → Grouped into {len(grouped_data)} categories in {grouping_time*1000:.2f}ms")
        
        # Run NN inference
        print(f"[4/4] Running NN inference...")
        inference_result = self.run_inference(grouped_data)
        
        # Send to backend
        self.send_to_backend(grouped_data, inference_result)
        
        # Summary for this cycle
        self.timing['total_end'] = time.time()
        cycle_time = self.timing['total_end'] - self.timing['total_start']
        
        memory_mb, cpu = monitor_resources()
        print(f"\n{'-'*60}")
        print(f"Cycle Summary:")
        print(f"  Measurements: {len(self.measurements)} (Total: {self.total_measurements})")
        print(f"  Cycle time: {cycle_time:.3f}s")
        if inference_result:
            print(f"  Inference: {inference_result['inference_time_ms']:.2f}ms")
        print(f"  Memory: {memory_mb:.1f} MB | CPU: {cpu:.1f}%")
        print(f"{'-'*60}")
        
    def run_continuous(self, duration=MEASUREMENT_DURATION, delay=CYCLE_DELAY):
        """
        Main continuous loop - runs measurement cycles indefinitely
        
        Parameters:
            - duration [int]: Duration of each measurement cycle in seconds
            - delay    [int]: Delay between measurement cycles in seconds
        """
        print("="*60)
        print("RFID Frontend - Continuous Distance Estimation")
        print("="*60)
        print(f"Configuration:")
        print(f"  - Measurement duration: {duration}s")
        print(f"  - Cycle delay: {delay}s")
        print(f"  - Frontend broker: {self.frontend_broker}:{self.frontend_port}")
        print(f"  - Backend broker: {self.backend_broker}:{self.backend_port}")
        print(f"  - Press Ctrl+C to stop")
        print("="*60)
        
        initial_memory, _ = monitor_resources()
        print(f"Initial Memory: {initial_memory:.2f} MB\n")
        
        # Connect to brokers (persistent connections)
        self.frontend_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.frontend_client.on_connect = self.on_frontend_connect
        self.frontend_client.on_message = self.on_frontend_message
        
        print(f"Connecting to frontend broker...")
        self.frontend_client.connect(self.frontend_broker, self.frontend_port, 60)
        
        self.backend_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.backend_client.on_connect = self.on_backend_connect
        
        print(f"Connecting to backend broker...")
        self.backend_client.connect(self.backend_broker, self.backend_port, 60)
        
        # Start MQTT loops
        self.frontend_client.loop_start()
        self.backend_client.loop_start()
        time.sleep(2)
        
        print("✓ Connections established\n")

        print("\n[Setup] Configuring RFID reader mode (29.0 dBm)...")
    
        reader_config = {
            "command": "set_mode",
            "command_id": "power_setup",
            "payload": {
                "antennaStopCondition": {"type": "SINGLE_INVENTORY_LIMITED_DURATION", "value": 1000},
                "antennas": [1, 2],
                "delayAfterSelects": 0,
                "delayBetweenAntennaCycles": {"duration": 75, "type": "NO_TAGS"},
                "environment": "LOW_INTERFERENCE",
                "filter": {"match": "prefix", "operation": "include", "value": ""},
                "radioStartConditions": {},
                "radioStopConditions": {},
                "reportFilter": {"duration": 0, "type": "RADIO_WIDE"},
                "tagMetaData": ["ANTENNA", "RSSI", "CHANNEL", "PC", "XPC", "CRC", "MAC", "HOSTNAME", "SEEN_COUNT", "PHASE"],
                "transmitPower": [29.0, 29.0],
                "type": "SIMPLE"
            }
        }
        
        self.frontend_client.publish('rfid/c', json.dumps(reader_config))
        time.sleep(1)
        print("[Setup] ✓ RFID reader configured with 29.0 dBm on both antennas\n")
        
        try:
            # Infinite loop
            while True:
                # Run one measurement cycle
                self.run_single_cycle(duration)
                
                # Wait before next cycle
                print(f"\nWaiting {delay}s before next cycle...")
                time.sleep(delay)
                
        except KeyboardInterrupt:
            print("\n\n" + "="*60)
            print("SHUTDOWN REQUESTED")
            print("="*60)
            
        finally:
            # Cleanup on exit
            print("Stopping RFID reader...")
            self.frontend_client.publish('rfid/c', 
                json.dumps({"command": "stop", "command_id": "999", "payload": {}}))
            
            time.sleep(1)
            
            print("Disconnecting from brokers...")
            self.frontend_client.loop_stop()
            self.backend_client.loop_stop()
            self.frontend_client.disconnect()
            self.backend_client.disconnect()
            
            # Final summary
            final_memory, cpu = monitor_resources()
            print("\n" + "="*60)
            print("FINAL SUMMARY")
            print("="*60)
            print(f"Total cycles: {self.cycle_count}")
            print(f"Total measurements: {self.total_measurements}")
            if self.cycle_count > 0:
                print(f"Avg measurements/cycle: {self.total_measurements/self.cycle_count:.1f}")
            print(f"Memory usage: {final_memory:.2f} MB (+{final_memory-initial_memory:.2f} MB)")
            print(f"CPU usage: {cpu:.1f}%")
            print("="*60)
            print("Frontend stopped cleanly.")
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- MAIN FUNCTION ---------------------------------------------------------- #
def main():
    """Entry point"""
    collector = FrontendDataCollector(
        frontend_broker=FRONTEND_MQTT_BROKER,
        frontend_port=FRONTEND_MQTT_PORT,
        backend_broker=BACKEND_MQTT_BROKER,
        backend_port=BACKEND_MQTT_PORT,
        model_path=FRONTEND_MODEL_PATH,
        metadata_path=METADATA_PATH
    )
    
    try:
        # Run continuous measurement cycles
        collector.run_continuous(
            duration=MEASUREMENT_DURATION,
            delay=CYCLE_DELAY
        )
    except Exception as e:
        print(f"\n[Frontend] Fatal error: {e}")
        import traceback
        traceback.print_exc()
# =================================================================================================================================== #


if __name__ == "__main__":
    main()