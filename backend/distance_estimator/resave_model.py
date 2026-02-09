# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Converts the trained moisture-aware PyTorch model to ONNX format for efficient deployment on the Raspberry Pi.                      #
# This script handles the new moisture-aware features and exports both the model and metadata.                                        #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- PATH DIRECTORY ---------------------------------------------------------- #
import sys                                                                                                                            #
import os                                                                                                                             #                                             
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))                                                                     #                              
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import torch                          # PyTorch for model handling.                                                                   #
import json                           # JSON for metadata saving.                                                                     #
import numpy as np                    # Numerical operations.                                                                         # 
import onnxruntime as ort             # ONNX Runtime for model verification.                                                          #      
from   ppe_nn_distance import PPE_NN  # Custom PPE-NN.                                                                                #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------------ CONFIGURATION -------------------------------------------------------- #
MODEL_PATH = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/backend/distance_estimator/moisture_distance_model.pt"           #
OUTPUT_DIR = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML"                                                                 #                                    
ONNX_MODEL_PATH = os.path.join(OUTPUT_DIR, "distance_net.onnx")                                                                       #
METADATA_PATH   = os.path.join(OUTPUT_DIR, "distance_net_metadata.json")                                                              #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ----------------------------------------------------------- MAIN FUNCTION --------------------------------------------------------- #
def main():
    """
    Export moisture-aware distance model to ONNX format for edge deployment.
    """
    
    print("="*80)
    print("EXPORTING MOISTURE-AWARE DISTANCE MODEL TO ONNX")
    print("="*80)
    
    # STEP 1: Load the trained model
    print(f"\n[1/5] Loading trained model from {MODEL_PATH}...")
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model file not found at {MODEL_PATH}")
        print("Please run the training script first to generate the model.")
        return False
    
    try:
        checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
        print("✓ Model checkpoint loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False
    

    # STEP 2: Extract model information
    print(f"\n[2/5] Extracting model information...")
    
    feature_cols     = checkpoint['feature_cols']
    scaler           = checkpoint['scaler']
    metrics          = checkpoint.get('metrics', {})
    moisture_results = checkpoint.get('moisture_results', [])
    
    input_dim = len(feature_cols)
    
    print(f"✓ Model information:")
    print(f"  - Input features: {input_dim}")
    print(f"  - Feature columns: {len(feature_cols)}")
    print(f"  - Test MAE: {metrics.get('test_mae', 'N/A'):.4f}m" if 'test_mae' in metrics else "  - Test MAE: N/A")
    print(f"  - Test RMSE: {metrics.get('test_rmse', 'N/A'):.4f}m" if 'test_rmse' in metrics else "  - Test RMSE: N/A")
    
    # Show moisture-aware features
    moisture_features = [col for col in feature_cols if 'moisture' in col.lower()]
    if moisture_features:
        print(f"  - Moisture features: {len(moisture_features)} ({', '.join(moisture_features)})")
    else:
        print(f"  - No explicit moisture features found")
    

    # STEP 3: Rebuild and load the model
    print(f"\n[3/5] Rebuilding model architecture...")
    
    try:
        model = PPE_NN(input_dim)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        print("✓ Model architecture rebuilt and weights loaded")
    except Exception as e:
        print(f"❌ Error rebuilding model: {e}")
        return False
    

    # STEP 4: Export to ONNX
    print(f"\n[4/5] Exporting to ONNX format...")
    
    try:
        # Create dummy input for ONNX export
        dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
        
        print(f"  - Input shape: {dummy_input.shape}")
        print(f"  - Output path: {ONNX_MODEL_PATH}")
        
        # Export to ONNX
        torch.onnx.export(
            model,                             # Model to export
            dummy_input,                       # Dummy input
            ONNX_MODEL_PATH,                   # Output path
            export_params=True,                # Export parameters
            opset_version=11,                  # ONNX opset version
            do_constant_folding=True,          # Optimize constant folding
            input_names=['features'],          # Input tensor name
            output_names=['log_distance'],     # Output tensor name
            dynamic_axes={                     # Dynamic batch size
                'features': {0: 'batch_size'},
                'log_distance': {0: 'batch_size'}
            }
        )
        
        onnx_size_kb = os.path.getsize(ONNX_MODEL_PATH) / 1024
        print(f"✓ ONNX model exported successfully ({onnx_size_kb:.1f} KB)")
        
    except Exception as e:
        print(f"❌ Error exporting to ONNX: {e}")
        return False
    
    # Step 5: Save metadata for frontend
    print(f"\n[5/5] Saving metadata for frontend deployment...")
    
    try:
        # Prepare scaler data for JSON serialization
        scaler_json = {}
        
        # Handle different scaler formats
        if isinstance(scaler['mean'], np.ndarray):
            scaler_json['mean'] = scaler['mean'].flatten().tolist()
        else:
            scaler_json['mean'] = scaler['mean']
            
        if isinstance(scaler['std'], np.ndarray):
            scaler_json['std'] = scaler['std'].flatten().tolist()
        else:
            scaler_json['std'] = scaler['std']
        
        scaler_json['log_offset'] = float(scaler['log_offset'])
        
        # Create metadata
        metadata = {
            'model_info': {
                'architecture': 'PPE_NN',
                'input_dim': input_dim,
                'layers': [16, 8, 1],
                'activation': 'ReLU',
                'output_type': 'log(distance + offset)',
                'training_framework': 'PyTorch',
                'export_format': 'ONNX_v11'
            },
            'feature_cols': feature_cols,
            'scaler': scaler_json,
            'performance_metrics': {
                'train_mae': float(metrics.get('train_mae', 0)),
                'train_rmse': float(metrics.get('train_rmse', 0)),
                'val_mae': float(metrics.get('val_mae', 0)),
                'val_rmse': float(metrics.get('val_rmse', 0)),
                'test_mae': float(metrics.get('test_mae', 0)),
                'test_rmse': float(metrics.get('test_rmse', 0))
            },
            'moisture_analysis': moisture_results if moisture_results else [],
            'deployment_info': {
                'target_platform': 'Raspberry_Pi',
                'inference_engine': 'ONNX_Runtime',
                'feature_engineering': 'build_feature_vector_in_main_frontend.py',
                'preprocessing_required': 'standardization_with_scaler'
            },
            'usage_notes': [
                'Features must be in exact order as feature_cols',
                'Apply standardization: (x - mean) / std',
                'Handle near-zero std features (tx_power) carefully',
                'Output is log-space: distance = exp(output) - log_offset',
                'Model expects float32 input tensors'
            ]
        }
        
        # Save metadata
        with open(METADATA_PATH, 'w') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        metadata_size_kb = os.path.getsize(METADATA_PATH) / 1024
        print(f"✓ Metadata saved successfully ({metadata_size_kb:.1f} KB)")
        
    except Exception as e:
        print(f"❌ Error saving metadata: {e}")
        return False
    
    # STEP 6: Verification and summary
    print(f"\n" + "="*80)
    print("EXPORT COMPLETE - VERIFICATION")
    print("="*80)
    
    # Test ONNX model loading
    try:
        session = ort.InferenceSession(ONNX_MODEL_PATH)
        
        # Test inference
        test_input  = np.random.randn(1, input_dim).astype(np.float32)
        input_name  = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        result = session.run([output_name], {input_name: test_input})
        
        print(f"✓ ONNX model verification successful")
        print(f"  - Input name: {input_name}")
        print(f"  - Output name: {output_name}")
        print(f"  - Test inference result: {result[0][0][0]:.6f} (log-space)")
        
    except ImportError:
        print("⚠️  ONNX Runtime not available for verification")
    except Exception as e:
        print(f"⚠️  ONNX model verification failed: {e}")
    
    # File summary
    print(f"\n📁 EXPORTED FILES:")
    print(f"  1. ONNX Model:      {ONNX_MODEL_PATH}")
    print(f"     Size:           {os.path.getsize(ONNX_MODEL_PATH) / 1024:.1f} KB")
    print(f"  2. Metadata:        {METADATA_PATH}")
    print(f"     Size:           {os.path.getsize(METADATA_PATH) / 1024:.1f} KB")
    
    # Deployment instructions
    print(f"\n🚀 DEPLOYMENT INSTRUCTIONS:")
    print(f"  1. Copy both files to your Raspberry Pi:")
    print(f"     scp {ONNX_MODEL_PATH} pi@your_pi:/path/to/frontend/")
    print(f"     scp {METADATA_PATH} pi@your_pi:/path/to/frontend/")
    print(f"  2. Update main_frontend.py paths if needed")
    print(f"  3. Ensure ONNX Runtime is installed: pip install onnxruntime")
    print(f"  4. The model is ready for edge inference!")
    
    # Performance summary
    if moisture_results:
        print(f"\n📊 MOISTURE-LEVEL PERFORMANCE:")
        for result in moisture_results:
            if isinstance(result['moisture'], (int, float)):
                print(f"  {result['moisture']*100:3.0f}% moisture: MAE={result['mae']:.4f}m, RMSE={result['rmse']:.4f}m")
    
    print(f"\n" + "="*80)
    print("✅ MOISTURE-AWARE MODEL EXPORT SUCCESSFUL!")
    print("="*80)
    
    return True
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------------- EXECUTION ----------------------------------------------------------- #
if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
# =================================================================================================================================== #