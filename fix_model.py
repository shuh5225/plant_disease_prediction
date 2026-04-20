"""
Fix H5 model file by removing incompatible quantization_config
This handles Keras 3.x -> older Keras version compatibility issues
"""

import h5py
import json
import shutil
import os

model_h5 = "plant_model.h5"
model_backup = "plant_model_backup.h5"
model_fixed = "plant_model.h5"

if not os.path.exists(model_h5):
    print(f"❌ Model file '{model_h5}' not found!")
    exit(1)

print("🔧 Fixing H5 model file compatibility...")
print(f"   Creating backup: {model_backup}")

# Create backup
shutil.copy(model_h5, model_backup)

try:
    # Open the H5 file and fix the config
    with h5py.File(model_h5, 'r+') as f:
        if 'model_config' in f.attrs:
            config_str = f.attrs['model_config']
            if isinstance(config_str, bytes):
                config_str = config_str.decode('utf-8')
            
            config = json.loads(config_str)
            
            # Function to remove quantization_config recursively
            def remove_quantization_config(obj):
                if isinstance(obj, dict):
                    if 'quantization_config' in obj:
                        del obj['quantization_config']
                    for key, value in obj.items():
                        remove_quantization_config(value)
                elif isinstance(obj, list):
                    for item in obj:
                        remove_quantization_config(item)
            
            print("   Removing quantization_config from model...")
            remove_quantization_config(config)
            
            # Update the config
            fixed_config = json.dumps(config).encode('utf-8')
            f.attrs['model_config'] = fixed_config
            print("✓ Model config fixed!")
    
    print(f"\n✓ Successfully fixed the model!")
    print(f"✓ Backup saved as: {model_backup}")
    print(f"✓ Fixed model: {model_fixed}")
    
except Exception as e:
    print(f"❌ Error fixing model: {e}")
    print(f"\nRestoring backup...")
    shutil.copy(model_backup, model_h5)
    print("✓ Backup restored")
    import traceback
    traceback.print_exc()
