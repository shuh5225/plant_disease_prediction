"""
Convert the H5 model to SavedModel format for better compatibility
Run this script once to convert the model
"""

import tensorflow as tf
import os

print("Converting model to SavedModel format for better compatibility...")

model_h5 = "plant_model.h5"
model_saved = "plant_model_saved"

if not os.path.exists(model_h5):
    print(f"❌ Model file '{model_h5}' not found!")
    exit(1)

try:
    print(f"\n📂 Loading H5 model: {model_h5}")
    # Load with compile=False to avoid issues
    model = tf.keras.models.load_model(model_h5, compile=False)
    
    print(f"✓ Model loaded successfully!")
    print(f"  Model shape info: {model.input_shape} -> {model.output_shape}")
    
    # Recompile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\n💾 Saving to SavedModel format: {model_saved}/")
    # Save in SavedModel format (more compatible)
    model.save(model_saved)
    
    print(f"✓ Model successfully converted and saved!")
    print(f"\nYou can now delete the old 'plant_model.h5' and the app will use '{model_saved}/'")
    print(f"Or keep both - the app will use the SavedModel if available.")
    
except Exception as e:
    print(f"❌ Error during conversion: {e}")
    import traceback
    traceback.print_exc()
