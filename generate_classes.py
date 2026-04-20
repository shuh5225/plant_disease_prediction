"""
Generate classes.json from the dataset directory structure
This extracts class names from the training data folders
"""

import json
import os
from pathlib import Path

# Define the training directory path
train_dir = Path(r'C:\Users\shuh5\Desktop\data_analytics-prj\New Plant Diseases Dataset(Augmented)\train')

print("📂 Scanning dataset directory for class names...")

if not train_dir.exists():
    print(f"❌ Training directory not found: {train_dir}")
    exit(1)

# Get all subdirectories (class names)
class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

if not class_names:
    print(f"❌ No class folders found in {train_dir}")
    exit(1)

print(f"\n✓ Found {len(class_names)} classes:")
for i, cls in enumerate(class_names, 1):
    class_dir = train_dir / cls
    num_images = len(list(class_dir.glob('*')))
    print(f"  {i:2d}. {cls:50s} ({num_images} images)")

# Save to classes.json
classes_path = "classes.json"
with open(classes_path, 'w') as f:
    json.dump(class_names, f, indent=4)

print(f"\n✓ Successfully created {classes_path}")
print(f"✓ Total classes saved: {len(class_names)}")
