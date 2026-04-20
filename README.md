# � Plant Disease Detection — CNN Project

An end-to-end Deep Learning project that detects plant diseases from leaf images using a custom CNN model trained on the New Plant Diseases Dataset (Augmented).

---

## 📁 Project Structure

```
data_analytics-prj/
├── project.ipynb                           ← Main training notebook
├── app.py                                  ← Streamlit web application
├── requirements.txt                        ← All dependencies
├── classes.json                            ← Class names (38 diseases)
├── plant_model.h5                          ← Trained CNN model
├── plant_model_backup.h5                   ← Model backup
├── convert_model.py                        ← Model conversion utility
├── fix_model.py                            ← Model compatibility fixer
├── generate_classes.py                     ← Class names generator
├── README.md                               ← This file
├── New Plant Diseases Dataset(Augmented)/
│   ├── train/                              ← Training images (38 classes)
│   │   ├── Apple___Apple_scab/
│   │   ├── Tomato___Early_blight/
│   │   ├── Potato___Late_blight/
│   │   └── ... (36 more disease classes)
│   └── valid/                              ← Validation images
└── plant-dataset/                          ← Additional dataset folder
```

---

## ⚡ Quick Start

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Prepare the Dataset
The dataset is already included in the project:
- **Location**: `New Plant Diseases Dataset(Augmented)/`
- **Training classes**: 38 plant disease types
- **Images per class**: 500 (limited for faster training)
- **Total training images**: ~1,900 (500 × 38 classes)

### Step 3 — Run the Notebook (Optional - Model Already Trained)
If you want to retrain the model:
```bash
jupyter notebook project.ipynb
```
This will:
- Load and explore the dataset
- Build a custom CNN architecture with 4 convolutional blocks
- Apply data augmentation (flip, rotate, zoom)
- Train with GPU acceleration (mixed precision)
- Save the model as `plant_model.h5`

### Step 4 — Launch the Web App
```bash
streamlit run app.py
```
Opens at: `http://localhost:8501`

---

## 🧠 Model Architecture

**Custom CNN with 4 Convolutional Blocks:**
- Block 1: 32 filters → MaxPool → Dropout(0.25)
- Block 2: 64 filters → MaxPool → Dropout(0.25)
- Block 3: 128 filters → MaxPool → Dropout(0.25)
- Block 4: 256 filters → MaxPool → Dropout(0.25)
- Global Average Pooling
- Dense(512) → BatchNorm → Dropout(0.5)
- Dense(256) → BatchNorm → Dropout(0.5)
- Dense(38) → Softmax (output layer)

**Total Parameters**: ~3.2M

**Optimization**:
- Optimizer: Adam (lr=0.001)
- Loss: Categorical Crossentropy
- Mixed Precision Training (float16/float32)
- GPU acceleration enabled
- Early Stopping (patience=4)
- Learning Rate Reduction (0.5× on plateau)

---

## 📊 Dashboard Features

- **🔍 Disease Prediction** — Upload leaf images, get instant disease predictions
- **📊 Confidence Scores** — View top 3 predictions with confidence percentages
- **📈 Training History** — Accuracy and loss plots across epochs
- **🎯 Model Evaluation** — Confusion matrix and classification metrics
- **🌿 Disease Information** — 38 supported plant disease classes

---

## 🌿 Supported Plant Diseases (38 Classes)

**Apples** (4 classes):
- Apple scab, Black rot, Cedar apple rust, Healthy

**Tomato** (10 classes):
- Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Target spot, Yellow leaf curl virus, Mosaic virus, Spider mites, Healthy

**Potato** (3 classes):
- Early blight, Late blight, Healthy

**Corn** (4 classes):
- Common rust, Northern leaf blight, Gray leaf spot, Healthy

**Grape** (4 classes):
- Black rot, Esca (Black measles), Leaf blight, Healthy

**Peach** (2 classes):
- Bacterial spot, Healthy

**Pepper** (2 classes):
- Bacterial spot, Healthy

**Strawberry** (2 classes):
- Leaf scorch, Healthy

**Cherry** (2 classes):
- Powdery mildew, Healthy

**Orange** (1 class):
- Citrus greening

**Blueberry, Raspberry, Soybean, Squash** (4 classes):
- Healthy variants

---

## 📥 How to Use the App

1. **Open the Streamlit app**: `http://localhost:8501`
2. **Upload an image** in the sidebar (JPG, PNG format)
3. **Wait for prediction** (~2-5 seconds depending on system)
4. **View results**:
   - Predicted disease class
   - Confidence score (0-100%)
   - Top 3 predictions
5. **Explore metrics** in the sidebar for model performance

---

## 🔧 Training Details

- **Framework**: TensorFlow/Keras
- **Batch Size**: 64 (GPU) / 32 (CPU)
- **Epochs**: 10 (with early stopping)
- **Image Size**: 224×224 pixels
- **Data Augmentation**: Random flip, rotate, zoom
- **Training Time**: ~1-3 minutes on GPU, ~20-30 minutes on CPU
- **Validation Split**: Full validation dataset

---

## 📋 Requirements

See `requirements.txt` for all dependencies:
- TensorFlow >= 2.12.0
- Streamlit >= 1.32.0
- NumPy, Pandas, Matplotlib, Seaborn
- Scikit-learn, OpenCV, Pillow
- Jupyter, Kaggle API

---

## ⚙️ Troubleshooting

### Model Loading Error
If you see `quantization_config` error:
```bash
python fix_model.py
```
This automatically fixes model compatibility issues.

### Classes File Missing
If `classes.json` is missing:
```bash
python generate_classes.py
```

### GPU Not Detected
The app works on both CPU and GPU. GPU usage is optional and speeds up training.

---

## 📊 Project Performance

- **Training Accuracy**: ~84%
- **Validation Accuracy**: Varies by class (evaluated after training)
- **Model Size**: ~100+ MB (H5 format)
- **Prediction Time**: <1 second per image

---

## 🚀 Future Improvements

- [ ] Convert to TensorFlow Lite for mobile deployment
- [ ] Add explainability (GradCAM visualizations)
- [ ] Implement batch prediction
- [ ] Add disease treatment recommendations
- [ ] Support for multiple image formats
- [ ] Model quantization for faster inference

---

## 📝 Author

Created as a comprehensive Deep Learning project for plant disease detection.

## 📜 License

This project uses the New Plant Diseases Dataset (Augmented) from Kaggle.
