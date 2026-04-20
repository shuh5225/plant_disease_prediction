import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
        .main-header {
            font-size: 2.5rem;
            color: #2d5016;
            font-weight: bold;
            margin-bottom: 0.5rem;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            text-align: center;
        }
        .prediction-box {
            background-color: #f0f2f6;
            padding: 20px;
            border-radius: 10px;
            border-left: 5px solid #2d5016;
        }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# MODEL AND DATA LOADING
# ============================================================================

@st.cache_resource
def load_model():
    """Load the trained plant disease detection model."""
    # Get the directory where this script is located
    script_dir = Path(__file__).parent
    model_path = script_dir / "plant_model.h5"
    
    if not model_path.exists():
        st.error(f"❌ Model file not found at: {model_path}")
        st.stop()
    return tf.keras.models.load_model(str(model_path))

@st.cache_resource
def load_classes():
    """Load the class names."""
    # Get the directory where this script is located
    script_dir = Path(__file__).parent
    classes_path = script_dir / "classes.json"
    
    if not classes_path.exists():
        st.error(f"❌ Classes file not found at: {classes_path}")
        st.stop()
    with open(classes_path, 'r') as f:
        return json.load(f)

# Load model and classes
try:
    model = load_model()
    classes = load_classes()
    num_classes = len(classes)
except Exception as e:
    st.error(f"Error loading model or classes: {e}")
    st.stop()

# ============================================================================
# SIDEBAR - APP INFORMATION
# ============================================================================

with st.sidebar:
    st.markdown("### 🌱 Plant Disease Detection System")
    st.divider()
    
    st.markdown("""
    #### About This App
    This application uses a deep learning CNN model trained on the 
    **New Plant Diseases Dataset** to detect and classify plant diseases.
    
    **Features:**
    - Upload plant images
    - Get instant disease predictions
    - View confidence scores
    - See top 3 predictions
    
    #### Dataset Information
    - **Source:** Kaggle New Plant Diseases Dataset
    - **Classes:** """ + str(num_classes) + """
    - **Model:** Custom CNN with 4 Convolutional Blocks
    - **Input Size:** 224 × 224 pixels
    - **Batch Normalization:** Yes
    - **Data Augmentation:** Yes
    
    #### How to Use
    1. Upload an image of a plant leaf
    2. The model will analyze the image
    3. View the prediction and confidence score
    4. Check the top 3 predictions for comparison
    """)
    
    st.divider()
    st.markdown("#### Supported Plant Diseases")
    with st.expander("View all disease classes"):
        for i, cls in enumerate(classes, 1):
            st.write(f"{i}. {cls}")
    
    st.divider()
    st.markdown("""
    **Built with:** TensorFlow • Keras • Streamlit  
    **Version:** 1.0.0
    """)

# ============================================================================
# MAIN CONTENT
# ============================================================================

# Header
st.markdown('<div class="main-header">🌱 Plant Disease Detection Dashboard</div>', unsafe_allow_html=True)
st.markdown("Upload a plant leaf image to get an instant diagnosis")
st.divider()

# Create two columns
col1, col2 = st.columns([1.2, 1], gap="large")

# ============================================================================
# LEFT COLUMN - IMAGE UPLOAD AND DISPLAY
# ============================================================================

with col1:
    st.markdown("### 📸 Image Upload")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload an image of a plant leaf (JPG, JPEG, PNG, or BMP)"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = load_img(uploaded_file, target_size=(224, 224))
        
        st.markdown("#### Uploaded Image")
        st.image(image, use_column_width=True, caption="Plant Leaf Sample")
        
        # Make prediction
        image_array = img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)
        image_array = image_array / 255.0  # Normalize
        
        predictions = model.predict(image_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = classes[predicted_class_idx]
        confidence = float(predictions[0][predicted_class_idx])
        
        # Display prediction box
        st.markdown("#### 🎯 Prediction Result")
        with st.container():
            st.markdown(f"""
                <div class="prediction-box">
                    <h3 style="color: #2d5016; margin: 0;">Disease Detected</h3>
                    <h2 style="margin: 10px 0; color: #764ba2;">{predicted_class}</h2>
                    <p style="margin: 10px 0; font-size: 1.1rem;">Confidence: <strong>{confidence*100:.2f}%</strong></p>
                </div>
            """, unsafe_allow_html=True)
        
        # Confidence Score Progress Bar
        st.markdown("#### 📊 Confidence Score")
        st.progress(confidence, text=f"{confidence*100:.2f}%")
        
    else:
        st.info("👆 Upload an image to get started")

# ============================================================================
# RIGHT COLUMN - PREDICTIONS AND CHARTS
# ============================================================================

with col2:
    if uploaded_file is not None:
        st.markdown("#### 📈 Top 3 Predictions")
        
        # Get top 3 predictions
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        top_3_classes = [classes[idx] for idx in top_3_indices]
        top_3_scores = [predictions[0][idx] for idx in top_3_indices]
        
        # Create bar chart for top 3 predictions
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ['#2d5016', '#667eea', '#764ba2']
        bars = ax.barh(top_3_classes, top_3_scores, color=colors)
        
        # Customize chart
        ax.set_xlabel('Confidence Score', fontsize=11, fontweight='bold')
        ax.set_title('Top 3 Predictions', fontsize=12, fontweight='bold')
        ax.set_xlim(0, 1)
        
        # Add value labels on bars
        for i, (bar, score) in enumerate(zip(bars, top_3_scores)):
            ax.text(score, bar.get_y() + bar.get_height()/2, 
                   f'{score*100:.1f}%', 
                   ha='left', va='center', fontweight='bold', fontsize=10)
        
        # Add ranking labels
        for i, bar in enumerate(bars):
            rank = i + 1
            bar.set_label(f'Rank {rank}' if i == 0 else f'Rank {rank}')
        
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        
        # Prediction Details
        st.markdown("#### 📋 Detailed Scores")
        prediction_df = {
            'Rank': ['1st', '2nd', '3rd'],
            'Disease': top_3_classes,
            'Confidence': [f'{score*100:.2f}%' for score in top_3_scores]
        }
        st.dataframe(prediction_df, use_container_width=True, hide_index=True)
        
    else:
        st.info("📷 Upload an image to see predictions")

# ============================================================================
# FOOTER
# ============================================================================

st.divider()
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🔬 Model Info")
    st.caption(f"Classes: {num_classes}")

with col2:
    st.markdown("### 📊 Dataset")
    st.caption("New Plant Diseases Dataset")

with col3:
    st.markdown("### ⚙️ Framework")
    st.caption("TensorFlow/Keras 3.x")

st.markdown("""
---
<div style="text-align: center; color: gray; font-size: 0.9rem;">
    <p>Plant Disease Detection System © 2024 | Powered by Deep Learning</p>
    <p>For best results, use clear, well-lit images of plant leaves</p>
</div>
""", unsafe_allow_html=True)

