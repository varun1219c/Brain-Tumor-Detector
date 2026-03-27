import streamlit as st
import torch
import cv2
import numpy as np
from model import CNN

# Load model
model = CNN()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# Page setup
st.set_page_config(page_title="🧠 Brain Tumor Detector", page_icon="🧠", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    .stApp {background-color: #f0f8ff;}
    h1 {color: #4B0082; text-align:center;}
    .stButton>button {background-color:#4B0082; color:white; height:3em; width:100%;}
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🧠 Brain Tumor Detector")
st.markdown("Upload an MRI brain scan to check for tumor detection. The model will show prediction and confidence.")

# Sidebar instructions
st.sidebar.header("Instructions")
st.sidebar.info("""
1. Upload a clear MRI brain scan (jpg/png).  
2. Optionally, adjust brightness/contrast.  
3. Click 'Analyze Image' to get prediction.  
4. Confidence bar shows certainty.  
""")

# Upload MRI image
uploaded_file = st.file_uploader("Choose MRI image", type=["jpg","jpeg","png"])

if uploaded_file:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Optional sliders for preprocessing
    st.sidebar.subheader("Image Adjustments")
    brightness = st.sidebar.slider("Brightness", 0.5, 1.5, 1.0)
    contrast = st.sidebar.slider("Contrast", 0.5, 1.5, 1.0)
    img_adjusted = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness*50-50)
    
    # Columns layout
    col1, col2 = st.columns([1,1])
    
    col1.subheader("Uploaded Image")
    col1.image(img_adjusted, width=400)
    
    # Analyze button
    if col2.button("Analyze Image"):
        # Preprocess for model
        img_resized = cv2.resize(img_adjusted, (128,128))
        img_norm = img_resized / 255.0
        img_transposed = np.transpose(img_norm, (2,0,1))
        img_tensor = torch.tensor(img_transposed, dtype=torch.float32).unsqueeze(0)
        
        # Prediction
        pred = model(img_tensor)
        score = float(pred.item())
        
        # Display result card
        col2.subheader("Prediction Result")
        if score > 0.5:
            col2.error("Tumor Detected ❌")
        else:
            col2.success("Healthy ✅")
        
        # Confidence bar
        col2.subheader("Confidence")
        conf_value = score if score>0.5 else 1-score
        st.progress(conf_value)
        st.info(f"Confidence Score: {conf_value:.2f}")
    
    # Additional info
    st.markdown("---")
    st.subheader("About this tool")
    st.markdown("""
    - This is a brain tumor detection tool built using **PyTorch** and **Streamlit**.  
    - Predictions are made using a **CNN model** trained on MRI scans.  
    - Accuracy depends on the clarity of the image and scan type.  
    - This is for **educational purposes** and not a medical diagnosis.
    """)
    # To run "streamlit run app.py"