# 🧠 Brain Tumor Detector

AI-powered MRI analysis using CNN + PyTorch + Streamlit

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-4B0082?style=for-the-badge)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

---

## 🚀 Overview

This project is a deep learning-based web application that detects brain tumors from MRI scans. It uses a Convolutional Neural Network (CNN) trained on medical imaging data and provides real-time predictions through a clean Streamlit interface.

## ✨ Features

- Upload MRI images (JPG/PNG)
- Real-time tumor detection
- Confidence score visualization
- Brightness & contrast adjustment
- User-friendly web interface

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python |
| ML Framework | PyTorch |
| Image Processing | OpenCV |

## 📁 Project Structure

```
Brain-Tumor-Detector-app/
│
├── app.py
├── train.py
├── predict.py
├── dataset.py
├── model.py
├── model.pth
├── requirements.txt
│
└── data/
    └── brain_tumor_dataset/
        ├── yes/
        └── no/
```

## ⚙️ Installation

**1. Create environment**

```bash
conda create -n brain python=3.9
conda activate brain
```

**2. Install dependencies**

```bash
pip install torch torchvision
pip install numpy opencv-python streamlit scikit-learn matplotlib
```

## 🧠 Train Model

```bash
python train.py
```

Generates: `model.pth`

## 🌐 Run Application

```bash
streamlit run app.py
```

Open: `http://localhost:8501`

## 🧪 Test Prediction

```bash
python predict.py
```

## 📊 Model Details

- Input: 128 × 128 RGB images
- Architecture: CNN (Conv + Pool + FC)
- Output: Binary classification
- Loss: BCELoss

## ⚠️ Disclaimer

This project is for educational purposes only and not for medical diagnosis.

## 🚀 Future Improvements

- Improve accuracy with a larger dataset
- Add an authentication system
- Deploy on cloud
- Real-time webcam detection

---

<p align="center">© 2026 Varun Rao | AI Project Portfolio</p>
