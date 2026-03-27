<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Brain Tumor Detector</title>

<style>
    body {
        font-family: 'Segoe UI', sans-serif;
        margin: 0;
        background: #f5f7fb;
        color: #333;
    }

    header {
        background: linear-gradient(135deg, #4B0082, #6a0dad);
        color: white;
        padding: 40px 20px;
        text-align: center;
    }

    header h1 {
        font-size: 2.5rem;
        margin: 0;
    }

    header p {
        margin-top: 10px;
        font-size: 1.1rem;
        opacity: 0.9;
    }

    .container {
        max-width: 1000px;
        margin: auto;
        padding: 30px 20px;
    }

    .card {
        background: white;
        padding: 20px;
        margin-bottom: 20px;
        border-radius: 12px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.08);
    }

    h2 {
        color: #4B0082;
        margin-bottom: 10px;
    }

    ul {
        line-height: 1.8;
    }

    code {
        background: #eee;
        padding: 4px 6px;
        border-radius: 5px;
    }

    pre {
        background: #1e1e1e;
        color: #00ffcc;
        padding: 15px;
        border-radius: 10px;
        overflow-x: auto;
    }

    .badge {
        display: inline-block;
        background: #4B0082;
        color: white;
        padding: 6px 12px;
        border-radius: 20px;
        margin: 5px 5px 0 0;
        font-size: 0.85rem;
    }

    footer {
        text-align: center;
        padding: 20px;
        color: #777;
        font-size: 0.9rem;
    }
</style>
</head>

<body>

<header>
    <h1>🧠 Brain Tumor Detector</h1>
    <p>AI-powered MRI analysis using CNN + PyTorch + Streamlit</p>

    <div>
        <span class="badge">Python</span>
        <span class="badge">PyTorch</span>
        <span class="badge">Streamlit</span>
        <span class="badge">Deep Learning</span>
        <span class="badge">Git</span>
    </div>
</header>

<div class="container">

<div class="card">
<h2>🚀 Overview</h2>
<p>
This project is a deep learning-based web application that detects brain tumors from MRI scans.
It uses a Convolutional Neural Network (CNN) trained on medical imaging data and provides real-time predictions through a clean Streamlit interface.
</p>
</div>

<div class="card">
<h2>✨ Features</h2>
<ul>
    <li>Upload MRI images (JPG/PNG)</li>
    <li>Real-time tumor detection</li>
    <li>Confidence score visualization</li>
    <li>Brightness & contrast adjustment</li>
    <li>User-friendly web interface</li>
</ul>
</div>

<div class="card">
<h2>🛠️ Tech Stack</h2>
<ul>
    <li><b>Frontend:</b> Streamlit</li>
    <li><b>Backend:</b> Python</li>
    <li><b>ML Framework:</b> PyTorch</li>
    <li><b>Image Processing:</b> OpenCV</li>
</ul>
</div>

<div class="card">
<h2>📁 Project Structure</h2>
<pre>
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
</pre>
</div>

<div class="card">
<h2>⚙️ Installation</h2>

<h3>1. Create Environment</h3>
<pre>
conda create -n brain python=3.9
conda activate brain
</pre>

<h3>2. Install Dependencies</h3>
<pre>
pip install torch torchvision
pip install numpy opencv-python streamlit scikit-learn matplotlib
</pre>
</div>

<div class="card">
<h2>🧠 Train Model</h2>
<pre>python train.py</pre>
<p>Generates: <code>model.pth</code></p>
</div>

<div class="card">
<h2>🌐 Run Application</h2>
<pre>streamlit run app.py</pre>
<p>Open: <code>http://localhost:8501</code></p>
</div>

<div class="card">
<h2>🧪 Test Prediction</h2>
<pre>python predict.py</pre>
</div>

<div class="card">
<h2>📊 Model Details</h2>
<ul>
    <li>Input: 128 × 128 RGB images</li>
    <li>Architecture: CNN (Conv + Pool + FC)</li>
    <li>Output: Binary classification</li>
    <li>Loss: BCELoss</li>
</ul>
</div>

<div class="card">
<h2>⚠️ Disclaimer</h2>
<p>This project is for educational purposes only and not for medical diagnosis.</p>
</div>

<div class="card">
<h2>🚀 Future Improvements</h2>
<ul>
    <li>Improve accuracy with larger dataset</li>
    <li>Add authentication system</li>
    <li>Deploy on cloud</li>
    <li>Real-time webcam detection</li>
</ul>
</div>

</div>

<footer>
    © 2026 Varun Rao | AI Project Portfolio
</footer>

</body>
</html>