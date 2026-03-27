import torch
import cv2
import numpy as np
from model import CNN

model = CNN()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

def predict_image(path):
    
    img = cv2.imread(path)
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = np.transpose(img, (2,0,1))
    
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
    
    pred = model(img)
    
    if pred.item() > 0.5:
        return "Tumor"
    else:
        return "Healthy"

print(predict_image("test.jpg"))