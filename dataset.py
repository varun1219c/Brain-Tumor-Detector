import glob
import cv2
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

class MRI(Dataset):
    def __init__(self):
        self.mode = 'train'

        tumor = []
        healthy = []

        # Load tumor images
        files = glob.glob("./data/brain_tumor_dataset/yes/*")
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                img = cv2.resize(img, (128,128))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img / 255.0
                img = np.transpose(img, (2,0,1))
                tumor.append(img)

        # Load healthy images
        files = glob.glob("./data/brain_tumor_dataset/no/*")
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                img = cv2.resize(img, (128,128))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img / 255.0
                img = np.transpose(img, (2,0,1))
                healthy.append(img)

        # Convert to numpy
        tumor = np.array(tumor, dtype=np.float32)
        healthy = np.array(healthy, dtype=np.float32)

        # Labels
        tumor_label = np.ones(len(tumor), dtype=np.float32)
        healthy_label = np.zeros(len(healthy), dtype=np.float32)

        # Combine
        self.images = np.concatenate((tumor, healthy), axis=0)
        self.labels = np.concatenate((tumor_label, healthy_label), axis=0)

    def train_val_split(self):
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            self.images, self.labels, test_size=0.2, random_state=42
        )

    def __len__(self):
        if self.mode == 'train':
            return len(self.X_train)
        return len(self.X_val)

    def __getitem__(self, idx):
        if self.mode == 'train':
            return {
                'image': self.X_train[idx],
                'label': self.y_train[idx]
            }
        return {
            'image': self.X_val[idx],
            'label': self.y_val[idx]
        }