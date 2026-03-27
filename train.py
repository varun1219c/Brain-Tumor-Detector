import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from dataset import MRI
from model import CNN

device = torch.device("cpu")

dataset = MRI()
dataset.train_val_split()

train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(dataset, batch_size=32, shuffle=False)

model = CNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

EPOCHS = 50

for epoch in range(EPOCHS):
    dataset.mode = 'train'
    model.train()
    train_losses = []

    for D in train_loader:
        data = torch.tensor(D['image']).to(device)
        label = torch.tensor(D['label']).to(device)

        optimizer.zero_grad()
        output = model(data)

        loss = nn.BCELoss()(output.squeeze(), label)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    print(f"Epoch {epoch+1}, Loss: {np.mean(train_losses)}")

torch.save(model.state_dict(), "model.pth")
print("Model saved ✅")