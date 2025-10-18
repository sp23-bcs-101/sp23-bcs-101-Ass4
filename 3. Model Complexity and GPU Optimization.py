# ======================================
# Part 3: Model Complexity and GPU Utilization
# ======================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import pandas as pd
import matplotlib.pyplot as plt

# Check GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------------
# Load Dataset (MNIST)
# ----------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)

# ----------------------------------
# 1 Define Three Models of Increasing Complexity
# ----------------------------------

# --- Small Model (1–2 layers) ---
class SmallNN(nn.Module):
    def __init__(self):
        super(SmallNN, self).__init__()
        self.fc1 = nn.Linear(28*28, 64)
        self.fc2 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# --- Medium Model (3–5 layers) ---
class MediumNN(nn.Module):
    def __init__(self):
        super(MediumNN, self).__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x


# --- Large Model (CNN with multiple conv layers) ---
class LargeCNN(nn.Module):
    def __init__(self):
        super(LargeCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.conv3 = nn.Conv2d(64, 128, 3, 1)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(128 * 22 * 22, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ----------------------------------
# 2 Train Each Model and Measure Performance
# ----------------------------------
models = {
    "Small": SmallNN(),
    "Medium": MediumNN(),
    "Large": LargeCNN()
}

results = []
epochs = 2

for name, model in models.items():
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print(f"\n🚀 Training {name} Model ...")
    start_time = time.time()
    for epoch in range(epochs):
        for i, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            # Limit batches for faster comparison
            if i > 100:
                break
    total_time = time.time() - start_time

    # Measure GPU memory
    gpu_mem = torch.cuda.memory_allocated(device) / (1024**2) if torch.cuda.is_available() else 0

    results.append([name, total_time, gpu_mem])
    print(f"{name} Model ➜ Time: {total_time:.2f}s | GPU Memory: {gpu_mem:.2f} MB")

# ----------------------------------
# 3 Display Results Table
# ----------------------------------
df = pd.DataFrame(results, columns=["Model", "Training Time (s)", "GPU Memory (MB)"])
print("\n Model Complexity Comparison:\n")
print(df)

# ----------------------------------
# 4 Visualization
# ----------------------------------
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.bar(df["Model"], df["Training Time (s)"], color='skyblue')
plt.title("Model Complexity vs Training Time")
plt.ylabel("Training Time (s)")

plt.subplot(1,2,2)
plt.bar(df["Model"], df["GPU Memory (MB)"], color='orange')
plt.title("Model Complexity vs GPU Memory Usage")
plt.ylabel("GPU Memory (MB)")
plt.tight_layout()
plt.show()
