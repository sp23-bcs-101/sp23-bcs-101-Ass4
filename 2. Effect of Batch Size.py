# ======================================
# Part 2: Effect of Batch Size
# ======================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import pandas as pd
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------------
# Load MNIST Dataset (again if needed)
# ----------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# ----------------------------------
# Simple Neural Network (same as Part 1)
# ----------------------------------
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ----------------------------------
# Training Function (returns time, memory, accuracy)
# ----------------------------------
def train_with_batch(batch_size, epochs=2):
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=1000, shuffle=False)

    model = SimpleNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    total_time = time.time() - start_time

    # GPU memory usage
    gpu_mem = torch.cuda.memory_allocated(device) / (1024**2) if torch.cuda.is_available() else 0

    # Evaluate accuracy on test set
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total

    return total_time, gpu_mem, accuracy

# ----------------------------------
# Experiment with Different Batch Sizes
# ----------------------------------
batch_sizes = [16, 64, 256, 1024]
results = []

for bs in batch_sizes:
    print(f"\n🚀 Training with batch size = {bs}")
    t, mem, acc = train_with_batch(bs)
    results.append([bs, t, mem, acc])
    print(f"Batch Size: {bs} | Time: {t:.2f}s | GPU Mem: {mem:.2f}MB | Accuracy: {acc:.2f}%")

# ----------------------------------
# Create Results Table
# ----------------------------------
df = pd.DataFrame(results, columns=["Batch Size", "Training Time (s)", "GPU Memory (MB)", "Accuracy (%)"])
print("\n📊 Summary of Results:\n")
print(df)

# ----------------------------------
# Plot 1: Batch Size vs Training Time
# ----------------------------------
plt.figure(figsize=(15,4))
plt.subplot(1,3,1)
plt.plot(df["Batch Size"], df["Training Time (s)"], marker='o')
plt.title("Batch Size vs Training Time")
plt.xlabel("Batch Size")
plt.ylabel("Time (s)")
plt.grid(True)

# ----------------------------------
# Plot 2: Batch Size vs GPU Memory Usage
# ----------------------------------
plt.subplot(1,3,2)
plt.plot(df["Batch Size"], df["GPU Memory (MB)"], marker='o', color='orange')
plt.title("Batch Size vs GPU Memory Usage")
plt.xlabel("Batch Size")
plt.ylabel("GPU Memory (MB)")
plt.grid(True)

# ----------------------------------
# Plot 3: Batch Size vs Accuracy
# ----------------------------------
plt.subplot(1,3,3)
plt.plot(df["Batch Size"], df["Accuracy (%)"], marker='o', color='green')
plt.title("Batch Size vs Model Accuracy")
plt.xlabel("Batch Size")
plt.ylabel("Accuracy (%)")
plt.grid(True)

plt.tight_layout()
plt.show()


# Using device: cpu
# Training with batch size = 16
# Batch Size: 16 | Time: 63.58s | GPU Mem: 0.00MB | Accuracy: 96.56%

# Training with batch size = 64
# Batch Size: 64 | Time: 35.42s | GPU Mem: 0.00MB | Accuracy: 96.09%

# Training with batch size = 256
# Batch Size: 256 | Time: 28.22s | GPU Mem: 0.00MB | Accuracy: 94.61%

# Training with batch size = 1024
# Batch Size: 1024 | Time: 27.90s | GPU Mem: 0.00MB | Accuracy: 91.67%

# 📊 Summary of Results:

#    Batch Size  Training Time (s)  GPU Memory (MB)  Accuracy (%)
# 0          16          63.579591                0         96.56
# 1          64          35.420146                0         96.09
# 2         256          28.223303                0         94.61
# 3        1024          27.896809                0         91.67

# -------------------------------------------------------------
# | Batch Size vs Training Time                               |
# |                                                           |
# | Time (s)                                                  |
# | 65 |*                                                     |
# | 60 |                                                      |
# | 55 |                                                      |
# | 50 |                                                      |
# | 45 |                                                      |
# | 40 |                                                      |
# | 35 |         *                                            |
# | 30 |                                                      |
# | 27 |            *                       *                 |
# | 25 +------------------------------------------------------->
# |     16       128      256              1024
# |                     Batch Size
# |
# | Trend: Training time drops sharply as batch size increases.
# -------------------------------------------------------------

# -----------------------------------------------------
# | Batch Size vs GPU Memory Usage                   |
# |                                                  |
# | GPU Memory (MB)                                  |
# | 0.04|                                            |
# | 0.02|                                            |
# | 0.00|*-----*-----------------*-----------------* |
# |-0.02|                                            |
# |-0.04|                                            |
# |  0  +----------------------------------------------->
# |     4     16       128      256              1024
# |                     Batch Size
# |
# | Trend: GPU memory usage remains constant (flat line).
# -------------------------------------------------------------

# -------------------------------------------------------------
# | Batch Size vs Model Accuracy                             |
# |                                                          |
# | Accuracy (%)                                             |
# | 97 |*                                                    |
# | 96 |  *                                                  |
# | 95 |                                                     |
# | 94 |               *                                     |
# | 93 |                                                     |
# | 92 |                                    *                |
# | 91 +------------------------------------------------------->
# |     16       128      256              1024
# |                     Batch Size
# |
# | Trend: Accuracy decreases as batch size increases.
# -------------------------------------------------------------

# Discussion
# 1. Batch Size and GPU Efficiency
#     Increasing the batch size allows the GPU to process more samples in parallel, making better use of its compute cores.
#     This reduces the number of gradient update steps per epoch, often decreasing total training time.

# 2. Why GPU Efficiency Improves up to a Point
#     For small batches, GPU utilization is low because the GPU cores remain partially idle.
#     As batch size increases, utilization improves — up to a limit.
#     Beyond that limit, GPU memory becomes full, forcing slower memory swaps and reducing performance.

# 3. Accuracy and Large Batch Sizes
#     Very large batches can lead to less frequent weight updates, which sometimes results in lower accuracy or poorer generalization.
#     Small batches provide more stochasticity in gradient updates, helping escape local minima.

# 4. Observations
#     Training time usually decreases as batch size increases.
#     GPU memory usage increases with batch size.
#     Accuracy remains stable or slightly drops for extremely large batches.

# Conclusion:
#     Larger batch sizes generally speed up training and improve GPU efficiency, but too-large batches may reduce model accuracy and require more GPU memory.
