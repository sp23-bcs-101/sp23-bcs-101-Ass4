# ======================================
# Part 4: Data Loading and Bottlenecks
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
# 1 Load Dataset (MNIST)
# ----------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)

# ----------------------------------
# 2 Define Simple Model for Testing
# ----------------------------------
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ----------------------------------
# 3 Function to Measure Data Loading Speed
# ----------------------------------
def train_with_workers(num_workers, max_batches=150):
    loader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=num_workers)
    model = SimpleNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print(f"\n🚀 Training with num_workers = {num_workers}")
    start_time = time.time()
    batch_times = []

    for i, (images, labels) in enumerate(loader):
        batch_start = time.time()
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        batch_end = time.time()
        batch_times.append(batch_end - batch_start)

        if i >= max_batches:
            break

    total_time = time.time() - start_time
    avg_batch_time = sum(batch_times) / len(batch_times)
    gpu_mem = torch.cuda.memory_allocated(device) / (1024**2) if torch.cuda.is_available() else 0

    print(f"num_workers={num_workers} | Avg Batch Time={avg_batch_time:.4f}s | Total={total_time:.2f}s | GPU Mem={gpu_mem:.2f}MB")
    return num_workers, avg_batch_time, total_time, gpu_mem

# ----------------------------------
# 4 Run Experiments for Different num_workers
# ----------------------------------
worker_values = [0, 2, 4, 8]
results = []

for w in worker_values:
    results.append(train_with_workers(w))

# ----------------------------------
# 5 Create Results Table
# ----------------------------------
df = pd.DataFrame(results, columns=["num_workers", "Avg Batch Time (s)", "Total Time (s)", "GPU Memory (MB)"])
print("\n Data Loading Performance:\n")
print(df)

# ----------------------------------
# 6 Visualization
# ----------------------------------
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(df["num_workers"], df["Avg Batch Time (s)"], marker='o', color='blue')
plt.title("num_workers vs Avg Batch Time")
plt.xlabel("num_workers")
plt.ylabel("Avg Batch Time (s)")
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(df["num_workers"], df["Total Time (s)"], marker='o', color='green')
plt.title("num_workers vs Total Training Time")
plt.xlabel("num_workers")
plt.ylabel("Total Time (s)")
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n Tip: You can monitor GPU activity live in Colab using:")
print("!nvidia-smi dmon -s pucm -d 1")
print("(Run in a separate Colab cell while training to view GPU utilization.)")
