# ======================================
# Part 1: CPU vs GPU Model Training
# ======================================

# Import required libraries
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import pandas as pd
import matplotlib.pyplot as plt

# Check GPU availability
device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_cpu = torch.device("cpu")

print("✅ GPU Available:", torch.cuda.is_available())
print("GPU Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU Found")

# ----------------------------------
# 1️⃣ Load Dataset (MNIST)
# ----------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)

# ----------------------------------
# 2  Define Simple Neural Network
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
# 3  Training Function
# ----------------------------------
def train_model(device, epochs=2):
    model = SimpleNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    start_time = time.time()

    for epoch in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"✅ Epoch {epoch+1}/{epochs} complete")

    total_time = time.time() - start_time
    gpu_mem = torch.cuda.memory_allocated(device) / (1024**2) if device.type == 'cuda' else 0
    return total_time, gpu_mem

# ----------------------------------
# 4 Train on CPU and GPU
# ----------------------------------
print("\n🚀 Training on CPU ...")
cpu_time, _ = train_model(device_cpu, epochs=2)
print(f"CPU Training Time: {cpu_time:.2f} seconds")

if torch.cuda.is_available():
    print("\n⚡ Training on GPU ...")
    gpu_time, gpu_mem = train_model(device_gpu, epochs=2)
    print(f"GPU Training Time: {gpu_time:.2f} seconds")
    print(f"GPU Memory Used: {gpu_mem:.2f} MB")

    speedup = cpu_time / gpu_time
    print(f"\n🔥 Speedup = {speedup:.2f}x faster on GPU")
else:
    print("❌ GPU not available in this environment.")
    gpu_time, gpu_mem, speedup = None, None, None

# ----------------------------------
# 5 Summary Table + Plot
# ----------------------------------
if torch.cuda.is_available():
    df = pd.DataFrame({
        "Device": ["CPU", "GPU"],
        "Training Time (s)": [cpu_time, gpu_time],
        "GPU Memory (MB)": [0, gpu_mem]
    })
else:
    df = pd.DataFrame({
        "Device": ["CPU"],
        "Training Time (s)": [cpu_time],
        "GPU Memory (MB)": [0]
    })

print("\n📊 Summary of Results:\n")
print(df)

# --- Plot CPU vs GPU Training Time ---
plt.figure(figsize=(6,4))
plt.bar(df["Device"], df["Training Time (s)"], color=['orange','green'])
plt.title("CPU vs GPU Training Time (2 Epochs on MNIST)")
plt.ylabel("Time (seconds)")
plt.xlabel("Device")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()


# ✅ GPU Available: False
# GPU Device: No GPU Found
# 100%|██████████| 9.91M/9.91M [00:00<00:00, 36.4MB/s]
# 100%|██████████| 28.9k/28.9k [00:00<00:00, 1.17MB/s]
# 100%|██████████| 1.65M/1.65M [00:00<00:00, 9.83MB/s]
# 100%|██████████| 4.54k/4.54k [00:00<00:00, 9.17MB/s]

# Training on CPU ...
# ✅ Epoch 1/2 complete
# ✅ Epoch 2/2 complete
# CPU Training Time: 38.41 seconds
# ❌ GPU not available in this environment.

# 📊 Summary of Results:

#     Device      Training Time (s)     GPU Memory (MB)
#      CPU            38.409077               0

# CPU vs GPU Training Time (2 Epochs on MNIST)
# Time (seconds)
#     40 |█████████████████████████████████████
#     35 |█████████████████████████████████████
#     30 |█████████████████████████████████████
#     25 |█████████████████████████████████████
#     20 |█████████████████████████████████████
#     15 |█████████████████████████████████████
#     10 |█████████████████████████████████████
#      5 |█████████████████████████████████████
#     0 +---------------------------------------
#                       CPU
#                      Device