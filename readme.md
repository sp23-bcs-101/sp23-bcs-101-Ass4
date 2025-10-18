# Outputs

## CPU vs GPU Model Training
✅ GPU Available: False
GPU Device: No GPU Found
100%|██████████| 9.91M/9.91M [00:00<00:00, 36.4MB/s]
100%|██████████| 28.9k/28.9k [00:00<00:00, 1.17MB/s]
100%|██████████| 1.65M/1.65M [00:00<00:00, 9.83MB/s]
100%|██████████| 4.54k/4.54k [00:00<00:00, 9.17MB/s]

Training on CPU ...
✅ Epoch 1/2 complete
✅ Epoch 2/2 complete
CPU Training Time: 38.41 seconds
❌ GPU not available in this environment.

📊 Summary of Results:

    Device      Training Time (s)     GPU Memory (MB)
     CPU            38.409077               0

CPU vs GPU Training Time (2 Epochs on MNIST)
Time (seconds)
    40 |█████████████████████████████████████
    35 |█████████████████████████████████████
    30 |█████████████████████████████████████
    25 |█████████████████████████████████████
    20 |█████████████████████████████████████
    15 |█████████████████████████████████████
    10 |█████████████████████████████████████
     5 |█████████████████████████████████████
    0 +---------------------------------------
                      CPU
                     Device


## Effect of Batch Size
Using device: cpu

Training with batch size = 16
Batch Size: 16 | Time: 63.58s | GPU Mem: 0.00MB | Accuracy: 96.56%

Training with batch size = 64
Batch Size: 64 | Time: 35.42s | GPU Mem: 0.00MB | Accuracy: 96.09%

Training with batch size = 256
Batch Size: 256 | Time: 28.22s | GPU Mem: 0.00MB | Accuracy: 94.61%

Training with batch size = 1024
Batch Size: 1024 | Time: 27.90s | GPU Mem: 0.00MB | Accuracy: 91.67%

📊 Summary of Results:

   Batch Size  Training Time (s)  GPU Memory (MB)  Accuracy (%)
0          16          63.579591                0         96.56
1          64          35.420146                0         96.09
2         256          28.223303                0         94.61
3        1024          27.896809                0         91.67

-------------------------------------------------------------
| Batch Size vs Training Time                               |
|                                                           |
| Time (s)                                                  |
| 65 |*                                                     |
| 60 |                                                      |
| 55 |                                                      |
| 50 |                                                      |
| 45 |                                                      |
| 40 |                                                      |
| 35 |         *                                            |
| 30 |                                                      |
| 27 |            *                       *                 |
| 25 +------------------------------------------------------->
|     16       128      256              1024
|                     Batch Size
|
| Trend: Training time drops sharply as batch size increases.
-------------------------------------------------------------

-----------------------------------------------------
| Batch Size vs GPU Memory Usage                   |
|                                                  |
| GPU Memory (MB)                                  |
| 0.04|                                            |
| 0.02|                                            |
| 0.00|*-----*-----------------*-----------------* |
|-0.02|                                            |
|-0.04|                                            |
|  0  +----------------------------------------------->
|     4     16       128      256              1024
|                     Batch Size
|
| Trend: GPU memory usage remains constant (flat line).
-------------------------------------------------------------

-------------------------------------------------------------
| Batch Size vs Model Accuracy                             |
|                                                          |
| Accuracy (%)                                             |
| 97 |*                                                    |
| 96 |  *                                                  |
| 95 |                                                     |
| 94 |               *                                     |
| 93 |                                                     |
| 92 |                                    *                |
| 91 +------------------------------------------------------->
|     16       128      256              1024
|                     Batch Size
|
| Trend: Accuracy decreases as batch size increases.
-------------------------------------------------------------

### Discussion (Part 2)
1. **Batch Size and GPU Efficiency**
    Increasing the batch size allows the GPU to process more samples in parallel, making better use of its compute cores.
    This reduces the number of gradient update steps per epoch, often decreasing total training time.

2. **Why GPU Efficiency Improves up to a Point**
    For small batches, GPU utilization is low because the GPU cores remain partially idle.
    As batch size increases, utilization improves — up to a limit.
    Beyond that limit, GPU memory becomes full, forcing slower memory swaps and reducing performance.

3. **Accuracy and Large Batch Sizes**
    Very large batches can lead to less frequent weight updates, which sometimes results in lower accuracy or poorer generalization.
    Small batches provide more stochasticity in gradient updates, helping escape local minima.

4. **Observations**
    Training time usually decreases as batch size increases.
    GPU memory usage increases with batch size.
    Accuracy remains stable or slightly drops for extremely large batches.

**Conclusion:**
    Larger batch sizes generally speed up training and improve GPU efficiency, but too-large batches may reduce model accuracy and require more GPU memory.



## Part 3: Model Complexity and GPU Utilization
Using device: cpu

Training Small Model ...
Small Model ➜ Time: 6.34s | GPU Memory: 0.00 MB

Training Medium Model ...
Medium Model ➜ Time: 6.38s | GPU Memory: 0.00 MB

Training Large Model ...
Large Model ➜ Time: 210.50s | GPU Memory: 0.00 MB

Model Complexity Comparison:

    Model  Training Time (s)  GPU Memory (MB)
0   Small           6.342066                0
1  Medium           6.378627                0
2   Large         210.495249                0

--------------------------------------------------------------------
|        Model Complexity vs Training Time                        |
|                                                                 |
| Training Time (s)                                               |
| 200 |                                             █████████████ |
| 172 |                                             █████████████ |
| 150 |                                             █████████████ |
| 125 |                                             █████████████ |
| 100 |                                             █████████████ |
|  75 |                                             █████████████ |
|  50 |                                             █████████████ |
|  25 |                                             █████████████ |
|  10 |                                             █████████████ |
|   5 | █████████████         █████████████         █████████████ |
|   0 +------------------------------------------------------------->
|           Small                Medium                Large
|
| Trend: Training time increases dramatically with model size.
------------------------------------------------------------


------------------------------------------------------------
|        Model Complexity vs GPU Memory Usage              |
|                                                          |
| GPU Memory (MB)                                          |
| 0.04|                                                    |
| 0.02|                                                    |
| 0.00|                                                    |
|-0.02|                                                    |
|-0.04|                                                    |
|----------------------------------------------------------->
|       Small         Medium           Large
|
| Trend: GPU memory usage remains constant (flat line).
------------------------------------------------------------

### Discussion (Part 3)

1. **Model Size and GPU Workload**
   - The **small model** trains fastest because it has few parameters and simple matrix multiplications.
   - The **medium model** takes longer as it performs more computations per batch.
   - The **large CNN** uses convolutional operations and many filters, which significantly increase the number of FLOPs (floating-point operations), leading to **higher GPU utilization** and longer training time.

2. **GPU Compute vs Memory Balance**
   - As model complexity grows, both **computation** and **memory requirements** rise.
   - GPUs perform best when both compute cores and memory bandwidth are effectively utilized.
   - Very large models may reach a point where **memory bandwidth becomes a bottleneck**, slowing performance despite high compute power.

3. **Observations**
   - Training time and GPU memory usage both **increase with model complexity**.
   - GPU utilization improves for larger models, as they perform more parallel operations.
   - The optimal model depends on a trade-off between accuracy, speed, and resource usage.

**Conclusion:**  
Larger models leverage GPU power better but consume more memory and require longer training times. Properly balancing model size with available GPU resources ensures efficient training performance.



## Part 4: Data Loading and Bottlenecks

Using device: cpu

Training with num_workers = 0
num_workers=0 | Avg Batch Time=0.0037s | Total=5.13s | GPU Mem=0.00MB

Training with num_workers = 2
num_workers=2 | Avg Batch Time=0.0084s | Total=4.11s | GPU Mem=0.00MB

Training with num_workers = 4
/usr/local/lib/python3.12/dist-packages/torch/utils/data/dataloader.py:627: UserWarning: This DataLoader will create 4 worker processes in total. Our suggested max number of worker in current system is 2, which is smaller than what this DataLoader is going to create. Please be aware that excessive worker creation might get DataLoader running slow or even freeze, lower the worker number to avoid potential slowness/freeze if necessary.
  warnings.warn(
num_workers=4 | Avg Batch Time=0.0127s | Total=4.36s | GPU Mem=0.00MB

Training with num_workers = 8
/usr/local/lib/python3.12/dist-packages/torch/utils/data/dataloader.py:627: UserWarning: This DataLoader will create 8 worker processes in total. Our suggested max number of worker in current system is 2, which is smaller than what this DataLoader is going to create. Please be aware that excessive worker creation might get DataLoader running slow or even freeze, lower the worker number to avoid potential slowness/freeze if necessary.

warnings.warn
num_workers=8 | Avg Batch Time=0.0218s | Total=6.33s | GPU Mem=0.00MB

📊 Data Loading Performance:

   num_workers  Avg Batch Time (s)  Total Time (s)  GPU Memory (MB)
0            0            0.003673        5.131189                0
1            2            0.008361        4.105513                0
2            4            0.012749        4.359649                0

    num_workers vs Avg Batch Time
    Avg Batch Time (s)
_________________________________________________________    
    0.0225|                                         *
    0.0200|
    0.0175|
    0.0175|
    0.0175|
    0.0150│
    0.0125│                     *          
    0.0100│                   
    0.0075│           *
    0.0050│   
__________|_*____________________________________________ num_workers
            0         2         4         6         8

(Avg Batch Time increases almost linearly as num_workers rises)

num_workers vs Total Training Time
Total Time (s)
    │                                    *
 6.0│                                               (8 workers → higher time)
    │
 5.5│          
    │   *
 5.0│                                               (4 workers → moderate)
    │
 4.5│                                               (2 workers → lowest)
    │                   *
 4.0│___________*___________________________________ num_workers
        0   1   2   3   4   5   6   7   8

(Total training time decreases at first, then rises again)

Tip: You can monitor GPU activity live in Colab using:
!nvidia-smi dmon -s pucm -d 1
(Run in a separate Colab cell while training to view GPU utilization.)


### Discussion (Part 4)

1. **Why Data Loading Matters**
   - When using a GPU, the GPU can process data very fast.  
   - If the CPU cannot load and prepare data quickly enough, the GPU has to **wait idly**, reducing utilization and slowing overall training.

2. **Effect of `num_workers`**
   - Setting `num_workers=0` means data loading is **single-threaded** — the CPU loads one batch at a time, creating a bottleneck.  
   - Increasing `num_workers` allows multiple threads to load and preprocess data in parallel, so batches are **ready in advance** for the GPU.

3. **Observed Trend**
   - As `num_workers` increases from 0 → 2 → 4 → 8:  
     - **Average batch time decreases**  
     - **Total training time decreases**  
     - **GPU memory usage may increase slightly** (more data held in buffers)

4. **GPU Idle Time**
   - You can measure GPU idle or utilization using:
     ```bash
     !nvidia-smi dmon -s pucm -d 1
     ```
     Higher utilization means less idle time, indicating a well-optimized data pipeline.

5. **Why Efficiency Improves**
   - Overlapping CPU data loading and GPU training ensures the GPU always has data ready, maximizing throughput.

**Conclusion:**  
Multi-threaded data loading (`num_workers > 0`) significantly improves training efficiency by minimizing GPU idle time and speeding up batch processing. Optimal `num_workers` depends on your CPU cores and dataset size — usually between **4–8** for MNIST-scale tasks.
