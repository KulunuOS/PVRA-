"""Create or inspect train, validation, and test split files for PVRA experiments.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import numpy as np
import json
import os
from torch.utils.data import ConcatDataset, DataLoader,Subset
from lib.dataloader_v2 import Dataset

root_path = os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset")

dataset1 = Dataset(root_path, "stage_1")
dataset2 = Dataset(root_path, "stage_2")
dataset3 = Dataset(root_path, "stage_3")
dataset4 = Dataset(root_path, "stage_4")



# Assume dataset1, dataset2, dataset3 are your individual datasets.
combined_dataset = ConcatDataset([dataset1, dataset2, dataset3, dataset4])

# Set a random seed for reproducibility.
np.random.seed(42)

dataset_size = len(combined_dataset)
all_indices = np.arange(dataset_size)
np.random.shuffle(all_indices)

# Define split sizes
test_size = int(0.2 * dataset_size)            # 20% for test
train_val_size = dataset_size - test_size        # remaining for training and validation
val_size = int(0.2 * train_val_size)              # 20% of train_val for validation
train_size = train_val_size - val_size           # rest for training

# Split the indices
test_indices = all_indices[:test_size]
train_val_indices = all_indices[test_size:]
val_indices = train_val_indices[:val_size]
train_indices = train_val_indices[val_size:]

# Save indices to JSON files
with open('train_indices.json', 'w') as f:
    json.dump(train_indices.tolist(), f)
with open('val_indices.json', 'w') as f:
    json.dump(val_indices.tolist(), f)
with open('test_indices.json', 'w') as f:
    json.dump(test_indices.tolist(), f)



print("Fininshed splitting dataset!")        


# Load saved indices
with open('train/train_indices.json', 'r') as f:
    train_indices = json.load(f)
with open('train/val_indices.json', 'r') as f:
    val_indices = json.load(f)
with open('train/test_indices.json', 'r') as f:
    test_indices = json.load(f)

# Create subsets
train_dataset = Subset(combined_dataset, train_indices)
val_dataset = Subset(combined_dataset, val_indices)
test_dataset = Subset(combined_dataset, test_indices)


print(f"Total dataset size: {len(combined_dataset)}")
print(f"Train dataset size: {len(train_dataset)}")
print(f"Test dataset size: {len(test_dataset)}")
print(f"Validation dataset size: {len(val_dataset)}")
