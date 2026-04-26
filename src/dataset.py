"""
dataset.py — Global constants and MNIST data loading.
"""

import os
import random

import numpy as np
import torch
from torchvision import datasets, transforms

# ── Global constants ──────────────────────────────────────────────────────────
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "./data"
OUTPUT_DIR = "./results"

NUM_CLASSES = 10          # MNIST digits 0-9
N_TRIALS_BO = 1          # total Bayesian-optimisation trials
EPOCHS_PER_TRIAL = 10     # epochs used during each BO trial

TRAIN_SUBSET = 40_000
VAL_SUBSET = 3_500

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Reproducibility ───────────────────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True


def load_mnist():
    """Download MNIST and pin the working subsets to DEVICE memory."""
    print(f"Використовується пристрій: {DEVICE}")
    transform = transforms.ToTensor()
    train_raw = datasets.MNIST(DATA_DIR, train=True,  download=True, transform=transform)
    val_raw   = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)

    print("Завантаження датасету в GPU пам'ять...")
    train_data   = torch.stack([train_raw[i][0] for i in range(TRAIN_SUBSET)]).to(DEVICE)
    train_labels = torch.tensor([train_raw[i][1] for i in range(TRAIN_SUBSET)]).to(DEVICE)
    val_data     = torch.stack([val_raw[i][0]   for i in range(VAL_SUBSET)]).to(DEVICE)
    val_labels   = torch.tensor([val_raw[i][1]  for i in range(VAL_SUBSET)]).to(DEVICE)

    print(f"  Train: {train_data.shape}, labels: {train_labels.shape}")
    print(f"  Val:   {val_data.shape}, labels: {val_labels.shape}")
    if DEVICE.type == "cuda":
        print(f"  GPU пам'ять: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    return train_data, train_labels, val_data, val_labels
