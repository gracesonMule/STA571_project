import torch
import torch.nn as nn
from torchvision import transforms
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import numpy as np
import pandas as pd
from livelossplot import PlotLosses
import copy
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    precision_score,
)
import os
import random


def set_seed(seed: int = 412) -> None:
    """Function to set random seed for PyTorch
    
    Parameters: 
        seed: int, random seed to use for model training

    Returns:
        None
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Required for deterministic CUBLAS (CUDA >= 10.2) when using
    # torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # cuDNN: stop it from picking different (faster) algorithms each run
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Force deterministic kernels everywhere; will raise if an op
    # has no deterministic implementation
    torch.use_deterministic_algorithms(True)

    