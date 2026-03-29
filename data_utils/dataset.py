"""
PyTorch Dataset for Pathological Gait Classification.
Supports leave-one-subject-out cross-validation.
"""

import torch
from torch.utils.data import Dataset
import numpy as np


class GaitDataset(Dataset):
    """
    PyTorch Dataset wrapping preprocessed gait data.
    
    Args:
        data: np.array of shape (N, C, T, V) = (N, 3, 50, 25)
        labels: np.array of shape (N,)
        subjects: np.array of shape (N,) - subject IDs
        transform: optional data augmentation transforms
    """
    
    def __init__(self, data, labels, subjects=None, transform=None):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
        self.subjects = subjects
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        
        if self.transform:
            x = self.transform(x)
        
        return x, y


def get_loso_splits(data, labels, subjects, test_subject):
    """
    Leave-One-Subject-Out cross-validation split.
    
    Args:
        data: np.array (N, C, T, V)
        labels: np.array (N,)
        subjects: np.array (N,)
        test_subject: int, subject ID to use as test set
    
    Returns:
        train_dataset, test_dataset
    """
    test_mask = subjects == test_subject
    train_mask = ~test_mask
    
    train_dataset = GaitDataset(
        data[train_mask], 
        labels[train_mask], 
        subjects[train_mask]
    )
    test_dataset = GaitDataset(
        data[test_mask], 
        labels[test_mask], 
        subjects[test_mask]
    )
    
    return train_dataset, test_dataset
