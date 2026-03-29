"""
Spatial-Temporal Graph Convolutional Network (ST-GCN) for Pathological Gait Classification.

Architecture:
- Input: (batch, 3, 50, 25) - 3 coords, 50 frames, 25 joints
- 9 ST-GCN blocks with increasing channel depth
- Global average pooling → FC → 6 classes (normal + 5 pathological gaits)

Reference: Yan et al., "Spatial Temporal Graph Convolutional Networks for 
Skeleton-Based Action Recognition", AAAI 2018
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.graph_conv import STGCNBlock
from data_utils.skeleton_graph import KinectGraph, NUM_CLASSES


class STGCN(nn.Module):
    """
    ST-GCN model for pathological gait classification.
    
    Args:
        in_channels: number of input channels (3 for x,y,z)
        num_classes: number of output classes (6: normal + 5 pathological)
        graph_strategy: spatial partitioning strategy ('spatial', 'distance', 'uniform')
        dropout: dropout rate for ST-GCN blocks
    """
    
    def __init__(self, in_channels=3, num_classes=NUM_CLASSES, 
                 graph_strategy='spatial', dropout=0.25):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Build skeleton graph
        graph = KinectGraph(strategy=graph_strategy)
        A = graph.A  # (num_partitions, V, V)
        
        # Input batch normalization
        self.input_bn = nn.BatchNorm1d(in_channels * 25)
        
        # ST-GCN blocks
        # Architecture: progressively increase channels, with temporal downsampling
        self.layers = nn.ModuleList([
            STGCNBlock(in_channels, 64, A, stride=1, dropout=dropout),   # Block 1
            STGCNBlock(64, 64, A, stride=1, dropout=dropout),             # Block 2
            STGCNBlock(64, 64, A, stride=1, dropout=dropout),             # Block 3
            STGCNBlock(64, 128, A, stride=2, dropout=dropout),            # Block 4 (downsample)
            STGCNBlock(128, 128, A, stride=1, dropout=dropout),           # Block 5
            STGCNBlock(128, 128, A, stride=1, dropout=dropout),           # Block 6
            STGCNBlock(128, 256, A, stride=2, dropout=dropout),           # Block 7 (downsample)
            STGCNBlock(256, 256, A, stride=1, dropout=dropout),           # Block 8
            STGCNBlock(256, 256, A, stride=1, dropout=dropout),           # Block 9
        ])
        
        # Classification head
        self.fc = nn.Linear(256, num_classes)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: input tensor of shape (N, C, T, V) = (batch, 3, 50, 25)
        
        Returns:
            logits: (N, num_classes)
        """
        N, C, T, V = x.shape
        
        # Input normalization
        x = x.permute(0, 1, 3, 2).contiguous()  # (N, C, V, T)
        x = x.view(N, C * V, T)
        x = self.input_bn(x)
        x = x.view(N, C, V, T)
        x = x.permute(0, 1, 3, 2).contiguous()  # (N, C, T, V)
        
        # ST-GCN blocks
        for layer in self.layers:
            x = layer(x)
        
        # Global average pooling over time and joints
        # x shape after blocks: (N, 256, T', V) where T' = 50 / (2*2) ≈ 13
        x = F.avg_pool2d(x, x.size()[2:])  # (N, 256, 1, 1)
        x = x.view(N, -1)  # (N, 256)
        
        # Classification
        logits = self.fc(x)
        
        return logits
    
    def predict(self, x):
        """
        Predict class probabilities.
        
        Args:
            x: input tensor of shape (N, C, T, V)
        
        Returns:
            probabilities: (N, num_classes) softmax probabilities
            predicted_class: (N,) predicted class indices
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)
        return probs, pred


class STGCNLight(nn.Module):
    """
    Lightweight ST-GCN for smaller datasets.
    Fewer blocks and channels to reduce overfitting.
    
    Args:
        in_channels: number of input channels (3 for x,y,z)
        num_classes: number of output classes
        graph_strategy: spatial partitioning strategy
        dropout: dropout rate
    """
    
    def __init__(self, in_channels=3, num_classes=NUM_CLASSES,
                 graph_strategy='spatial', dropout=0.3):
        super().__init__()
        
        graph = KinectGraph(strategy=graph_strategy)
        A = graph.A
        
        self.input_bn = nn.BatchNorm1d(in_channels * 25)
        
        # Lighter architecture: 6 blocks
        self.layers = nn.ModuleList([
            STGCNBlock(in_channels, 32, A, stride=1, dropout=dropout),
            STGCNBlock(32, 32, A, stride=1, dropout=dropout),
            STGCNBlock(32, 64, A, stride=2, dropout=dropout),
            STGCNBlock(64, 64, A, stride=1, dropout=dropout),
            STGCNBlock(64, 128, A, stride=2, dropout=dropout),
            STGCNBlock(128, 128, A, stride=1, dropout=dropout),
        ])
        
        self.fc = nn.Linear(128, num_classes)
    
    def forward(self, x):
        N, C, T, V = x.shape
        
        x = x.permute(0, 1, 3, 2).contiguous()
        x = x.view(N, C * V, T)
        x = self.input_bn(x)
        x = x.view(N, C, V, T)
        x = x.permute(0, 1, 3, 2).contiguous()
        
        for layer in self.layers:
            x = layer(x)
        
        x = F.avg_pool2d(x, x.size()[2:])
        x = x.view(N, -1)
        logits = self.fc(x)
        
        return logits
    
    def predict(self, x):
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)
        return probs, pred


if __name__ == '__main__':
    # Quick test
    print("Testing STGCN...")
    model = STGCN(in_channels=3, num_classes=6)
    x = torch.randn(2, 3, 50, 25)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\nTesting STGCNLight...")
    model_light = STGCNLight(in_channels=3, num_classes=6)
    out_light = model_light(x)
    print(f"Output shape: {out_light.shape}")
    print(f"Parameters: {sum(p.numel() for p in model_light.parameters()):,}")
