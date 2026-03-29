"""
Graph Convolution Layers for ST-GCN.

Implements:
- SpatialGraphConv: Graph convolution in the spatial domain
- TemporalConv: 1D convolution along the temporal axis
- STGCNBlock: Combined spatial-temporal graph convolution block
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SpatialGraphConv(nn.Module):
    """Graph convolution with learnable edge importance."""
    
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        
        self.num_partitions = A.shape[0]
        self.register_buffer('A', torch.FloatTensor(A))
        
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(self.num_partitions)
        ])
        
        self.edge_importance = nn.ParameterList([
            nn.Parameter(torch.ones_like(self.A[i]))
            for i in range(self.num_partitions)
        ])
        
        self.PA = nn.Parameter(torch.zeros_like(self.A[0]))
        nn.init.uniform_(self.PA, -0.01, 0.01)
        
        self.bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        N, C, T, V = x.shape
        out = 0
        for i in range(self.num_partitions):
            A_i = self.A[i] * self.edge_importance[i]
            if i == 0:
                A_i = A_i + self.PA
            x_r = x.reshape(N * C * T, V)
            support = torch.matmul(x_r, A_i).reshape(N, C, T, V)
            out = out + self.convs[i](support)
        return self.bn(out)


class TemporalConv(nn.Module):
    """
    Temporal Convolution Layer.
    
    1D convolution along the time axis with optional stride for downsampling.
    
    Args:
        in_channels: number of input channels
        out_channels: number of output channels
        kernel_size: temporal conv kernel size (default: 9)
        stride: temporal stride (default: 1)
        dropout: dropout rate
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1, dropout=0.0):
        super().__init__()
        
        padding = (kernel_size - 1) // 2
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 
                      kernel_size=(kernel_size, 1),
                      stride=(stride, 1),
                      padding=(padding, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class STGCNBlock(nn.Module):
    """Spatial-temporal graph conv block with residual."""
    
    def __init__(self, in_channels, out_channels, A, stride=1, dropout=0.25):
        super().__init__()
        
        self.spatial = SpatialGraphConv(in_channels, out_channels, A)
        self.temporal = TemporalConv(out_channels, out_channels, 
                                     kernel_size=9, stride=stride, 
                                     dropout=dropout)
        
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                          stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        res = self.residual(x)
        out = self.relu(self.spatial(x))
        out = self.temporal(out) + res
        return self.relu(out)
