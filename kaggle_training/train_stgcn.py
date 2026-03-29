"""
ST-GCN Pathological Gait Classification - Kaggle Training Script
================================================================
This is a SELF-CONTAINED script. All model and data code is inlined
so it runs directly in a Kaggle notebook without external imports.

Upload the Pathological_Gaits dataset to Kaggle, paste this code
into a notebook cell, and run.
"""

import os
import re
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, classification_report

# ╔══════════════════════════════════════════════════════════════╗
# ║                    CONFIGURATION                            ║
# ╚══════════════════════════════════════════════════════════════╝

CONFIG = {
    'data_dir': '/kaggle/input/datasets/tamilarasu555/pathological-gait/Pathological_Gaits',
    'output_dir': '/kaggle/working',
    'model_type': 'stgcn',       # 'stgcn' or 'stgcn_light'
    'use_all_sensors': True,      # Use all 6 sensor CSVs as separate samples
    'batch_size': 64,
    'epochs': 150,
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'dropout': 0.25,
    'patience': 30,               # Early stopping patience
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

# ╔══════════════════════════════════════════════════════════════╗
# ║              SKELETON GRAPH DEFINITION                      ║
# ╚══════════════════════════════════════════════════════════════╝

JOINT_NAMES = [
    'SpineBase', 'SpineMid', 'Neck', 'Head',
    'ShoulderLeft', 'ElbowLeft', 'WristLeft', 'HandLeft',
    'ShoulderRight', 'ElbowRight', 'WristRight', 'HandRight',
    'HipLeft', 'KneeLeft', 'AnkleLeft', 'FootLeft',
    'HipRight', 'KneeRight', 'AnkleRight', 'FootRight',
    'SpineShoulder', 'HandTipLeft', 'ThumbLeft', 'HandTipRight', 'ThumbRight',
]

GAIT_TYPES = ['antalgic', 'lurch', 'normal', 'stiff_legged', 'steppage', 'trendelenburg']
NUM_CLASSES = 6
NUM_JOINTS = 25
NUM_FRAMES = 50

BONE_CONNECTIONS = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (7, 22),
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (11, 24),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]


class KinectGraph:
    """Spatial graph for Kinect v2 skeleton with partitioning strategy."""
    
    def __init__(self, strategy='spatial'):
        self.num_nodes = NUM_JOINTS
        self.edges = BONE_CONNECTIONS
        self.center = 0
        self.strategy = strategy
        self.A = self._get_adjacency_matrix()
    
    def _get_hop_distance(self):
        hop_dist = np.full((self.num_nodes, self.num_nodes), np.inf)
        adj_list = {i: [] for i in range(self.num_nodes)}
        for (u, v) in self.edges:
            adj_list[u].append(v)
            adj_list[v].append(u)
        for start in range(self.num_nodes):
            hop_dist[start][start] = 0
            queue = [start]
            visited = {start}
            while queue:
                current = queue.pop(0)
                for neighbor in adj_list[current]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        hop_dist[start][neighbor] = hop_dist[start][current] + 1
                        queue.append(neighbor)
        return hop_dist
    
    def _get_adjacency_matrix(self):
        hop_dist = self._get_hop_distance()
        if self.strategy == 'spatial':
            A = np.zeros((3, self.num_nodes, self.num_nodes))
            A[0] = np.eye(self.num_nodes)
            for (u, v) in self.edges:
                if hop_dist[self.center][u] < hop_dist[self.center][v]:
                    A[1][v][u] = 1
                    A[2][u][v] = 1
                else:
                    A[1][u][v] = 1
                    A[2][v][u] = 1
            A = self._normalize_adjacency(A)
        elif self.strategy == 'distance':
            A = np.zeros((2, self.num_nodes, self.num_nodes))
            A[0] = np.eye(self.num_nodes)
            A[1] = (hop_dist == 1).astype(float)
            A = self._normalize_adjacency(A)
        else:  # uniform
            A = np.zeros((1, self.num_nodes, self.num_nodes))
            A[0] = (hop_dist <= 1).astype(float)
            A = self._normalize_adjacency(A)
        return A
    
    def _normalize_adjacency(self, A):
        for i in range(A.shape[0]):
            D = np.sum(A[i], axis=1)
            D_inv_sqrt = np.zeros_like(D)
            mask = D > 0
            D_inv_sqrt[mask] = 1.0 / np.sqrt(D[mask])
            D_mat = np.diag(D_inv_sqrt)
            A[i] = D_mat @ A[i] @ D_mat
        return A


# ╔══════════════════════════════════════════════════════════════╗
# ║              DATA PREPROCESSING                             ║
# ╚══════════════════════════════════════════════════════════════╝

def parse_csv(filepath):
    """Parse Kinect skeleton CSV → (num_frames, 25, 3)."""
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        if not lines:
            return None
        frames = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            values = line.split('\t')
            if len(values) < 1 + NUM_JOINTS * 4:
                continue
            joints = np.zeros((NUM_JOINTS, 3))
            for j in range(NUM_JOINTS):
                base_idx = 1 + j * 4
                try:
                    joints[j] = [float(values[base_idx + 1]),
                                 float(values[base_idx + 2]),
                                 float(values[base_idx + 3])]
                except (ValueError, IndexError):
                    joints[j] = [0.0, 0.0, 0.0]
            frames.append(joints)
        return np.array(frames) if frames else None
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
        return None


def extract_sequence(skeleton_data, skip=10, length=50):
    """Skip first frames, take fixed-length sequence."""
    if skeleton_data is None:
        return None
    total = skeleton_data.shape[0]
    if total < skip + length:
        if total >= length:
            return skeleton_data[:length]
        return None
    return skeleton_data[skip:skip + length]


def normalize_skeleton(sequence):
    """Center on SpineBase, scale by torso length."""
    if sequence is None:
        return None
    seq = sequence.copy()
    seq = seq - seq[:, 0:1, :]  # Center on SpineBase
    torso = np.mean(np.linalg.norm(seq[:, 20, :], axis=1))
    if torso > 0.01:
        seq = seq / torso
    return seq


def parse_folder_name(folder_name):
    """Extract (subject_id, gait_type, trial_num) from folder name."""
    match = re.match(r'human(\d+)_(stiff_legged)(\d+)$', folder_name)
    if match:
        return int(match.group(1)), match.group(2), int(match.group(3))
    match = re.match(r'human(\d+)_(.+?)(\d+)$', folder_name)
    if match:
        gait = match.group(2).rstrip('_')
        return int(match.group(1)), gait, int(match.group(3))
    return None


def load_dataset(data_dir, use_all_sensors=True):
    """Load entire dataset → (N, 3, 50, 25) tensors + labels + subjects."""
    all_data, all_labels, all_subjects = [], [], []
    folders = sorted(os.listdir(data_dir))
    total = len(folders)
    
    for idx, folder in enumerate(folders):
        folder_path = os.path.join(data_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        parsed = parse_folder_name(folder)
        if parsed is None:
            continue
        subject_id, gait_type, trial_num = parsed
        if gait_type not in GAIT_TYPES:
            print(f"Warning: Unknown gait '{gait_type}' in {folder}")
            continue
        label = GAIT_TYPES.index(gait_type)
        csv_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.csv')])
        if not use_all_sensors:
            csv_files = csv_files[:1]
        for csv_file in csv_files:
            data = parse_csv(os.path.join(folder_path, csv_file))
            if data is None:
                continue
            seq = extract_sequence(data)
            if seq is None:
                continue
            seq = normalize_skeleton(seq)
            if seq is None:
                continue
            tensor = seq.transpose(2, 0, 1).astype(np.float32)  # (3, 50, 25)
            all_data.append(tensor)
            all_labels.append(label)
            all_subjects.append(subject_id)
        if (idx + 1) % 200 == 0:
            print(f"Processed {idx+1}/{total} folders...")
    
    data = np.array(all_data, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int64)
    subjects = np.array(all_subjects, dtype=np.int64)
    print(f"\nDataset loaded: {len(data)} samples, shape: {data.shape}")
    print(f"Labels: {dict(zip(GAIT_TYPES, [np.sum(labels == i) for i in range(NUM_CLASSES)]))}")
    return data, labels, subjects, GAIT_TYPES


# ╔══════════════════════════════════════════════════════════════╗
# ║                  PYTORCH DATASET                            ║
# ╚══════════════════════════════════════════════════════════════╝

class GaitDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


# ╔══════════════════════════════════════════════════════════════╗
# ║              ST-GCN MODEL LAYERS                            ║
# ╚══════════════════════════════════════════════════════════════╝

class SpatialGraphConv(nn.Module):
    """Graph convolution with learnable edge importance."""
    def __init__(self, in_ch, out_ch, A):
        super().__init__()
        self.num_partitions = A.shape[0]
        self.register_buffer('A', torch.FloatTensor(A))
        self.convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, 1) for _ in range(self.num_partitions)
        ])
        self.edge_importance = nn.ParameterList([
            nn.Parameter(torch.ones_like(self.A[i])) for i in range(self.num_partitions)
        ])
        self.PA = nn.Parameter(torch.zeros_like(self.A[0]))
        nn.init.uniform_(self.PA, -0.01, 0.01)
        self.bn = nn.BatchNorm2d(out_ch)
    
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
    """Temporal 1D convolution."""
    def __init__(self, in_ch, out_ch, kernel_size=9, stride=1, dropout=0.0):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, (kernel_size, 1), (stride, 1), (pad, 0)),
            nn.BatchNorm2d(out_ch),
            nn.Dropout(dropout, inplace=True),
        )
    def forward(self, x):
        return self.conv(x)


class STGCNBlock(nn.Module):
    """Spatial-temporal graph conv block with residual."""
    def __init__(self, in_ch, out_ch, A, stride=1, dropout=0.25):
        super().__init__()
        self.spatial = SpatialGraphConv(in_ch, out_ch, A)
        self.temporal = TemporalConv(out_ch, out_ch, stride=stride, dropout=dropout)
        if in_ch != out_ch or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, (stride, 1)),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.residual = nn.Identity()
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        res = self.residual(x)
        out = self.relu(self.spatial(x))
        out = self.temporal(out) + res
        return self.relu(out)


# ╔══════════════════════════════════════════════════════════════╗
# ║              ST-GCN MODEL                                   ║
# ╚══════════════════════════════════════════════════════════════╝

class STGCN(nn.Module):
    """Full ST-GCN: 9 blocks, ~3M params."""
    def __init__(self, in_channels=3, num_classes=NUM_CLASSES, dropout=0.25):
        super().__init__()
        A = KinectGraph('spatial').A
        self.input_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        self.layers = nn.ModuleList([
            STGCNBlock(in_channels, 64, A, 1, dropout),
            STGCNBlock(64, 64, A, 1, dropout),
            STGCNBlock(64, 64, A, 1, dropout),
            STGCNBlock(64, 128, A, 2, dropout),
            STGCNBlock(128, 128, A, 1, dropout),
            STGCNBlock(128, 128, A, 1, dropout),
            STGCNBlock(128, 256, A, 2, dropout),
            STGCNBlock(256, 256, A, 1, dropout),
            STGCNBlock(256, 256, A, 1, dropout),
        ])
        self.fc = nn.Linear(256, num_classes)
    
    def forward(self, x):
        N, C, T, V = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.input_bn(x)
        x = x.view(N, C, V, T).permute(0, 1, 3, 2).contiguous()
        for layer in self.layers:
            x = layer(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(N, -1)
        return self.fc(x)


class STGCNLight(nn.Module):
    """Lightweight ST-GCN: 6 blocks, ~513K params."""
    def __init__(self, in_channels=3, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        A = KinectGraph('spatial').A
        self.input_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        self.layers = nn.ModuleList([
            STGCNBlock(in_channels, 32, A, 1, dropout),
            STGCNBlock(32, 32, A, 1, dropout),
            STGCNBlock(32, 64, A, 2, dropout),
            STGCNBlock(64, 64, A, 1, dropout),
            STGCNBlock(64, 128, A, 2, dropout),
            STGCNBlock(128, 128, A, 1, dropout),
        ])
        self.fc = nn.Linear(128, num_classes)
    
    def forward(self, x):
        N, C, T, V = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.input_bn(x)
        x = x.view(N, C, V, T).permute(0, 1, 3, 2).contiguous()
        for layer in self.layers:
            x = layer(x)
        x = F.avg_pool2d(x, x.size()[2:]).view(N, -1)
        return self.fc(x)


# ╔══════════════════════════════════════════════════════════════╗
# ║                 TRAINING FUNCTIONS                          ║
# ╚══════════════════════════════════════════════════════════════╝

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


# ╔══════════════════════════════════════════════════════════════╗
# ║                    MAIN TRAINING                            ║
# ╚══════════════════════════════════════════════════════════════╝

def main():
    print("=" * 60)
    print("ST-GCN Pathological Gait Classification Training")
    print("=" * 60)
    print(f"Device: {CONFIG['device']}")
    print(f"Model: {CONFIG['model_type']}")
    print()
    
    # --- Find dataset directory ---
    data_dir = None
    
    # Print everything in /kaggle/input for debugging
    input_dir = '/kaggle/input'
    if os.path.exists(input_dir):
        print("=== /kaggle/input contents (debug) ===")
        for item in os.listdir(input_dir):
            full = os.path.join(input_dir, item)
            if os.path.isdir(full):
                subs = os.listdir(full)
                print(f"  {item}/ ({len(subs)} items)")
                for s in subs[:5]:
                    sub_full = os.path.join(full, s)
                    if os.path.isdir(sub_full):
                        sub_subs = os.listdir(sub_full)
                        print(f"    {s}/ ({len(sub_subs)} items)")
                        for ss in sub_subs[:3]:
                            print(f"      {ss}")
                    else:
                        print(f"    {s}")
                if len(subs) > 5:
                    print(f"    ... and {len(subs)-5} more")
        print("=" * 40)
    
    # Search strategy: walk /kaggle/input up to 3 levels deep
    # looking for a directory that contains 'human*' subdirectories
    def find_dataset_dir(root, max_depth=3):
        """Recursively search for the folder containing human* trial dirs."""
        if not os.path.isdir(root):
            return None
        try:
            entries = os.listdir(root)
        except PermissionError:
            return None
        
        # Check if THIS directory has human* subdirectories
        human_dirs = [e for e in entries if e.startswith('human') and os.path.isdir(os.path.join(root, e))]
        if len(human_dirs) > 50:
            return root
        
        if max_depth <= 0:
            return None
        
        # Recurse into subdirectories
        for entry in entries:
            full = os.path.join(root, entry)
            if os.path.isdir(full):
                result = find_dataset_dir(full, max_depth - 1)
                if result:
                    return result
        return None
    
    # Try configured path first
    configured = CONFIG['data_dir']
    if os.path.exists(configured):
        data_dir = configured
    else:
        # Auto-discover from /kaggle/input
        if os.path.exists(input_dir):
            data_dir = find_dataset_dir(input_dir, max_depth=3)
    
    if data_dir:
        print(f"Using data directory: {data_dir}")
    else:
        print(f"ERROR: Could not find dataset directory!")
        print(f"Configured path was: {configured}")
        print(f"Searched recursively in: {input_dir}")
        raise FileNotFoundError("Dataset not found! Make sure the Pathological_Gaits dataset is attached to this notebook.")
    
    # --- Load Dataset ---
    print("\nLoading dataset...")
    data, labels, subjects, label_names = load_dataset(
        data_dir, use_all_sensors=CONFIG['use_all_sensors']
    )
    
    print(f"\nTotal samples: {len(data)}")
    print(f"Data shape: {data.shape}")
    print(f"Subjects: {sorted(set(subjects))}")
    
    # --- Leave-One-Subject-Out Cross-Validation ---
    unique_subjects = sorted(set(subjects))
    all_preds, all_labels_cv = [], []
    fold_accuracies = []
    best_model_state = None
    best_fold_acc = 0
    device = torch.device(CONFIG['device'])
    
    for fold, test_subj in enumerate(unique_subjects):
        print(f"\n{'='*50}")
        print(f"FOLD {fold+1}/{len(unique_subjects)} | Test Subject: {test_subj}")
        print(f"{'='*50}")
        
        # Split
        test_mask = subjects == test_subj
        train_mask = ~test_mask
        
        train_ds = GaitDataset(data[train_mask], labels[train_mask])
        test_ds = GaitDataset(data[test_mask], labels[test_mask])
        
        train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)
        
        print(f"Train: {len(train_ds)} | Test: {len(test_ds)}")
        
        # Model
        if CONFIG['model_type'] == 'stgcn_light':
            model = STGCNLight(dropout=CONFIG['dropout']).to(device)
        else:
            model = STGCN(dropout=CONFIG['dropout']).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
        
        best_acc = 0
        best_state = None
        patience = 0
        
        for epoch in range(CONFIG['epochs']):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)
            scheduler.step()
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1:3d} | Train: {train_loss:.4f} / {train_acc:.4f} | Test: {test_loss:.4f} / {test_acc:.4f}")
            
            if test_acc > best_acc:
                best_acc = test_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= CONFIG['patience']:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
        
        model.load_state_dict(best_state)
        _, fold_acc, fold_preds, fold_labels = evaluate(model, test_loader, criterion, device)
        
        print(f"  Fold {fold+1} Best Accuracy: {fold_acc*100:.2f}%")
        fold_accuracies.append(fold_acc)
        all_preds.extend(fold_preds)
        all_labels_cv.extend(fold_labels)
        
        if fold_acc > best_fold_acc:
            best_fold_acc = fold_acc
            best_model_state = best_state
    
    # --- Results ---
    all_preds = np.array(all_preds)
    all_labels_cv = np.array(all_labels_cv)
    overall_acc = np.mean(all_preds == all_labels_cv)
    
    print(f"\n{'='*60}")
    print(f"OVERALL RESULTS (LOSO)")
    print(f"{'='*60}")
    print(f"Average Accuracy: {np.mean(fold_accuracies)*100:.2f}% ± {np.std(fold_accuracies)*100:.2f}%")
    print(f"Overall Accuracy: {overall_acc*100:.2f}%")
    
    for i, acc in enumerate(fold_accuracies):
        print(f"  Subject {unique_subjects[i]}: {acc*100:.2f}%")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels_cv, all_preds)
    print(f"\nConfusion Matrix:")
    header = f"{'':>16}"
    for n in label_names:
        header += f"{n[:10]:>12}"
    print(header)
    for i, name in enumerate(label_names):
        row = f"{name:<16}"
        for j in range(len(label_names)):
            row += f"{cm[i][j]:>12d}"
        print(row)
    
    print(f"\nClassification Report:")
    print(classification_report(all_labels_cv, all_preds, target_names=label_names))
    
    # --- Save Model ---
    output_dir = CONFIG['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    
    model_path = os.path.join(output_dir, 'stgcn_gait_classifier.pth')
    torch.save({
        'model_state_dict': best_model_state,
        'model_type': CONFIG['model_type'],
        'num_classes': NUM_CLASSES,
        'class_names': label_names,
        'in_channels': 3,
        'overall_accuracy': float(overall_acc),
        'fold_accuracies': [float(a) for a in fold_accuracies],
    }, model_path)
    print(f"\nBest fold model saved: {model_path}")
    
    # --- Train Final Model on ALL data ---
    print(f"\n{'='*60}")
    print("Training final model on ALL data...")
    print(f"{'='*60}")
    
    full_loader = DataLoader(GaitDataset(data, labels), batch_size=CONFIG['batch_size'], shuffle=True, num_workers=2)
    
    if CONFIG['model_type'] == 'stgcn_light':
        final_model = STGCNLight(dropout=CONFIG['dropout']).to(device)
    else:
        final_model = STGCN(dropout=CONFIG['dropout']).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(final_model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    
    for epoch in range(CONFIG['epochs']):
        loss, acc = train_one_epoch(final_model, full_loader, criterion, optimizer, device)
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{CONFIG['epochs']} | Loss: {loss:.4f} Acc: {acc:.4f}")
    
    final_path = os.path.join(output_dir, 'stgcn_gait_final.pth')
    torch.save({
        'model_state_dict': final_model.state_dict(),
        'model_type': CONFIG['model_type'],
        'num_classes': NUM_CLASSES,
        'class_names': label_names,
        'in_channels': 3,
        'trained_on': 'all_data',
    }, final_path)
    print(f"Final model saved: {final_path}")
    
    # Save results JSON
    results_path = os.path.join(output_dir, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'overall_accuracy': float(overall_acc),
            'avg_fold_accuracy': float(np.mean(fold_accuracies)),
            'fold_accuracies': [float(a) for a in fold_accuracies],
            'class_names': label_names,
            'confusion_matrix': cm.tolist(),
        }, f, indent=2)
    print(f"Results saved: {results_path}")
    print("\n✅ Done! Download 'stgcn_gait_final.pth' for the Flask web app.")


# Run
main()
