"""
Data Preprocessing Pipeline for Pathological Gait Classification.

Reads raw Kinect v2 skeleton CSVs, extracts joint coordinates,
normalizes the data, and prepares tensors for ST-GCN.
"""

import os
import re
import numpy as np
import pandas as pd
from .skeleton_graph import NUM_JOINTS, NUM_FRAMES, GAIT_TYPES


def parse_csv(filepath):
    """
    Parse a single Kinect skeleton CSV file.
    
    Format: tab-separated, each row is one frame.
    Columns: timestamp, joint_0_id, x0, y0, z0, joint_1_id, x1, y1, z1, ..., joint_24_id, x24, y24, z24
    
    Returns:
        np.array of shape (num_frames, 25, 3) - [frames, joints, xyz]
        Returns None if file is empty or cannot be parsed.
    """
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        if not lines or (len(lines) == 1 and lines[0].strip() == ''):
            return None
        
        frames = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            values = line.split('\t')
            if len(values) < 1 + NUM_JOINTS * 4:  # timestamp + 25*(id+x+y+z)
                continue
            
            # Skip timestamp (index 0), then parse joints
            joints = np.zeros((NUM_JOINTS, 3))
            for j in range(NUM_JOINTS):
                base_idx = 1 + j * 4  # skip timestamp, each joint has 4 values (id, x, y, z)
                try:
                    # Skip joint_id (base_idx), take x,y,z (base_idx+1, +2, +3)
                    x = float(values[base_idx + 1])
                    y = float(values[base_idx + 2])
                    z = float(values[base_idx + 3])
                    joints[j] = [x, y, z]
                except (ValueError, IndexError):
                    joints[j] = [0.0, 0.0, 0.0]
            
            frames.append(joints)
        
        if len(frames) == 0:
            return None
        
        return np.array(frames)  # (num_frames, 25, 3)
    
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
        return None


def extract_sequence(skeleton_data, skip_frames=10, seq_length=50):
    """
    Extract a fixed-length sequence from skeleton data.
    
    As per paper: skip first 10 frames (noise), use next 50 frames.
    
    Args:
        skeleton_data: np.array of shape (num_frames, 25, 3)
        skip_frames: number of initial frames to skip (default: 10)
        seq_length: number of frames to use (default: 50)
    
    Returns:
        np.array of shape (seq_length, 25, 3) or None if insufficient frames
    """
    if skeleton_data is None:
        return None
    
    total_frames = skeleton_data.shape[0]
    
    if total_frames < skip_frames + seq_length:
        # Not enough frames - try using what we have with padding
        if total_frames >= seq_length:
            return skeleton_data[:seq_length]
        else:
            return None
    
    return skeleton_data[skip_frames:skip_frames + seq_length]


def normalize_skeleton(sequence):
    """
    Normalize skeleton sequence:
    1. Center on SpineBase (joint 0) per frame
    2. Scale by average torso length (SpineBase to SpineShoulder distance)
    
    Args:
        sequence: np.array of shape (T, 25, 3)
    
    Returns:
        normalized sequence of same shape
    """
    if sequence is None:
        return None
    
    seq = sequence.copy()
    
    # Center on SpineBase (joint 0) per frame
    spine_base = seq[:, 0:1, :]  # (T, 1, 3)
    seq = seq - spine_base
    
    # Scale by torso length (SpineBase to SpineShoulder, joint 20)
    torso_lengths = np.linalg.norm(seq[:, 20, :], axis=1)  # (T,)
    avg_torso = np.mean(torso_lengths)
    
    if avg_torso > 0.01:  # Avoid division by near-zero
        seq = seq / avg_torso
    
    return seq


def to_stgcn_tensor(sequence):
    """
    Convert sequence to ST-GCN input format.
    
    Args:
        sequence: np.array of shape (T, V, C) = (50, 25, 3)
    
    Returns:
        np.array of shape (C, T, V) = (3, 50, 25) - ready for ST-GCN
    """
    # Transpose from (T, V, C) to (C, T, V)
    return sequence.transpose(2, 0, 1).astype(np.float32)


def parse_folder_name(folder_name):
    """
    Extract subject ID and gait type from folder name.
    
    Examples:
        'human1_normal1' -> (1, 'normal', 1)
        'human10_stiff_legged20' -> (10, 'stiff_legged', 20)
        'human3_lurch5' -> (3, 'lurch', 5)
    
    Returns:
        (subject_id, gait_type, trial_num) or None if parsing fails
    """
    # Pattern: human{N}_{gait_type}{trial}
    match = re.match(r'human(\d+)_(.+?)(\d+)$', folder_name)
    if match:
        subject_id = int(match.group(1))
        gait_type = match.group(2)
        # Handle 'stiff_legged' which has underscore in gait name
        if gait_type.endswith('_'):
            gait_type = gait_type[:-1]
        trial_num = int(match.group(3))
        return subject_id, gait_type, trial_num
    
    # Try with stiff_legged specifically
    match = re.match(r'human(\d+)_(stiff_legged)(\d+)$', folder_name)
    if match:
        return int(match.group(1)), match.group(2), int(match.group(3))
    
    return None


def load_dataset(data_dir, use_all_sensors=True):
    """
    Load the entire pathological gait dataset.
    
    Args:
        data_dir: path to 'Pathological_Gaits' directory
        use_all_sensors: if True, use all 6 sensor CSVs as separate samples
                        if False, use only sensor 1
    
    Returns:
        data: np.array of shape (N, 3, 50, 25) - ST-GCN input format
        labels: np.array of shape (N,) - integer labels
        subjects: np.array of shape (N,) - subject IDs for cross-validation
        label_names: list of gait type names
    """
    all_data = []
    all_labels = []
    all_subjects = []
    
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
            print(f"Warning: Unknown gait type '{gait_type}' in {folder}")
            continue
        
        label = GAIT_TYPES.index(gait_type)
        
        # Get CSV files in folder
        csv_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.csv')])
        
        if not use_all_sensors:
            csv_files = csv_files[:1]  # Only first sensor
        
        for csv_file in csv_files:
            csv_path = os.path.join(folder_path, csv_file)
            
            # Parse CSV
            skeleton_data = parse_csv(csv_path)
            if skeleton_data is None:
                continue
            
            # Extract 50-frame sequence
            sequence = extract_sequence(skeleton_data)
            if sequence is None:
                continue
            
            # Normalize
            sequence = normalize_skeleton(sequence)
            if sequence is None:
                continue
            
            # Convert to ST-GCN format (C, T, V) = (3, 50, 25)
            tensor = to_stgcn_tensor(sequence)
            
            all_data.append(tensor)
            all_labels.append(label)
            all_subjects.append(subject_id)
        
        if (idx + 1) % 200 == 0:
            print(f"Processed {idx+1}/{total} folders...")
    
    data = np.array(all_data, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int64)
    subjects = np.array(all_subjects, dtype=np.int64)
    
    print(f"\nDataset loaded: {len(data)} samples")
    print(f"Shape: {data.shape}")
    print(f"Labels distribution: {dict(zip(GAIT_TYPES, [np.sum(labels == i) for i in range(len(GAIT_TYPES))]))}")
    print(f"Subjects: {sorted(set(subjects))}")
    
    return data, labels, subjects, GAIT_TYPES


def load_single_csv(csv_path):
    """
    Load and preprocess a single CSV file for inference.
    
    Args:
        csv_path: path to a Kinect skeleton CSV file
    
    Returns:
        np.array of shape (1, 3, 50, 25) ready for model input, or None
    """
    skeleton_data = parse_csv(csv_path)
    if skeleton_data is None:
        return None, None
    
    sequence = extract_sequence(skeleton_data)
    if sequence is None:
        return None, None
    
    normalized = normalize_skeleton(sequence)
    tensor = to_stgcn_tensor(normalized)
    
    # Return both the tensor and raw sequence (for visualization)
    return tensor[np.newaxis, ...], sequence  # (1, 3, 50, 25), (50, 25, 3)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = 'Pathological_Gaits'
    
    data, labels, subjects, names = load_dataset(data_dir, use_all_sensors=True)
    print(f"\nFinal dataset shape: {data.shape}")
    print(f"Label names: {names}")
