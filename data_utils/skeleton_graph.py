"""
Kinect v2 Skeleton Graph Definition for ST-GCN.

Defines the spatial graph structure of the 25-joint Kinect v2 skeleton.
Each joint is a node, and natural bone connections are edges.
Uses spatial partitioning strategy from the original ST-GCN paper.
"""

import numpy as np

# Kinect v2 Joint Names (25 joints)
JOINT_NAMES = [
    'SpineBase',       # 0
    'SpineMid',        # 1
    'Neck',            # 2
    'Head',            # 3
    'ShoulderLeft',    # 4
    'ElbowLeft',       # 5
    'WristLeft',       # 6
    'HandLeft',        # 7
    'ShoulderRight',   # 8
    'ElbowRight',      # 9
    'WristRight',      # 10
    'HandRight',       # 11
    'HipLeft',         # 12
    'KneeLeft',        # 13
    'AnkleLeft',       # 14
    'FootLeft',        # 15
    'HipRight',        # 16
    'KneeRight',       # 17
    'AnkleRight',      # 18
    'FootRight',       # 19
    'SpineShoulder',   # 20
    'HandTipLeft',     # 21
    'ThumbLeft',       # 22
    'HandTipRight',    # 23
    'ThumbRight',      # 24
]

# Gait type labels
GAIT_TYPES = ['antalgic', 'lurch', 'normal', 'stiff_legged', 'steppage', 'trendelenburg']
NUM_CLASSES = 6

# Natural bone connections (edges) in Kinect v2 skeleton
# Each tuple is (parent_joint, child_joint)
BONE_CONNECTIONS = [
    (0, 1),    # SpineBase -> SpineMid
    (1, 20),   # SpineMid -> SpineShoulder
    (20, 2),   # SpineShoulder -> Neck
    (2, 3),    # Neck -> Head
    (20, 4),   # SpineShoulder -> ShoulderLeft
    (4, 5),    # ShoulderLeft -> ElbowLeft
    (5, 6),    # ElbowLeft -> WristLeft
    (6, 7),    # WristLeft -> HandLeft
    (7, 21),   # HandLeft -> HandTipLeft
    (7, 22),   # HandLeft -> ThumbLeft
    (20, 8),   # SpineShoulder -> ShoulderRight
    (8, 9),    # ShoulderRight -> ElbowRight
    (9, 10),   # ElbowRight -> WristRight
    (10, 11),  # WristRight -> HandRight
    (11, 23),  # HandRight -> HandTipRight
    (11, 24),  # HandRight -> ThumbRight
    (0, 12),   # SpineBase -> HipLeft
    (12, 13),  # HipLeft -> KneeLeft
    (13, 14),  # KneeLeft -> AnkleLeft
    (14, 15),  # AnkleLeft -> FootLeft
    (0, 16),   # SpineBase -> HipRight
    (16, 17),  # HipRight -> KneeRight
    (17, 18),  # KneeRight -> AnkleRight
    (18, 19),  # AnkleRight -> FootRight
]

NUM_JOINTS = 25
NUM_FRAMES = 50  # As per paper: skip first 10, use next 50


class KinectGraph:
    """
    Spatial graph for Kinect v2 skeleton used in ST-GCN.
    
    Implements the spatial partitioning strategy from:
    "Spatial Temporal Graph Convolutional Networks for Skeleton-Based 
    Action Recognition" (Yan et al., AAAI 2018)
    """
    
    def __init__(self, strategy='spatial'):
        """
        Args:
            strategy: 'uniform', 'distance', or 'spatial'
                - uniform: all neighbors treated equally
                - distance: partition by distance to root
                - spatial: partition by spatial configuration (recommended)
        """
        self.num_nodes = NUM_JOINTS
        self.edges = BONE_CONNECTIONS
        self.center = 0  # SpineBase as center/root
        self.strategy = strategy
        
        # Build adjacency matrix
        self.A = self._get_adjacency_matrix()
    
    def _get_hop_distance(self):
        """Compute hop distance between all joint pairs using BFS."""
        hop_dist = np.full((self.num_nodes, self.num_nodes), np.inf)
        
        # Build adjacency list
        adj_list = {i: [] for i in range(self.num_nodes)}
        for (u, v) in self.edges:
            adj_list[u].append(v)
            adj_list[v].append(u)
        
        # BFS from each node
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
        """
        Build the adjacency matrix with spatial partitioning.
        
        Returns:
            A: numpy array of shape (num_partitions, num_nodes, num_nodes)
        """
        hop_dist = self._get_hop_distance()
        
        if self.strategy == 'uniform':
            # Single partition: all 1-hop neighbors + self
            A = np.zeros((1, self.num_nodes, self.num_nodes))
            A[0] = (hop_dist <= 1).astype(float)
            # Normalize
            A = self._normalize_adjacency(A)
            
        elif self.strategy == 'distance':
            # Two partitions: self-loop and 1-hop neighbors
            A = np.zeros((2, self.num_nodes, self.num_nodes))
            A[0] = np.eye(self.num_nodes)  # Self-loops
            A[1] = ((hop_dist == 1).astype(float))  # 1-hop
            A = self._normalize_adjacency(A)
            
        elif self.strategy == 'spatial':
            # Three partitions: self, centripetal (closer to root), centrifugal (farther)
            A = np.zeros((3, self.num_nodes, self.num_nodes))
            A[0] = np.eye(self.num_nodes)  # Self-loops
            
            for (u, v) in self.edges:
                # Determine which direction is closer to root
                if hop_dist[self.center][u] < hop_dist[self.center][v]:
                    # u is closer to root (centripetal for v)
                    A[1][v][u] = 1  # Centripetal: toward root
                    A[2][u][v] = 1  # Centrifugal: away from root
                else:
                    A[1][u][v] = 1
                    A[2][v][u] = 1
            
            A = self._normalize_adjacency(A)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        return A
    
    def _normalize_adjacency(self, A):
        """Normalize adjacency matrix using symmetric normalization."""
        for i in range(A.shape[0]):
            D = np.sum(A[i], axis=1)
            D_inv_sqrt = np.zeros_like(D)
            mask = D > 0
            D_inv_sqrt[mask] = 1.0 / np.sqrt(D[mask])
            D_mat = np.diag(D_inv_sqrt)
            A[i] = D_mat @ A[i] @ D_mat
        return A


# Leg-only joints (for best accuracy as per paper: 93.67%)
LEG_JOINT_INDICES = [0, 12, 13, 14, 15, 16, 17, 18, 19]  # SpineBase + both legs

# Leg bone connections (subset of BONE_CONNECTIONS)
LEG_BONE_CONNECTIONS = [
    (0, 4),  # remapped: SpineBase->HipLeft
    (4, 5),  # HipLeft->KneeLeft
    (5, 6),  # KneeLeft->AnkleLeft
    (6, 7),  # AnkleLeft->FootLeft
    (0, 1),  # SpineBase->HipRight (remapped indices)
    (1, 2),  # HipRight->KneeRight
    (2, 3),  # KneeRight->AnkleRight
    (3, 8),  # AnkleRight->FootRight
]


def get_bone_pairs_for_visualization():
    """Return bone pairs for drawing the skeleton."""
    return BONE_CONNECTIONS


if __name__ == '__main__':
    # Test the graph
    graph = KinectGraph(strategy='spatial')
    print(f"Adjacency matrix shape: {graph.A.shape}")
    print(f"Number of partitions: {graph.A.shape[0]}")
    print(f"Number of joints: {graph.num_nodes}")
    print(f"Number of bones: {len(graph.edges)}")
