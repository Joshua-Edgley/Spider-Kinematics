"""
File: nn/dataset.py
Purpose:
    Helper utilities for building supervised datasets for the neural network in Part 2.

    1) generate_smooth_gait_dataset:
       - Takes a base set of valid poses (from the GA).
       - Uses linear interpolation between two poses (A → B → A) to create
         smooth gait-like sequences with small random variations.

    2) SequencePoseDataset:
       - Wraps those sequences into a PyTorch Dataset of
         (last k frames → next frame) training examples.

These tools allow the NN to learn temporal patterns in the gait, rather than
just static pose prediction.

M33174 Artificial Intelligence — Part 2 (Neural Networks)
"""

import os
import numpy as np
from torch.utils.data import Dataset

def generate_smooth_gait_dataset(
    dataset_path = 'datasets/pose_dataset.npy', 
    output_dir = "nn/datasets/gait_dataset",
    start_idx = 280, 
    end_idx = 38,
    num_frames = 20, 
    num_sequences = 50,
    noise_std = 0.02
):
    
    """
    Generate multiple smooth walking sequences (A -> B -> A) with slight variations.

    Args:
        dataset_path: Path to the base pose dataset (.npy file, output of the GA from Part 1)
        output_dir: Directory where generated sequences will be saved
        start_idx: Index of the start pose in the dataset
        end_idx: Index of the end pose in the dataset
        num_frames: Total number of frames per sequence (should be even)
        num_sequences: Number of sequences to generate
        noise_std: Standard deviation of Gaussian noise added to each frame

    Behaviour
        - Loads poses from dataset_path
        - picks two key poses (start_idx and end_idx)
        - For each sequence:
            - Adds small Gaussian noise to poses
            - Linearly interpolates from start to end pose
            - Then interpolates back from end to start pose
            - Saves each sequence separately as a .npy file in output_dir

    This creates a simple synthetic dataset that approximates a waking gait and gives the 
    NN multiple variations to learn from.
    """
    os.makedirs(output_dir, exist_ok=True)

    poses = np.load(dataset_path)
    start_pose = poses[start_idx]
    end_pose = poses[end_idx]

    half_frames = num_frames // 2

    for seq_id in range(num_sequences):
        frames = []

        # Add noise to start and end poses
        start_perturbed = start_pose + np.random.normal(0, noise_std, start_pose.shape)
        end_perturbed = end_pose + np.random.normal(0, noise_std, end_pose.shape)

        # Forward interpolation: start -> end
        for i in range(half_frames + 1):
            t = i / half_frames
            frame = (1 - t) * start_perturbed + t * end_perturbed
            frame += np.random.normal(0, noise_std, frame.shape)
            frames.append(frame)

        # Backward interpolation: end -> start (exclude duplicate end frame)
        for i in range(1, half_frames + 1):
            t = i / half_frames
            frame = (1 - t) * end_perturbed + t * start_perturbed
            frame += np.random.normal(0, noise_std, frame.shape)
            frames.append(frame)

        frames = np.array(frames, dtype=np.float32)
        np.save(f"{output_dir}/gait_{seq_id:03d}.npy", frames)

    print(f"Generated {num_sequences} gait sequences in {output_dir}")


class SequencePoseDataset(Dataset):
    """
    PyTorch Dataset for sequence-to-next-frame pose prediction.

    Each sample is:
        x: concatenation of the last k frames (shape: k * 24)
        y: the next frame (shape: 24, joint angles)

    This supports training an autoregressive model where the network learns 
    to predict the next pose given a history of previous poses.
    """
    def __init__(self, npy_dir, k=3):
        """
        Args:
            npy_dir: Directory containing .npy files with gait sequences of shape (num_frames, 24)
            k: Number of past frames to use as input

        Behaviour:
            - Iterates through all .npy files in npy_dir
            - For each sequence, constructs (x, y) pairs:
                x: last k frames flattened
                y: next frame
        """
        self.X, self.y = [], []
        self.k = k

        files = sorted([f for f in os.listdir(npy_dir) if f.endswith(".npy")])

        for f in files:
            seq = np.load(os.path.join(npy_dir, f))
            num_frames = seq.shape[0]
            if num_frames <= k:
                # Not enough frames to form "k -> next" sample, skip this file
                continue

            for i in range(k, num_frames):
                # Take the previous k frames as input
                x = seq[i - k:i].reshape(-1) # shape: (24 * k,)
                # Target is the next frame 
                y_frame = seq[i]             # shape: (24,) 
                self.X.append(x)
                self.y.append(y_frame)

        # Convert accumulated lists to numpy arrays
        self.X = np.array(self.X, dtype=np.float32)
        self.y = np.array(self.y, dtype=np.float32)

    def __len__(self):
        # Total number of (X, y) training samples
        return len(self.X)

    def __getitem__(self, idx):
        # Return a single (input, target) pair
        return self.X[idx], self.y[idx]
