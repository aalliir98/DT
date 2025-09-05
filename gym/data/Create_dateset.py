import pickle
import random

import numpy as np

random.seed(42)  # For Python's random module
np.random.seed(42)  # For NumPy


def compute_rtg_seq(r_seq, optimal_reward):
    """
    Computes the returns-to-go (rtg_seq) by subtracting the last cell from the reward sequence.

    Args:
        r_seq (torch.Tensor): Tensor of rewards representing a sequence.
        optimal_reward (torch.Tensor): Optimal reward to subtract from.

    Returns:
        torch.Tensor: Computed returns-to-go sequence.
    """
    rtg_seq = optimal_reward[-1] - r_seq
    return rtg_seq

# def preprocess_states(seq, mean, std):
#     """seq: np.ndarray (K, d)"""
#     seq = (seq - mean) / (std + 1e-6)                    # z-score
#     return seq.astype(np.float32)
def create_test_trajectories(K, trajectories, max_samples_per_traj=1200):
    """
    Precomputes all possible trajectories for deterministic evaluation.

    Args:
        max_samples_per_traj:
        trajectories (list): List of trajectory dictionaries with 'observations' and 'rewards'.
y
    Returns:
        list: Dataset containing all possible subsequences.
    """
    all_trajectories = []

    for traj_idx, traj in enumerate(trajectories):
        traj_len = len(traj['rewards'])
        remaining_states = traj_len - K
        a = traj_len - (K * 2)
        possible_combinations = [
            (start_idx, K)
            for start_idx in range(0, a+1)
            # for seq_length in range(1, min(99, traj_len - start_idx - 1))
        ]

        # sampled_combinations = random.sample(possible_combinations,
        #                                      min(max_samples_per_traj, len(possible_combinations)))

        for start_idx, seq_length in possible_combinations:
            # Sample a sequence within the trajectory
            end_idx = min(start_idx + seq_length, traj_len - 1)  # Ensure it doesn't exceed the trajectory length
            s_seq = traj['observations'][start_idx:end_idx]  # Shape: (seq_len, num_states_per_NFE, state_dim)
            r_seq = traj['rewards'][start_idx:end_idx]  # Shape: (seq_len,)
            t_seq = np.arange(start_idx + 1, end_idx + 1)  # Sequence timesteps

            # Compute returns to go
            rtg_seq = compute_rtg_seq(r_seq, traj['optimum'])
            # if mean is not None:
            #     s_seq = preprocess_states(s_seq, mean, std)
            # Calculate padding lengths
            padding_before = 0
            # padding_after = traj_len - padding_before - len(r_seq)
            padding_after = 0

            # Pad sequences (padding values don't matter as we'll mask them out)
            s_seq = np.pad(s_seq, ((padding_before, 0), (0, 0)), mode='constant', constant_values=0)
            r_seq = np.pad(r_seq, (padding_before, 0), mode='constant', constant_values=0)
            t_seq = np.pad(t_seq, (padding_before, 0), mode='constant', constant_values=0)
            rtg_seq = np.pad(rtg_seq, (padding_before, 0), mode='constant', constant_values=0)

            # Create attention mask
            mask_seq = np.zeros(K, dtype=np.float32)
            mask_seq[:seq_length] = 1  # Valid positions = 1

            # Append to the dataset
            all_trajectories.append({
                'observations': s_seq,
                'rewards': r_seq,
                'rtg': rtg_seq,
                'timesteps': t_seq,
                'mask': mask_seq,
                'sampled_trajectories': [traj, end_idx]
            })
    random.shuffle(all_trajectories)
    return all_trajectories
