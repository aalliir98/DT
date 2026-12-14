"""Build paired, full-length history and forecast windows."""
import random

import numpy as np


def compute_rtg_seq(r_seq, optimal_reward):
    """Signed gap to the known optimum, for the original benchmark only."""
    return np.asarray(optimal_reward).reshape(-1)[-1] - np.asarray(r_seq)


def create_test_trajectories(K, trajectories, max_samples_per_traj=1200, *, seed=42):
    """Use one-based timesteps and store the first unseen index for the trainer."""
    if K < 1 or max_samples_per_traj < 1:
        raise ValueError("Window length and sample limit must be positive")
    rng = random.Random(seed)
    samples = []
    for traj in trajectories:
        states = np.asarray(traj["observations"])
        rewards = np.asarray(traj["rewards"])
        if len(states) != len(rewards):
            raise ValueError("Each observation requires one reward")
        starts = range(len(states) - 2 * K + 1)
        if len(starts) > max_samples_per_traj:
            starts = rng.sample(starts, max_samples_per_traj)
        for start in starts:
            end = start + K
            samples.append({
                "observations": states[start:end],
                "rewards": rewards[start:end],
                "rtg": compute_rtg_seq(rewards[start:end], traj["optimum"]),
                "timesteps": np.arange(start + 1, end + 1),
                "mask": np.ones(K, dtype=np.float32),
                "sampled_trajectories": [traj, end],
            })
    rng.shuffle(samples)
    return samples
