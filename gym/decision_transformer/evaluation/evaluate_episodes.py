import pickle

import ioh
import numpy as np
import torch
from sklearn.metrics import mean_squared_error
from tqdm import tqdm
import torch.nn.functional as F


def get_all_trajectories_batch(dataset, start_index=0, batch_size=256, device='cuda:0'):
    batch = dataset[start_index:min(start_index + batch_size, len(dataset))]

    # Convert lists to numpy arrays first for efficiency
    s = torch.tensor(np.array([sample['observations'] for sample in batch]), dtype=torch.float32, device=device)
    r = torch.tensor(np.array([sample['rewards'] for sample in batch]), dtype=torch.float32, device=device)
    rtg = torch.tensor(np.array([sample['rtg'] for sample in batch]), dtype=torch.float32, device=device)
    timesteps = torch.tensor(np.array([sample['timesteps'] for sample in batch]), dtype=torch.long, device=device)
    mask = torch.tensor(np.array([sample['mask'] for sample in batch]), dtype=torch.float32, device=device)
    sampled_trajectories = [sample['sampled_trajectories'] for sample in batch]

    return s, r, rtg, timesteps, mask, sampled_trajectories


def evaluate_model_with_accuracy(
        model,
        num_steps,
        batch_size,
        device='cuda:0',
        loss_fn=lambda reward_diff: reward_diff ** 2
):
    """
    Evaluate the model, compute accuracy for states and rewards, and save output to a file.

    Args:
        test_trajectories: Trajectory dataset.
        num_steps:
        batch_size:
        model (torch.nn.Module): The trained model.
        device (str): Device to run the evaluation.
        loss_fn (function): Loss function to compute evaluation loss.

    Returns:
        float: Combined accuracy of the model.
    """
    # Load precomputed dataset (if saved)
    with open('D:/uni_class/project/decision_transformer/gym/limited_test_trajectories.pkl', 'rb') as f:
        dataset = pickle.load(f)
    model.eval()
    model.to(device=device)
    losses = []
    start_index = 0

    for _ in tqdm(range(int(len(dataset) // batch_size)), desc=f"Testing Iteration "):
        if start_index + batch_size >= len(dataset):
            break

        from experiment import get_batch_pso
        states, rewards, rtg, timesteps, attention_mask, sampled_trajectories = get_batch_pso(
            start_index=start_index,
            dataset=dataset,
            batch_size=batch_size
        )

        state_preds, return_preds = model.forward(
            states, rewards, rtg, timesteps, attention_mask=attention_mask,
        )

        mean_reward_norms = []

        # for i in range(batch_size):
        #     state_pred_tensor = state_preds[i].float()
        #
        #     optimum_data = sampled_trajectories[i][0]['optimum'][0, 1:11]
        #     next_state = sampled_trajectories[i][0]['observations'][sampled_trajectories[i][1]]
        #     # Debugging: Inspect 'optimum_data'
        #     # print(f"Sample {i} - optimum_data type: {type(optimum_data)}")
        #     # print(f"Sample {i} - optimum_data content: {optimum_data}")
        #     next_state = optimum_data.astype(np.float32)
        #     optimum_tensor = torch.tensor(next_state, dtype=torch.float32).to(state_pred_tensor.device)
        #
        #     state_diff = F.mse_loss(optimum_tensor.unsqueeze(0), state_pred_tensor)
        #
        #     mean_reward_norms.append(state_diff)

        actual_state = np.array([
            traj[0]['observations'][traj[1]]
            for traj in sampled_trajectories
        ])  # Combine into a single numpy array

        actual_state = torch.tensor(
            actual_state, dtype=state_preds.dtype, device=state_preds.device
        ).reshape(state_preds.shape)  # Match the shape of state_preds
        # actual_returns = [
        #     compute_rtg_seq(traj[0]['rewards'][traj[1]], traj[0]['optimum'])
        #     for traj in sampled_trajectories]
        #
        # actual_returns = torch.tensor(
        #     actual_returns, dtype=state_preds.dtype, device=state_preds.device
        # ).reshape(reward_preds.shape)
        state_diff = F.mse_loss(state_preds, actual_state)
        loss = state_diff

        # loss = torch.stack(mean_reward_norms).mean()
        losses.append(loss.item())
        start_index += batch_size

    # Print average loss and standard deviation
    avg_loss = np.mean(losses) if losses else 0
    std_loss = np.std(losses) if losses else 0

    return avg_loss, std_loss
