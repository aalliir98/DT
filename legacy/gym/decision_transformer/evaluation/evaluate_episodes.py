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
        K,
        iteration_algo,
        model,
        batch_size,
        proj_dir,
        algorithm,
        problem,
        device,
):
    """
    Evaluate the model, compute accuracy for states and rewards, and save output to a file.

    Args:
        K:
        iteration_algo:
        problem:
        proj_dir:
        algorithm:

        batch_size:
        model (torch.nn.Module): The trained model.
        device (str): Device to run the evaluation.

    Returns:
        float: Combined accuracy of the model.
    """
    # Load precomputed dataset (if saved)
    with open(f'{proj_dir}/data/{algorithm}_{problem}_2/limited_test_trajectories_{algorithm}_{problem}_{K}.pkl', 'rb') as f:
        dataset = pickle.load(f)
    model.eval()
    model.to(device=device)
    losses = []
    start_index = 0
    for _ in tqdm(range(int(len(dataset)//batch_size)), desc=f"Testing Iteration "):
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

        for i in range(batch_size):
            state_pred_tensor = state_preds[i].float()
            # Calculate remaining steps (number of states left to compare)
            next_index = sampled_trajectories[i][1]
            remaining_steps = iteration_algo - next_index  # Remaining states after the next_index

            # Extract the actual next states from 'observations'
            actual_next_states = sampled_trajectories[i][0]['observations'][next_index:next_index+K]
            actual_next_states = np.array(actual_next_states).astype(np.float32)
            actual_next_tensor = torch.tensor(actual_next_states, dtype=torch.float32).to(state_pred_tensor.device)

            # Get model's predicted states for the next steps
            predicted_states = state_preds[i]

            # Compare each actual state with the model's prediction
            # Using a vectorized approach to compute the MSE for the entire sequence
            state_diff = F.mse_loss(predicted_states[:remaining_steps], actual_next_tensor[:remaining_steps])
            mean_reward_norms.append(state_diff)

            # optimum_point = sampled_trajectories[i][0]['optimum'][0:10]  # ← باید در هر traj ذخیره شده باشه
            # optimum_point = np.array(optimum_point, dtype=np.float32)
            # optimum_tensor = torch.tensor(optimum_point, dtype=torch.float32).to(state_pred_tensor.device)
            #
            # optimum_tensor_repeated = optimum_tensor.unsqueeze(0).repeat(K, 1)  # (K, 10)
            #
            # state_diff = F.mse_loss(state_pred_tensor[:K], optimum_tensor_repeated[:K])
            # mean_reward_norms.append(state_diff)

            # Calculate the mean MSE loss for all compared states
        loss = torch.stack(mean_reward_norms).mean()
        losses.append(loss.item())
        start_index += batch_size

    # Print average loss and standard deviation
    avg_loss = np.mean(losses) if losses else 0
    std_loss = np.std(losses) if losses else 0

    return avg_loss, std_loss