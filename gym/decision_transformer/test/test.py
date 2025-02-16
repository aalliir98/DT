import random

import ioh
import numpy as np
import torch


def normalize_trajectory_data(traj, fitness_values, global_mean, global_std, device):
    """
    Normalize trajectory states and fitness values together using global mean and standard deviation.

    Args:
        traj (torch.Tensor): Trajectory tensor of shape (batch_size, trajectory_length, state_dim).
        fitness_values (torch.Tensor): Fitness tensor of shape (batch_size, trajectory_length).
        global_mean (float): Global mean for all state and fitness values combined.
        global_std (float): Global standard deviation for all state and fitness values combined.
        device (torch.device): Device to use for computations.

    Returns:
        tuple: Normalized trajectory tensor and fitness tensor.
    """
    # Ensure inputs are on the correct device
    traj = traj.to(device)
    fitness_values = fitness_values.to(device)

    # Concatenate states and fitness values along the last dimension (axis 2)
    concatenated_data = torch.cat((traj, fitness_values.unsqueeze(-1)), dim=-1)

    # Normalize concatenated data (both states and fitness together)
    normalized_data = (concatenated_data - global_mean) / global_std

    # Split back into states and fitness values
    normalized_traj = normalized_data[:, :-1]  # All columns except the last (state part)
    normalized_fitness = normalized_data[:, -1]  # The last column (fitness part)

    return normalized_traj, normalized_fitness


def compute_rtg_seq(r_seq, optimal_reward):
    """
    Computes the returns-to-go (rtg_seq) by subtracting the last cell from the reward sequence.

    Args:
        r_seq (torch.Tensor): Tensor of rewards representing a sequence.
        optimal_reward (torch.Tensor): Optimal reward to subtract from.

    Returns:
        torch.Tensor: Computed returns-to-go sequence.
    """
    rtg_seq = optimal_reward - r_seq
    return rtg_seq


def evaluate_fitness(input_states, problem):
    """
    Evaluate fitness for each state in input_states using the provided problem.

    Args:
        input_states (torch.Tensor): Tensor of shape (batch_size, sequence_length, num_states, state_dim).
        problem (ioh.Problem): IOH problem object to evaluate fitness.

    Returns:
        torch.Tensor: Fitness values for each state.
    """
    seq_length, num_states, state_dim = input_states.shape
    fitness_results = []

    # Iterate over batch and sequence
    for b in range(1):
        for s in range(seq_length):
            current_states = input_states[s].cpu().numpy()  # (num_states, state_dim)
            # Evaluate fitness for each state
            fitness = [problem(state) for state in current_states]  # Calculate fitness for each 10-tuple
            fitness_results.append(min(fitness))

    # Convert to a tensor for easier manipulation
    return torch.tensor(fitness_results)  # Shape: (batch_size * seq_length, num_states)


def evaluate_fitness2(input_states, problem):
    """
    Evaluate fitness for each state in input_states using the provided problem.

    Args:
        input_states (np.ndarray): NumPy array of shape (batch_size, sequence_length).
        problem (ioh.Problem): IOH problem object to evaluate fitness.

    Returns:
        np.ndarray: Fitness values for each group of 10 states.
    """
    batch_size, _, seq_length = input_states.shape
    assert seq_length % 10 == 0, "Sequence length must be divisible by 10."

    fitness_results = []

    # Iterate over batch
    for b in range(batch_size):
        batch_fitness = []
        current_batch = input_states[b]  # Shape: (seq_length,)

        # Group the sequence into chunks of 10
        # grouped_states = current_batch.reshape(1, 10)  # Shape: (seq_length // 10, 10)
        grouped_states = current_batch.reshape(seq_length//10, 10)  # Shape: (seq_length // 10, 10)

        # Evaluate fitness for each group
        for group in grouped_states:
            fitness = problem(group.tolist())
            batch_fitness.append(fitness)  # Calculate fitness for the 10-tuple
        fitness_results.append(min(batch_fitness))

    # Convert to a NumPy array for easier manipulation
    return np.array(fitness_results)  # Shape: (batch_size, seq_length // 10)


# def denormalize(pred, mean, std):
#     return pred * std + mean

def test(model, global_state_mean, global_state_std,
         device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    # Load the saved model
    model_path = "D://uni_class//project//decision_transformer//gym//models//problem_1//model_iteration_6.pth"
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    # seed = 42
    # torch.manual_seed(None)
    # torch.cuda.manual_seed_all(None)
    batch_size = 64
    seq_len = 100
    max_len = seq_len

    for pr in range(1, 3):
        for ins in range(1, 401):
            for run in range(3):
                s, r, rtg, timesteps, mask, sampled_trajectories = [], [], [], [], [], []
                problem = ioh.get_problem(pr, instance=ins, dimension=10, problem_class=ioh.ProblemClass.BBOB)
                for _ in range(batch_size):
                    # rnd = random.randint(0, 1000)
                    # torch.manual_seed(rnd)
                    # torch.cuda.manual_seed_all(rnd)
                    # Randomly sample a trajectory (normalized)
                    traj = torch.randn(1, 10, 10)
                    input_rewards = evaluate_fitness(traj, problem)  # Compute fitness based on state
                    traj_len = len(input_rewards)
                    # traj, input_rewards = normalize_trajectory_data(traj, input_rewards, global_state_mean, global_state_std, device)
                    s_seq = traj.numpy()
                    r_seq = input_rewards.numpy()
                    t_seq = np.arange(0, len(r_seq))

                    # Compute returns to go
                    rtg_seq = compute_rtg_seq(torch.tensor(r_seq), problem.optimum.y).numpy()

                    # Calculate padding lengths
                    padding_before = 0
                    padding_after = max_len - padding_before - len(r_seq)

                    # Pad sequences (padding values don't matter as we'll mask them out)
                    s_seq = np.pad(s_seq, ((padding_before, padding_after), (0, 0), (0, 0)), mode='constant')
                    r_seq = np.pad(r_seq, (padding_before, padding_after), mode='constant')
                    t_seq = np.pad(t_seq, (padding_before, padding_after), mode='constant')
                    rtg_seq = np.pad(rtg_seq, (padding_before, padding_after), mode='constant')

                    # Create attention mask
                    mask_seq = np.zeros(max_len, dtype=np.float32)
                    mask_seq[padding_before:padding_before + traj_len] = 1  # Valid positions = 1

                    # Append to batch
                    s.append(s_seq)
                    r.append(r_seq)
                    rtg.append(rtg_seq)
                    timesteps.append(t_seq)
                    mask.append(mask_seq)

                # Convert to PyTorch tensors
                s = torch.tensor(np.array(s), dtype=torch.float32,
                                 device=device)  # (batch_size, max_len, num_states, state_dim)
                r = torch.tensor(np.array(r), dtype=torch.float32, device=device)  # (batch_size, max_len)
                rtg = torch.tensor(np.array(rtg), dtype=torch.float32, device=device)  # (batch_size, max_len)
                timesteps = torch.tensor(np.array(timesteps), dtype=torch.long, device=device)  # (batch_size, max_len)
                mask = torch.tensor(np.array(mask), dtype=torch.float32, device=device)  # (batch_size, max_len)
                l = 0
                # Iterate for max_iterations
                # while l < 100:
                for i in range(seq_len):
                    with torch.no_grad():
                        # torch.manual_seed(random.randint(0, 10000))
                        predicted_states_normalized, predicted_rewards_normalized = model(s, r, rtg, timesteps, mask)

                        current_steps = mask.sum(dim=1).long()
                        can_insert = current_steps < max_len

                        if can_insert.any():
                            # # Evaluate fitness based on denormalized states
                            new_rewards = evaluate_fitness2(predicted_states_normalized.cpu().numpy(), problem)
                            rtg_new = compute_rtg_seq(torch.tensor(new_rewards, dtype=torch.float32, device=device),
                                                      problem.optimum.y)
                            # if rtg_new[0] > rtg[0][l]:
                            #     l += 1
                            insert_positions = current_steps[can_insert]
                            batch_indices = torch.nonzero(can_insert).squeeze(1)

                            # Insert normalized predictions back into s and r
                            s[batch_indices, insert_positions, :] = predicted_states_normalized[can_insert].view(batch_size,10, 10)
                            # r[batch_indices, insert_positions] = torch.tensor(new_rewards, dtype=torch.float32,
                            #                                                   device=device)
                            r[batch_indices, insert_positions] = predicted_rewards_normalized[can_insert].view(batch_size,)

                            # Denormalize predictions for fitness evaluation
                            # predicted_states_denorm = denormalize(predicted_states_normalized[can_insert], global_state_mean, global_state_std)
                            # predicted_rewards_denorm = denormalize(predicted_rewards_normalized[can_insert], global_state_mean, global_state_std)

                            # Evaluate fitness based on denormalized states
                            new_rewards = evaluate_fitness2(predicted_states_normalized.cpu().numpy(), problem)

                            # Compute normalized rtg_new
                            rtg_new = compute_rtg_seq(torch.tensor(new_rewards, dtype=torch.float32, device=device),
                                                      problem.optimum.y)
                            # print(rtg_new)
                            # rtg_new_normalized = denormalize(rtg_new, (0 - global_state_mean) / global_state_std, 1 / global_state_std)  # Assuming RTG was computed as (optimum - rewards)

                            # Update rtg
                            rtg[batch_indices, insert_positions] = rtg_new.view(-1)

                            # Update timesteps
                            timesteps[batch_indices, insert_positions] = timesteps[
                                                                             batch_indices, insert_positions - 1] + 1

                            # Update mask
                            mask[batch_indices, insert_positions] = 1
                            # else:
                            #     while
                            #         noise = torch.randn_like(s[0, l, :]) * 0.5
                            #         noisy_state = s[0, l, :] + noise
                            #         noisy_rewards = evaluate_fitness2(noisy_state.view(1, 1, 10), problem)
                            #         r[0, l] = torch.tensor(new_rewards, dtype=torch.float32,
                            #                                device=device)
                            #         rtg_new = compute_rtg_seq(torch.tensor(noisy_rewards, dtype=torch.float32, device=device),
                            #                                   problem.optimum.y)
                            #         rtg[0, l] = rtg_new.view(-1)

                print(
                    f"problem {pr}, instance {ins}, run {run + 1}: model predicted: {min(new_rewards)}, optimum: {problem.optimum.y}")
            print("=" * 80)
