import random
import re

import ioh
import numpy as np
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm

from decision_transformer.models.decision_transformer import DecisionTransformer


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
    rtg_seq = optimal_reward[0][-1] - r_seq
    return rtg_seq


def compute_rtg_seq2(r_seq, prob_ins, batch_size):
    """
    Computes the returns-to-go (rtg_seq) by subtracting the last cell from the reward sequence.

    Args:
        r_seq (torch.Tensor): Tensor of rewards representing a sequence.
        optimal_reward (torch.Tensor): Optimal reward to subtract from.

    Returns:
        torch.Tensor: Computed returns-to-go sequence.
    """
    rtg_seq = []
    for i in range(batch_size):
        problem = ioh.get_problem(prob_ins[i][0], prob_ins[i][1], dimension=10, problem_class=ioh.ProblemClass.BBOB)
        rtg_seq.append(problem.optimum.y - r_seq[i].item())
    return torch.tensor(np.array(rtg_seq), dtype=torch.float32, device="cuda")


def evaluate_fitness(input_states, problem):
    """
    Evaluate fitness for each state in input_states using the provided problem.

    Args:
        input_states (torch.Tensor): Tensor of shape (batch_size, sequence_length, num_states, state_dim).
        problem (ioh.Problem): IOH problem object to evaluate fitness.

    Returns:
        torch.Tensor: Fitness values for each state.
    """
    # seq_length, num_states, state_dim = input_states.shape
    # fitness_results = []
    #
    # # Iterate over batch and sequence
    # for b in range(1):
    #     for s in range(seq_length):
    #         current_states = input_states[s].cpu().numpy()  # (num_states, state_dim)
    #         # Evaluate fitness for each state
    #         fitness = [problem(state) for state in current_states]  # Calculate fitness for each 10-tuple
    #         fitness_results.append(min(fitness))

    # Convert to a tensor for easier manipulation
    return torch.tensor(problem(input_states.cpu().numpy()))  # Shape: (batch_size * seq_length, num_states)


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
        grouped_states = current_batch.reshape(1, 10)  # Shape: (seq_length // 10, 10)

        # Evaluate fitness for each group
        for group in grouped_states:
            fitness = problem(group.tolist())
            batch_fitness.append(fitness)  # Calculate fitness for the 10-tuple
        fitness_results.append(min(batch_fitness))

    # Convert to a NumPy array for easier manipulation
    return np.array(fitness_results)  # Shape: (batch_size, seq_length // 10)


def evaluate_fitness3(input_states, pr_ins):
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
        grouped_states = current_batch.reshape(1, 10)  # Shape: (seq_length // 10, 10)
        problem = ioh.get_problem(pr_ins[b][0], pr_ins[b][1], dimension=10, problem_class=ioh.ProblemClass.BBOB)
        # Evaluate fitness for each group
        for group in grouped_states:
            fitness = problem(group.tolist())
            batch_fitness.append(fitness)  # Calculate fitness for the 10-tuple
        fitness_results.append(min(batch_fitness))

    # Convert to a NumPy array for easier manipulation
    return np.array(fitness_results)  # Shape: (batch_size, seq_length // 10)


# def denormalize(pred, mean, std):
#     return pred * std + mean

def test(model, global_state_mean, global_state_std, proj_dir,
         device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    # Load the saved model
    model_path = f"{proj_dir}/models_problem4/model_iteration_5.pth"
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    # seed = 42
    # torch.manual_seed(None)
    # torch.cuda.manual_seed_all(None)
    batch_size = 64
    seq_len = 100
    max_len = seq_len

    for pr in range(4, 5):
        for ins in range(1, 401):
            for run in range(3):
                s, r, rtg, timesteps, mask, sampled_trajectories = [], [], [], [], [], []
                problem = ioh.get_problem(pr, instance=ins, dimension=10, problem_class=ioh.ProblemClass.BBOB)
                for _ in range(batch_size):
                    # torch.manual_seed(random.randint(0, 1000))
                    # torch.cuda.manual_seed_all(random.randint(0, 1000))

                    # Randomly sample a trajectory (normalized)
                    traj = torch.randn(1, 10)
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

                    # Pad sequences
                    s_seq = np.pad(s_seq, ((padding_before, padding_after), (0, 0)), mode='constant')
                    r_seq = np.pad(r_seq, (padding_before, padding_after), mode='constant')
                    t_seq = np.pad(t_seq, (padding_before, padding_after), mode='constant')
                    rtg_seq = np.pad(rtg_seq, (padding_before, padding_after), mode='constant')

                    # Create attention mask
                    mask_seq = np.zeros(max_len, dtype=np.float32)
                    mask_seq[padding_before:padding_before + traj_len] = 1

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
                            s[batch_indices, insert_positions, :] = predicted_states_normalized[can_insert].view(-1,
                                                                                                                 10)
                            r[batch_indices, insert_positions] = torch.tensor(new_rewards, dtype=torch.float32,
                                                                              device=device)
                            # r[batch_indices, insert_positions] = predicted_rewards_normalized[can_insert].view(-1)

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


def extract_problem_details(file_paths):
    """
    Extracts problem type (DE or PSO), problem number, and iteration number from file paths.

    Parameters:
    file_paths (list): List of file paths to process.

    Returns:
    list: A list of tuples containing (file_path, problem_type, problem_number, iteration_number).
    """
    # Regular expression pattern to extract problem number and iteration number
    pattern = r"models_problem(?:_DE_)?(\d+)\\model_iteration_(\d+)\.pth"
    extracted_data = []

    for file_path in file_paths:
        match = re.search(pattern, file_path)
        if match:
            problem_number = int(match.group(1))  # Extract problem number
            iteration_number = int(match.group(2))  # Extract iteration number

            # Determine the problem type (DE or PSO)
            if "models_problem_DE" in file_path:
                problem_type = "DE"
            else:
                problem_type = "PSO"  # If neither DE nor PSO is found

            # Append extracted details to the result list
            extracted_data.append((file_path, problem_type, problem_number, iteration_number))

    return extracted_data


def clean_log_dir(path):
    """
    Removes 'model_iteration_*.pth' from the given path.

    Args:
        path (str): The file path that may contain 'model_iteration_*.pth'.

    Returns:
        str: The cleaned path without 'model_iteration_*.pth'.
    """
    # Regex pattern to detect 'model_iteration_<number>.pth'
    pattern = r"\\model_iteration_\d+\.pth"

    # Remove matching part from the path
    cleaned_path = re.sub(pattern, "", path)

    return cleaned_path


def test2(proj_dir, variant, op,
          device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    from experiment import extract_trajectories_with_train_stats
    model = DecisionTransformer(
        state_dim=10,
        max_length=variant['K'],
        max_ep_len=variant['K'],
        n_head=variant['n_head'],
        hidden_size=variant['embed_dim'],
        n_layer=variant['n_layer'],
        n_inner=4 * variant['embed_dim'],
        activation_function=variant['activation_function'],
        n_positions=1024,
        resid_pdrop=variant['dropout'],
        attn_pdrop=variant['dropout'],
    ).to(torch.device(device))

    # Extract problem details
    extracted_info = extract_problem_details(op)
    for path, problem_type, problem_num, iteration in extracted_info:
        models = []
        from data.generating_data.generate import generate_data
        cleaned_path = clean_log_dir(path)
        generate_data(problem_num, f"{cleaned_path}/", num_runs=30)
        test_trajectories, _, _ = extract_trajectories_with_train_stats(
            zip_folder=f"{cleaned_path}/data/{problem_num}/test_2", device=device)

        # Load the saved model
        model_path = path
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        batch_size = variant['batch_size']
        seq_len = 100
        max_len = seq_len
        start_index = 0
        losses = []
        num_itr = int(len(test_trajectories) // batch_size) if int(len(test_trajectories) // batch_size) > 0 else 0

        for batch_index, _ in enumerate(tqdm(range(num_itr), desc=f"Testing Iteration ")):
            if start_index + batch_size >= len(test_trajectories):
                break
            s, r, rtg, timesteps, mask, pr_ins = create_test_trajectories(test_trajectories, device=device,
                                                                          start=start_index,
                                                                          end=start_index + batch_size)

            for i in range(seq_len):
                with torch.no_grad():
                    # torch.manual_seed(random.randint(0, 10000))
                    predicted_states_normalized, predicted_rewards_normalized = model(s, r, rtg, timesteps, mask)

                    current_steps = mask.sum(dim=1).long()
                    can_insert = current_steps < max_len

                    if can_insert.any():
                        # # Evaluate fitness based on denormalized states
                        new_rewards = evaluate_fitness3(predicted_states_normalized.cpu().numpy(), pr_ins)

                        insert_positions = current_steps[can_insert]
                        batch_indices = torch.nonzero(can_insert).squeeze(1)

                        # Insert normalized predictions back into s and r
                        s[batch_indices, insert_positions, :] = predicted_states_normalized[can_insert].view(-1,
                                                                                                             10)
                        r[batch_indices, insert_positions] = torch.tensor(new_rewards, dtype=torch.float32,
                                                                          device=device)
                        # r[batch_indices, insert_positions] = predicted_rewards_normalized[can_insert].view(-1)

                        # Denormalize predictions for fitness evaluation
                        # predicted_states_denorm = denormalize(predicted_states_normalized[can_insert], global_state_mean, global_state_std)
                        # predicted_rewards_denorm = denormalize(predicted_rewards_normalized[can_insert], global_state_mean, global_state_std)

                        # Evaluate fitness based on denormalized states
                        # new_rewards = evaluate_fitness2(predicted_states_normalized.cpu().numpy(), problem)

                        # Compute normalized rtg_new
                        rtg_new = compute_rtg_seq2(torch.tensor(new_rewards, dtype=torch.float32, device=device),
                                                   prob_ins=pr_ins, batch_size=batch_size)
                        # print(rtg_new)
                        # rtg_new_normalized = denormalize(rtg_new, (0 - global_state_mean) / global_state_std, 1 / global_state_std)  # Assuming RTG was computed as (optimum - rewards)

                        # Update rtg
                        rtg[batch_indices, insert_positions] = rtg_new

                        # Update timesteps
                        timesteps[batch_indices, insert_positions] = timesteps[
                                                                         batch_indices, insert_positions - 1] + 1

                        # Update mask
                        mask[batch_indices, insert_positions] = 1

            observations = np.array([item['observations'] for item in
                                     test_trajectories[start_index: start_index + batch_size]])
            observations_tensor = torch.tensor(observations, dtype=torch.float32, device=s.device)
            # Clip the observations_tensor to match the size of s
            if s.size(0) > observations_tensor.size(0):
                s = s[:observations_tensor.size(0)]

            differences = (s - observations_tensor) ** 2
            squared_sum = torch.sum(differences, dim=2)  # Shape: [64, 100]
            squared_sum_sequence = torch.sum(squared_sum, dim=1) / 1000  # Shape: [64]
            # mean_distance_state = torch.mean(torch.abs(differences))
            losses.append(squared_sum_sequence)
            start_index += batch_size

        # After the loop finishes
        combined_losses = torch.cat(losses, dim=0)  # Combine tensors along batch dimension
        # state_distances = torch.tensor([loss[1] for loss in losses])  # Extract mean_distance_state for all batches

        # Compute the mean for each distance metric
        mean_all = torch.mean(combined_losses).item()
        # mean_state = torch.mean(state_distances).item()
        models.append(mean_all)
        # Print the means

        print(f"Mean Distance (All): {mean_all}")
        # print(f"Mean Distance (State): {mean_state}")

        # Convert models list to separate arrays for plotting
        # mean_all_distances = [model[0] for model in models]  # Extract Mean Distance (All)
        # mean_state_distances = [model[1] for model in models]  # Extract Mean Distance (State)

        output_file = f"{cleaned_path}/test2.txt"

        # Open the file in write mode
        with open(output_file, 'w') as file:
            for model_num, mean_loss in enumerate(models):
                # Write the mean loss for each model
                file.write(f"Model {model_num}: Mean Loss = {mean_loss}\n")

        # Plot the results
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(models)), models, label='Mean Distance (All)', marker='o')
        # plt.plot(range(len(mean_state_distances)), mean_state_distances, label='Mean Distance (State)', marker='x')
        plt.xlabel('Model Number')
        plt.ylabel('Mean Distance')
        plt.title(f'Mean Distances for Problem {problem_num}')
        plt.legend()
        plt.grid()
        # Save the plot to the specified path
        plt.savefig(f"{cleaned_path}/test_2")


def test3(proj_dir, variant, op,
          device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    from experiment import extract_trajectories_with_train_stats
    model = DecisionTransformer(
        state_dim=10,
        max_length=variant['K'],
        max_ep_len=variant['K'],
        n_head=variant['n_head'],
        hidden_size=variant['embed_dim'],
        n_layer=variant['n_layer'],
        n_inner=4 * variant['embed_dim'],
        activation_function=variant['activation_function'],
        n_positions=1024,
        resid_pdrop=variant['dropout'],
        attn_pdrop=variant['dropout'],
    ).to(torch.device(device))

    # Extract problem details
    extracted_info = extract_problem_details(op)
    for path, problem_type, problem_num, iteration in extracted_info:
        models = []
        from data.generating_data.generate import generate_data
        cleaned_path = clean_log_dir(path)
        generate_data(problem_num, f"{cleaned_path}/", num_runs=30)
        test_trajectories, _, _ = extract_trajectories_with_train_stats(
            zip_folder=f"{cleaned_path}/data/{problem_num}/test_2", device=device)

        # Load the saved model
        model_path = path
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        batch_size = variant['batch_size']
        seq_len = 100
        max_len = seq_len
        start_index = 0
        losses = []
        num_itr = int(len(test_trajectories) // batch_size) if int(len(test_trajectories) // batch_size) > 0 else 0

        for batch_index, _ in enumerate(tqdm(range(num_itr), desc=f"Testing Iteration ")):
            if start_index + batch_size >= len(test_trajectories):
                break
            s, r, rtg, timesteps, mask, pr_ins = create_test_trajectories(test_trajectories, device=device,
                                                                          start=start_index,
                                                                          end=start_index + batch_size)
            # Initialize a tensor to store distances (64 sequences x 100 steps)
            all_distances = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=s.device)
            for i in range(seq_len):
                with torch.no_grad():
                    # The model predicts states and rewards
                    predicted_states_normalized, predicted_rewards_normalized = model(s, r, rtg, timesteps, mask)

                    # Identify positions where states can be inserted
                    current_steps = mask.sum(dim=1).long()
                    can_insert = current_steps < max_len

                    if can_insert.any():
                        # Extract the real states and rewards from test_trajectories
                        real_states = torch.tensor(
                            np.array([item['observations'] for item in
                                      test_trajectories[start_index:start_index + batch_size]]),
                            dtype=torch.float32, device=s.device
                        )
                        real_rewards = torch.tensor(
                            np.array([item['rewards'] for item in
                                      test_trajectories[start_index:start_index + batch_size]]),
                            dtype=torch.float32, device=s.device
                        )

                        insert_positions = current_steps[can_insert]
                        batch_indices = torch.nonzero(can_insert).squeeze(1)

                        real_states = real_states[batch_indices, insert_positions,
                                      :]  # Match dimensions with insertion positions
                        real_rewards = real_rewards[batch_indices, insert_positions]  # Match dimensions for rewards

                        # Compute the distance (absolute difference) between predicted and real states
                        distances = (predicted_states_normalized[can_insert].reshape(batch_size, 10) - real_states) ** 2

                        # Sum distances along the second dimension (size 10)
                        summed_distances = distances.sum(dim=1) / 10

                        # Store the distances in the corresponding sequence and time step
                        for batch_idx, position in zip(batch_indices, insert_positions):
                            all_distances[batch_idx, position] = summed_distances[batch_idx]

                        # Use real rewards to compute RTG
                        rtg_new = compute_rtg_seq2(real_rewards, prob_ins=pr_ins, batch_size=batch_size)
                        rtg[batch_indices, insert_positions] = rtg_new

                        # Insert the real states into `s` instead of the predicted states
                        s[batch_indices, insert_positions, :] = real_states
                        r[batch_indices, insert_positions] = real_rewards

                        # Update timesteps and mask
                        timesteps[batch_indices, insert_positions] = timesteps[
                                                                         batch_indices, insert_positions - 1] + 1
                        mask[batch_indices, insert_positions] = 1
            losses.append(torch.sum(all_distances, dim=1) / 1000)
            start_index += batch_size

        # `all_distances` now contains distances for all 64 sequences and 100 time steps
        combined_losses = torch.cat(losses, dim=0)  # Combine tensors along batch dimension
        mean_loss = torch.mean(combined_losses).item()
        models.append(mean_loss)
        # print(f"mean_loss for model {model_num}: {mean_loss}")

        # After the loop finishes
        # all_distances = torch.tensor([loss[0] for loss in losses])  # Extract mean_distance_all for all batches
        # state_distances = torch.tensor([loss[1] for loss in losses])  # Extract mean_distance_state for all batches

        # Compute the mean for each distance metric
        # mean_all = torch.mean(all_distances).item()
        # # mean_state = torch.mean(state_distances).item()
        # models.append([mean_all])
        # # Print the means
        # print(f"Mean Distance (State): {mean_state}")

        # Convert models list to separate arrays for plotting
        # mean_all_distances = [model[0] for model in models]  # Extract Mean Distance (All)
        # mean_state_distances = [model[1] for model in models]  # Extract Mean Distance (State)

        # Create a file path for saving the text data
        output_file = f"{cleaned_path}/test3.txt"

        # Open the file in write mode
        with open(output_file, 'w') as file:
            for model_num, mean_loss in enumerate(models):
                # Write the mean loss for each model
                file.write(f"Model {model_num}: Mean Loss = {mean_loss}\n")
        # Plot the results
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(models)), models, label='Mean Distance (All)', marker='o')
        # plt.plot(range(len(mean_state_distances)), mean_state_distances, label='Mean Distance (State)', marker='x')
        plt.xlabel('Model Number')
        plt.ylabel('Mean Distance')
        plt.title(f'Mean Distances for Problem {problem_num}')
        plt.legend()
        plt.grid()
        # Save the plot to the specified path
        plt.savefig(f"{cleaned_path}/test_3")


def create_test_trajectories(test_trajectories, start, device, end):
    s, r, rtg, timesteps, mask, pr_ins = [], [], [], [], [], []
    for i in range(start, end):
        traj = test_trajectories[i]
        traj_len = len(traj['rewards'])
        seq_length = 1
        start_idx = 0
        end_idx = min(start_idx + seq_length, traj_len - 1)  # Ensure it doesn't exceed the trajectory length
        s_seq = traj['observations'][start_idx:end_idx]  # Shape: (seq_len, num_states_per_NFE, state_dim)
        r_seq = traj['rewards'][start_idx:end_idx]  # Shape: (seq_len,)
        t_seq = np.arange(start_idx, end_idx)  # Sequence timesteps

        # Compute returns to go
        rtg_seq = compute_rtg_seq(r_seq, traj['optimum'])

        # Calculate padding lengths
        padding_before = start_idx
        padding_after = traj_len - padding_before - len(r_seq)

        # Pad sequences (padding values don't matter as we'll mask them out)
        s_seq = np.pad(s_seq, ((padding_before, padding_after), (0, 0)), mode='constant')
        r_seq = np.pad(r_seq, (padding_before, padding_after), mode='constant')
        t_seq = np.pad(t_seq, (padding_before, padding_after), mode='constant')
        rtg_seq = np.pad(rtg_seq, (padding_before, padding_after), mode='constant')

        # Create attention mask
        mask_seq = np.zeros(traj_len, dtype=np.float32)
        mask_seq[padding_before:padding_before + seq_length] = 1  # Valid positions = 1
        # Append to batch
        s.append(s_seq)
        r.append(r_seq)
        rtg.append(rtg_seq)
        timesteps.append(t_seq)
        mask.append(mask_seq)
        pr_ins.append([traj['problem'], traj['instance']])
        # Convert to PyTorch tensors
    s = torch.tensor(np.array(s), dtype=torch.float32,
                     device=device)  # (batch_size, max_len, num_states, state_dim)
    r = torch.tensor(np.array(r), dtype=torch.float32, device=device)  # (batch_size, max_len)
    rtg = torch.tensor(np.array(rtg), dtype=torch.float32, device=device)  # (batch_size, max_len)
    timesteps = torch.tensor(np.array(timesteps), dtype=torch.long, device=device)  # (batch_size, max_len)
    mask = torch.tensor(np.array(mask), dtype=torch.float32, device=device)  # (batch_size, max_len)

    return s, r, rtg, timesteps, mask, pr_ins
