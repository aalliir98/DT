import csv
import re

import ioh
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import os
import torch
import pickle

from Problems import  MassSpringPIDProblem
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
    rtg_seq = optimal_reward - r_seq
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
    batch_size, seq_length = input_states.shape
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

# بالای فایل (بعد از import-ها) بگذار
# def normalize_window(raw_states, mask, train_mean, train_std):
#     """
#     raw_states : (B,K,10)  در مختصات اصلی
#     mask       : (B,K)     1=معتبر
#     برگرداندن:
#         norm_states (B,K,10)
#         win_mean    (B,10)
#     """
#     valid_cnt = mask.sum(dim=1, keepdim=True)  # (B,1)
#     win_sum = (raw_states * mask.unsqueeze(-1)).sum(dim=1)  # (B,10)
#     win_mean = win_sum / (valid_cnt + 1e-8)  # (B,10)
#     norm = (raw_states - win_mean.unsqueeze(1) - train_mean) / (train_std + 1e-6)
#     norm = norm * mask.unsqueeze(-1)  # پد صفر بماند
#     return norm, win_mean


# def window_mean(states, mask):
#     """
#     states : (B, K, 10)  | mask : (B, K)
#     خروجی  : (B, 10)      میانگین فقط روی سلول‌های معتبر پنجره
#     """
#     s = (states * mask.unsqueeze(-1)).sum(dim=1)
#     c = mask.sum(dim=1, keepdim=True) + 1e-8
#     return s / c  # (B,10)


def denorm_batch(norm_state, train_mean, train_std):
    """
    norm_state : (B, 10)   خروجی مدل
    win_mean   : (B, 10)   ⬅️ همان میانگین پنجرۀ فعلی
    """
    return norm_state * train_std + train_mean


def test_all_models(model, proj_dir, K, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    models_root = os.path.join(proj_dir, "models")
    model_dirs = [
        d for d in os.listdir(models_root)
        if os.path.isdir(os.path.join(models_root, d)) and d.endswith(f'_{K}')
    ]

    best_score = float('inf')
    best_model_name = None

    for model_dir in model_dirs:
        model_path = os.path.join(models_root, model_dir, "model_iteration_3.pth")
        stats_path = os.path.join(models_root, model_dir, "train_stats.pkl")

        if not os.path.exists(model_path) or not os.path.exists(stats_path):
            print(f"❌ Skipping {model_dir} (missing model or train_stats.pkl)")
            continue

        # Load model weights
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        # Load train stats for this specific model
        with open(stats_path, 'rb') as f:
            train_stats = pickle.load(f)
        train_mean = torch.tensor(train_stats['mean'], device=device)
        train_std = torch.tensor(train_stats['std'], device=device)

        # Call original test function
        score = test(model, train_mean, train_std, proj_dir,model_dir, device)

        print(f"✅ Model {model_dir} scored: {score:.4f}")
        print("-" * 60)

        if score < best_score:
            best_score = score
            best_model_name = model_dir

    print("\n" + "=" * 60)
    print(f"🏆 Best model: {best_model_name} with score: {best_score:.4f}")
    return best_model_name, best_score


def test(model, global_state_mean, global_state_std, proj_dir, model_dir,
         device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    # train_stats = pickle.load(open(f'{proj_dir}/models/models_problem_PSO_1_50/train_stats.pkl', 'rb'))
    # train_mean = torch.tensor(train_stats['mean'], device=device)  # (10,)
    # train_std = torch.tensor(train_stats['std'], device=device)
    train_mean = global_state_mean
    train_std = global_state_std

    # Load the saved model
    # model_path = f"{proj_dir}/models/models_problem_PSO_1_50/model_iteration_3.pth"
    # checkpoint = torch.load(model_path, map_location=device)
    # model.load_state_dict(checkpoint['model_state_dict'])
    # model.eval()
    min_rewards = []
    # seed = 42
    # torch.manual_seed(None)
    # torch.cuda.manual_seed_all(None)

    csv_path = os.path.join(proj_dir, f"model_on_msp{model_dir}.csv")
    # اگر فایل وجود نداشت، هدر رو اضافه کن
    if not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["massSpringPid reward", "nfe"])
    batch_size = 64
    seq_len = 100
    max_len = seq_len
    K = 50
    for pr in range(1, 2):
        for ins in range(1, 2):
            for run in range(1):
                s, r, rtg, timesteps, mask, sampled_trajectories, x0_raw_seq = [], [], [], [], [], [], []

                problem = MassSpringPIDProblem()
                for _ in range(batch_size):
                    # torch.manual_seed(random.randint(0, 1000))
                    # torch.cuda.manual_seed_all(random.randint(0, 1000))

                    # Randomly sample a trajectory (normalized)
                    # mean = random.uniform(-5, 5)  # میانگین تصادفی بین -5 تا 5
                    # std = random.uniform(0.5, 2.0)  # انحراف معیار تصادفی بین 0.5 تا 2
                    # traj = mean + std * torch.randn(1, 10)
                    # shift = np.random.uniform(-15, 15, (1, 10))
                    # scale = np.random.uniform(0.5, 5, (1, 10))
                    # traj = torch.tensor(shift + scale*np.random.randn(1,10),dtype=torch.float32,device=device)
                    traj = torch.rand(1, 10)
                    x0_raw = traj.clone().detach().to(device)  # چون فقط یک نقطه داریم
                    traj = traj.to(device)
                    # win_mu0 = traj  # چون فقط یک عضویّت داریم

                    # x_rel = traj - x0_raw  # مختصات نسبی
                    x_norm = (x0_raw - train_mean) / (train_std + 1e-6)

                    input_rewards = evaluate_fitness(traj, problem)  # Compute fitness based on state
                    input_rewards = torch.tensor([input_rewards], dtype=torch.float32)
                    traj_len = len(input_rewards)
                    # traj, input_rewards = normalize_trajectory_data(traj, input_rewards, global_state_mean, global_state_std, device)
                    s_seq = x_norm.cpu().numpy()
                    r_seq = input_rewards.numpy()
                    t_seq = np.arange(1, len(r_seq) + 1)

                    # Compute returns to go
                    rtg_seq = compute_rtg_seq(torch.tensor(r_seq), problem.optimum.y).numpy()
                    # rtg_seq = r_seq * -1

                    # Calculate padding lengths
                    padding_before = K - 1
                    # padding_after = traj_len - padding_before - len(r_seq)
                    padding_after = 0

                    # Pad sequences (padding values don't matter as we'll mask them out)
                    s_seq = np.pad(s_seq, ((padding_before, 0), (0, 0)), mode='constant', constant_values=0)
                    s_raw_seq = np.pad(traj.cpu().numpy(), ((padding_before, 0), (0, 0)), mode='constant',
                                       constant_values=0)
                    r_seq = np.pad(r_seq, (padding_before, 0), mode='constant', constant_values=0)
                    t_seq = np.pad(t_seq, (padding_before, 0), mode='constant', constant_values=0)
                    rtg_seq = np.pad(rtg_seq, (padding_before, 0), mode='constant', constant_values=0)

                    # Create attention mask
                    mask_seq = np.zeros(K, dtype=np.float32)
                    mask_seq[K - 1:K] = 1  # Valid positions = 1

                    # Append to batch
                    s.append(s_seq)
                    x0_raw_seq.append(x0_raw)
                    r.append(r_seq)
                    rtg.append(rtg_seq)
                    timesteps.append(t_seq)
                    mask.append(mask_seq)

                # Convert to PyTorch tensors
                s = torch.tensor(np.array(s), dtype=torch.float32,
                                 device=device)  # (batch_size, max_len, num_states, state_dim)
                x0_raw_seq = torch.tensor(
                    np.array([x.cpu().numpy() for x in x0_raw_seq]),
                    dtype=torch.float32,
                    device=device
                )
                r = torch.tensor(np.array(r), dtype=torch.float32, device=device)  # (batch_size, max_len)
                rtg = torch.tensor(np.array(rtg), dtype=torch.float32, device=device)  # (batch_size, max_len)
                timesteps = torch.tensor(np.array(timesteps), dtype=torch.long, device=device)  # (batch_size, max_len)
                mask = torch.tensor(np.array(mask), dtype=torch.float32, device=device)  # (batch_size, max_len)
                l = 0
                # Iterate for max_iterations
                # while l < 100:
                for i in range(seq_len - 1):
                    with torch.no_grad():
                        predicted_states_normalized, predicted_rewards_normalized = model(s, r, rtg, timesteps, mask)
                        predicted_states_normalized = predicted_states_normalized[:, 0]
                        current_steps = mask.sum(dim=1).long()
                        can_insert = current_steps < max_len
                        # win_mean = window_mean(s_raw, mask)
                        if can_insert.any():
                            # Evaluate fitness based on denormalized states
                            pred_raw = denorm_batch(predicted_states_normalized, train_mean, train_std)
                            # pred_raw = pred_rel + x0_raw_seq.squeeze(1)  # بازگشت به مختصات مطلق
                            new_rewards = evaluate_fitness2(pred_raw, problem)
                            rtg_new = compute_rtg_seq(torch.tensor(new_rewards, dtype=torch.float32, device=device),
                                                      problem.optimum.y)
                            # rtg_new = new_rewards * -1
                            with open(csv_path, mode="a", newline="") as f:
                                writer = csv.writer(f)
                                writer.writerow([new_rewards[0], i*10])

                            insert_positions = current_steps[can_insert]
                            batch_indices = torch.nonzero(can_insert).squeeze(1)

                            # Roll the sequences one step backward to make room for the new state
                            s[batch_indices] = torch.roll(s[batch_indices], shifts=-1, dims=1)
                            # s_raw[batch_indices] = torch.roll(s_raw[batch_indices], shifts=-1, dims=1)
                            r[batch_indices] = torch.roll(r[batch_indices], shifts=-1, dims=1)
                            rtg[batch_indices] = torch.roll(rtg[batch_indices], shifts=-1, dims=1)
                            timesteps[batch_indices] = torch.roll(timesteps[batch_indices], shifts=-1, dims=1)
                            mask[batch_indices] = torch.roll(mask[batch_indices], shifts=-1, dims=1)

                            # Insert the new predicted state and reward at the last position of the sequences
                            s[batch_indices, -1] = predicted_states_normalized[can_insert].view(-1, 10)
                            # s_raw[batch_indices, -1] = pred_raw[can_insert].view(-1, 10)
                            r[batch_indices, -1] = torch.tensor(new_rewards, dtype=torch.float32,
                                                                device=device)
                            rtg[batch_indices, -1] = rtg_new.view(-1)
                            # rtg[batch_indices, -1] = torch.tensor(rtg_new, dtype=rtg.dtype, device=rtg.device)
                            timesteps[batch_indices, -1] = timesteps[batch_indices, -2] + 1
                            mask[batch_indices, -1] = 1
                            # win_mean = window_mean(s_raw, mask)  # (B,10)
                            # s, _ = normalize_window(s_raw, mask, train_mean, train_std)
                            # Optionally: You can apply a denormalization step here for fitness evaluation if needed
                            # predicted_states_denorm = denormalize(predicted_states_normalized[can_insert], global_state_mean, global_state_std)
                            # predicted_rewards_denorm = denormalize(predicted_rewards_normalized[can_insert], global_state_mean, global_state_std)

                            # # Evaluate fitness based on denormalized states (if required)
                            # new_rewards = evaluate_fitness2(predicted_states_normalized.cpu().numpy(), problem)
                            #
                            # # Compute normalized rtg_new
                            # rtg_new = compute_rtg_seq(torch.tensor(new_rewards, dtype=torch.float32, device=device),
                            #                           problem.optimum.y)
                            #
                            # # Update rtg
                            # rtg[batch_indices, insert_positions] = rtg_new.view(-1)
                            #
                            # # Update timesteps
                            # timesteps[batch_indices, insert_positions] = timesteps[
                            #                                                  batch_indices, insert_positions - 1] + 1
                            #
                            # # Update mask
                            # mask[batch_indices, insert_positions] = 1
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

                # print(
                #     f"problem {pr}, instance {ins}, run {run + 1}: model predicted: {min(new_rewards)}, optimum: {problem.optimum.y}")
                min_rewards.append(min(new_rewards))

                min_idx = int(np.argmin(new_rewards))  # یا torch.argmin(new_rewards).item()

                # گرفتن ستون متناظر از r
                # r شکلش (batch_size, max_len) هست
                reward_column = r[min_idx].detach().cpu().numpy().tolist()

                # نوشتن در CSV
                csv_path = os.path.join(proj_dir, "results.csv")
                if not os.path.exists(csv_path):
                    with open(csv_path, mode="w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([f"reward_step_{j}" for j in range(len(reward_column))])

                with open(csv_path, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(reward_column)
            # print("=" * 80)
    return float(np.mean(min_rewards))


def extract_problem_details(file_paths):
    """
    Extracts problem type (DE or PSO), problem number, and iteration number from file paths.

    Parameters:
    file_paths (list): List of file paths to process.

    Returns:
    list: A list of tuples containing (file_path, problem_type, problem_number, iteration_number).
    """
    # Regular expression pattern to extract problem number and iteration number
    pattern = r'models_problem_(\w+)_([0-9]+)_([0-9]+)'
    extracted_data = []

    for file_path in file_paths:
        match = re.search(pattern, file_path)
        if match:
            algorithm = match.group(1)  # Extract algo
            problem_number = int(match.group(2))  # Extract problem number
            k = int(match.group(3))  # Extract problem number

            # Append extracted details to the result list
            extracted_data.append((file_path, algorithm, problem_number, k))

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
    pattern2 = r"/model_iteration_\d+\.pth"

    # Remove matching part from the path
    cleaned_path = re.sub(pattern, "", path)
    if cleaned_path == path:
        cleaned_path = re.sub(pattern2, "", path)

    return cleaned_path


def test2(proj_dir, variant, op, iteration_algo,
          device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    from experiment import extract_trajectories_with_train_stats
    model = DecisionTransformer(
        state_dim=10,
        max_length=variant['K'],
        max_ep_len=iteration_algo,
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
    for path, algorithm, problem, k in extracted_info:
        models = []
        from data.generating_data.generate import generate_data
        cleaned_path = clean_log_dir(path)
        # generate_data(problem_num, f"{cleaned_path}/", num_runs=30)
        # test_trajectories, _, _ = extract_trajectories_with_train_stats(
        #     zip_folder=f"{cleaned_path}/data/{problem_num}/test_2", device=device)
        with open(f'{proj_dir}/data/{algorithm}_{problem}_2/real_test_trajectories_{algorithm}_{problem}.pkl',
                  'rb') as f:
            test_trajectories = pickle.load(f)
        # Load the saved model
        model_path = path
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        batch_size = variant['batch_size']
        seq_len = 100
        max_len = iteration_algo
        start_index = 0
        losses = []
        num_itr = int(len(test_trajectories) // batch_size) if int(len(test_trajectories) // batch_size) > 0 else 0

        for batch_index, _ in enumerate(tqdm(range(num_itr), desc=f"Testing Iteration ")):
            if start_index + batch_size >= len(test_trajectories):
                break
            s, r, rtg, timesteps, mask, pr_ins = create_test_trajectories(test_trajectories, device=device,
                                                                          start=start_index,
                                                                          end=start_index + batch_size)

            for i in range(1, seq_len):
                with torch.no_grad():
                    # torch.manual_seed(random.randint(0, 10000))
                    predicted_states_normalized, predicted_rewards_normalized = model(s, r, rtg, timesteps, mask)
                    predicted_states_normalized = predicted_states_normalized[:, :1, :]
                    predicted_rewards_normalized = predicted_rewards_normalized[:, :1, :]
                    current_steps = mask.sum(dim=1).long()
                    can_insert = current_steps < max_len

                    # if can_insert.any():
                    #     # # Evaluate fitness based on denormalized states
                    #     new_rewards = evaluate_fitness3(predicted_states_normalized.cpu().numpy(), pr_ins)
                    #
                    #     insert_positions = current_steps[can_insert]
                    #     batch_indices = torch.nonzero(can_insert).squeeze(1)
                    #
                    #     # Insert normalized predictions back into s and r
                    #     s[batch_indices, insert_positions, :] = predicted_states_normalized[can_insert].view(-1,
                    #                                                                                          10)
                    #     r[batch_indices, insert_positions] = torch.tensor(new_rewards, dtype=torch.float32,
                    #                                                       device=device)
                    #     # r[batch_indices, insert_positions] = predicted_rewards_normalized[can_insert].view(-1)
                    #
                    #     # Denormalize predictions for fitness evaluation
                    #     # predicted_states_denorm = denormalize(predicted_states_normalized[can_insert], global_state_mean, global_state_std)
                    #     # predicted_rewards_denorm = denormalize(predicted_rewards_normalized[can_insert], global_state_mean, global_state_std)
                    #
                    #     # Evaluate fitness based on denormalized states
                    #     # new_rewards = evaluate_fitness2(predicted_states_normalized.cpu().numpy(), problem)
                    #
                    #     # Compute normalized rtg_new
                    #     rtg_new = compute_rtg_seq2(torch.tensor(new_rewards, dtype=torch.float32, device=device),
                    #                                prob_ins=pr_ins, batch_size=batch_size)
                    #     # print(rtg_new)
                    #     # rtg_new_normalized = denormalize(rtg_new, (0 - global_state_mean) / global_state_std, 1 / global_state_std)  # Assuming RTG was computed as (optimum - rewards)
                    #
                    #     # Update rtg
                    #     rtg[batch_indices, insert_positions] = rtg_new
                    #
                    #     # Update timesteps
                    #     timesteps[batch_indices, insert_positions] = timesteps[
                    #                                                      batch_indices, insert_positions - 1] + 1
                    #
                    #     # Update mask
                    #     mask[batch_indices, insert_positions] = 1

                    # Evaluate fitness based on denormalized states
                    new_rewards = evaluate_fitness3(predicted_states_normalized.cpu().numpy(), pr_ins)

                    # Create new data for concatenation
                    new_s = predicted_states_normalized[can_insert].view(-1, 10)
                    new_r = torch.tensor(new_rewards, dtype=torch.float32, device=device).view(-1, 1)

                    # Compute normalized rtg_new
                    rtg_new = compute_rtg_seq2(new_r.squeeze(1), prob_ins=pr_ins, batch_size=batch_size).view(-1, 1)

                    # Concatenate new values to existing tensors
                    s = torch.cat([s, new_s.unsqueeze(1)], dim=1)  # Add a new dimension and concatenate
                    r = torch.cat([r, new_r], dim=1)  # Append new reward values

                    # Concatenate new `rtg`
                    rtg = torch.cat([rtg, rtg_new], dim=1)

                    # Update `timesteps`
                    new_timesteps = timesteps[:, -1].unsqueeze(1) + 1  # Generate new timestep values
                    timesteps = torch.cat([timesteps, new_timesteps], dim=1)

                    # Update `mask`
                    new_mask = torch.ones((mask.shape[0], 1), dtype=mask.dtype,
                                          device=device)  # Create a new mask tensor
                    mask = torch.cat([mask, new_mask], dim=1)

            observations = np.array([item['observations'][:seq_len] for item in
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
        # plt.title(f'Mean Distances for Problem {problem_num}')
        plt.legend()
        plt.grid()
        # Save the plot to the specified path
        plt.savefig(f"{cleaned_path}/test_2")


def test3(proj_dir, variant, op, iteration_algo,
          device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')):
    from experiment import extract_trajectories_with_train_stats
    model = DecisionTransformer(
        state_dim=10,
        max_length=variant['K'],
        max_ep_len=iteration_algo,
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
    for path, algorithm, problem, k in extracted_info:
        models = []
        from data.generating_data.generate import generate_data
        cleaned_path = clean_log_dir(path)
        # generate_data(problem_num, f"{cleaned_path}/", num_runs=30)
        # test_trajectories, _, _ = extract_trajectories_with_train_stats(
        #     zip_folder=f"{cleaned_path}/data/{problem_num}/test_2", device=device)
        with open(f'{proj_dir}/data/{algorithm}_{problem}_2/real_test_trajectories_{algorithm}_{problem}.pkl',
                  'rb') as f:
            test_trajectories = pickle.load(f)
        # Load the saved model
        model_path = path
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        batch_size = variant['batch_size']
        seq_len = 100
        max_len = iteration_algo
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
            for i in range(1, seq_len):
                with torch.no_grad():
                    # The model predicts states and rewards
                    predicted_states_normalized, predicted_rewards_normalized = model(s, r, rtg, timesteps, mask)
                    predicted_states_normalized = predicted_states_normalized[:, :1, :]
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
                        rtg_new = compute_rtg_seq2(real_rewards, prob_ins=pr_ins, batch_size=batch_size).unsqueeze(1)
                        # rtg[batch_indices, insert_positions] = rtg_new
                        #
                        # # Insert the real states into `s` instead of the predicted states
                        # s[batch_indices, insert_positions, :] = real_states
                        # r[batch_indices, insert_positions] = real_rewards
                        #
                        # # Update timesteps and mask
                        # timesteps[batch_indices, insert_positions] = timesteps[
                        #                                                  batch_indices, insert_positions - 1] + 1
                        # mask[batch_indices, insert_positions] = 1
                        # Concatenate values instead of inserting
                        s = torch.cat([s, real_states.unsqueeze(1)], dim=1)  # Add new states
                        r = torch.cat([r, real_rewards.unsqueeze(1)], dim=1)  # Add new rewards
                        rtg = torch.cat([rtg, rtg_new], dim=1)  # Add new RTG values

                        # Update timesteps by incrementing the last step
                        new_timesteps = timesteps[:, -1].unsqueeze(1) + 1
                        timesteps = torch.cat([timesteps, new_timesteps], dim=1)

                        # Update mask to mark the new entries as valid
                        new_mask = torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=device)
                        mask = torch.cat([mask, new_mask], dim=1)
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
                print(f"Model {model_num}: Mean Loss = {mean_loss}\n")
        # Plot the results
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(models)), models, label='Mean Distance (All)', marker='o')
        # plt.plot(range(len(mean_state_distances)), mean_state_distances, label='Mean Distance (State)', marker='x')
        plt.xlabel('Model Number')
        plt.ylabel('Mean Distance')
        plt.title(f'Mean Distances for Problem {problem}')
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
        t_seq = np.arange(start_idx + 1, end_idx + 1)  # Sequence timesteps

        # Compute returns to go
        rtg_seq = compute_rtg_seq(r_seq, traj['optimum'][-1])

        # Calculate padding lengths
        # padding_before = start_idx
        # padding_after = traj_len - padding_before - len(r_seq)
        padding_before = 0
        padding_after = 0

        # Pad sequences (padding values don't matter as we'll mask them out)
        s_seq = np.pad(s_seq, ((padding_before, padding_after), (0, 0)), mode='constant')
        r_seq = np.pad(r_seq, (padding_before, padding_after), mode='constant')
        t_seq = np.pad(t_seq, (padding_before, padding_after), mode='constant')
        rtg_seq = np.pad(rtg_seq, (padding_before, padding_after), mode='constant')

        # Create attention mask
        mask_seq = np.zeros(seq_length, dtype=np.float32)
        mask_seq[:seq_length] = 1  # Valid positions = 1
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
