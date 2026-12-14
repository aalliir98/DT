import argparse
import os
import pickle
import random
import re
import zipfile
# os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from data.generating_data.generate import generate_data
from decision_transformer.models.decision_transformer import DecisionTransformer
from decision_transformer.training.seq_trainer import SequenceTrainer
from decision_transformer.training.trainer import Trainer
from data.Create_dateset import create_test_trajectories
from decision_transformer.test.test import test, test2, test3, test_all_models

# random.seed(42)  # For Python's random module
# np.random.seed(42)  # For NumPy
proj_dir = "D:/uni_class/project/decision_transformer/gym/"


def detect_columns(data):
    """
    Detects state and fitness columns from the dataset.

    Args:
        data (pd.DataFrame): The dataset.

    Returns:
        tuple: (state_columns, fitness_column)
    """
    # Detect state columns (e.g., columns with "Variable" in their name)
    state_columns = [col for col in data.columns if "Variable" in col]

    # Detect fitness column (assume it's named "Fitness")
    fitness_column = "Fitness" if "Fitness" in data.columns else None

    if not fitness_column:
        raise ValueError("Fitness column not found in the dataset.")

    return state_columns, fitness_column


# -----------------------------------------------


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


# def calculate_mean_std_per_file(data, state_columns, fitness_column, device):
#     """
#     Calculates mean and standard deviation for a single CSV file.
#
#     Args:
#         data (pd.DataFrame): The dataset.
#         state_columns (list): List of state variable columns.
#         fitness_column (str): Column name for fitness.
#         device (torch.device): Device to use for computations.
# 
#     Returns:
#         tuple: (state_mean, state_std, fitness_mean, fitness_std)
#     """
#     # Convert state and fitness columns to tensors
#     state_tensor = torch.tensor(data[state_columns].to_numpy(), dtype=torch.float32, device=device)
#     fitness_tensor = torch.tensor(data[fitness_column].to_numpy(), dtype=torch.float32, device=device)
#
#     # Calculate mean and standard deviation
#     state_mean = state_tensor.mean().item()
#     state_std = state_tensor.std().item()
#     fitness_mean = fitness_tensor.mean().item()
#     fitness_std = fitness_tensor.std().item()
#
#     return state_mean, state_std, fitness_mean, fitness_std
#
#
# def extract_trajectories_from_multiple_zips(zip_folder, max_states_per_nfe=10, device='cuda'):
#     """
#     Extracts trajectories from multiple ZIP files in a folder with Gaussian normalization per CSV file.
#
#     Args:
#         zip_folder (str): Path to the folder containing ZIP files.
#         max_states_per_nfe (int): Max number of states per NFE.
#         device (torch.device): Device to use for computations.
#
#     Returns:
#         list: List of trajectories extracted from ZIP files.
#     """
#     trajectories = []
#
#     for zip_file_name in os.listdir(zip_folder):
#         if not zip_file_name.endswith('.zip'):
#             continue
#
#         zip_path = os.path.join(zip_folder, zip_file_name)
#         print(f"Processing {zip_file_name}")
#
#         with zipfile.ZipFile(zip_path, 'r') as zip_file:
#             for file_name in zip_file.namelist():
#                 if not file_name.endswith('.csv'):
#                     continue
#                 if len(trajectories) > 5:
#                     break
#                 with zip_file.open(file_name) as csv_file:
#                     data = pd.read_csv(csv_file)
#
#                     # Detect state and fitness columns
#                     state_columns, fitness_column = detect_columns(data)
#
#                     # Calculate mean and standard deviation for this file
#                     state_mean, state_std, fitness_mean, fitness_std = calculate_mean_std_per_file(
#                         data, state_columns, fitness_column, device
#                     )
#
#                     # Normalize the main data
#                     data = normalize_data_gaussian(
#                         data,
#                         state_columns,
#                         fitness_column,
#                         state_mean,
#                         state_std,
#                         fitness_mean,
#                         fitness_std,
#                         device
#                     )
#
#                     # Separate "Optimum" row if it exists
#                     optimum_row = data[data['NFE'] == 'Optimum']
#                     data = data[data['NFE'] != 'Optimum']
#
#                     # Normalize Optimum row if it exists
#                     if not optimum_row.empty:
#                         optimum_row = normalize_data_gaussian(
#                             optimum_row,
#                             state_columns,
#                             fitness_column,
#                             state_mean,
#                             state_std,
#                             fitness_mean,
#                             fitness_std,
#                             device
#                         )
#
#                     # Convert each observation to a tensor
#                     observations = [
#                         torch.tensor(row, dtype=torch.float32, device=device)
#                         for row in data[state_columns].to_numpy()
#                     ]
#                     rewards = data[fitness_column].to_numpy()
#
#                     # Extract problem and instance ID from filename
#                     parts = file_name.split('_')
#                     problem_id = parts[1]
#                     instance_id = parts[3]
#
#                     trajectories.append({
#                         "observations": torch.stack(observations).cpu().numpy(),
#                         "rewards": torch.tensor(rewards, dtype=torch.float32, device=device).cpu().numpy(),
#                         "optimum": optimum_row.to_numpy() if not optimum_row.empty else None,
#                         "problem": int(problem_id),
#                         "instance": int(instance_id)
#                     })
#
#     return trajectories


def normalize_data_gaussian(data, state_columns, fitness_column, global_mean, global_std, device):
    """
    Normalize states and fitness using global mean and standard deviation for all columns combined.

    Args:
        data (pd.DataFrame): Dataframe to normalize.
        state_columns (list): List of state variable columns.
        fitness_column (str): Column name for fitness.
        global_mean (float): Global mean for all columns combined.
        global_std (float): Global standard deviation for all columns combined.
        device (torch.device): Device to use for computations.

    Returns:
        pd.DataFrame: Normalized dataframe.
    """
    # Convert to torch.Tensor
    data_tensor = torch.tensor(data[state_columns + [fitness_column]].to_numpy(), dtype=torch.float32, device=device)

    # Normalize all data using the global mean and std
    data_tensor = (data_tensor - global_mean) / global_std

    # Move back to CPU and update DataFrame
    data.loc[:, state_columns + [fitness_column]] = data_tensor.cpu().numpy()

    return data


# ------------------------------------------------


def compute_global_mean_std(all_data, state_columns, fitness_column, device):
    """
    Computes global mean and standard deviation for all state and fitness columns combined.

    Args:
        all_data (list of pd.DataFrame): List of datasets.
        state_columns (list): List of state variable columns.
        fitness_column (str): Column name for fitness.
        device (torch.device): Device to use for computations.

    Returns:
        tuple: (global_mean, global_std)
    """
    # Concatenate all state and fitness data together
    concatenated_data = np.concatenate(
        [data[state_columns + [fitness_column]].to_numpy() for data in all_data], axis=0
    )

    # Convert to tensor
    data_tensor = torch.tensor(concatenated_data, dtype=torch.float32, device=device)

    # Calculate global mean and standard deviation for all columns combined
    global_mean = data_tensor.mean().item()
    global_std = data_tensor.std().item()

    return global_mean, global_std


def extract_trajectories_with_train_stats(zip_folder, max_states_per_nfe=10, device='cuda'):
    """
    Extracts trajectories from multiple ZIP files in a folder using training set normalization.

    Args:
        zip_folder (str): Path to the folder containing ZIP files.
        max_states_per_nfe (int): Max number of states per NFE.
        device (torch.device): Device to use for computations.

    Returns:
        tuple: (train_trajectories, test_trajectories, train_stats)
    """
    all_data = []
    train_data = []
    test_data = []

    # Step 1: Load all data into memory
    for zip_file_name in os.listdir(zip_folder):
        if not zip_file_name.endswith('.zip'):
            continue

        zip_path = os.path.join(zip_folder, zip_file_name)
        print(f"Processing {zip_file_name}")

        with zipfile.ZipFile(zip_path, 'r') as zip_file:
            for file_name in zip_file.namelist():
                if not file_name.endswith('.csv'):
                    continue

                with zip_file.open(file_name) as csv_file:
                    data = pd.read_csv(csv_file)
                    # Check if the file name is in the range problem_1_instance_321 to problem_1_instance_400
                    # if any(file_name.startswith(f"problem_3_instance_{i}") for i in range(11, 14)):
                    #     test_data.append(data)
                    # else:
                    #     train_data.append(data)
                    match = re.search(r"problem_(\d+)_instance_(\d+)", file_name)
                    if match:
                        problem_number = int(match.group(1))  # Extract problem number
                        instance_number = int(match.group(2))  # Extract instance number
                    all_data.append(
                        [data, problem_number, instance_number])  # Optional if you want to keep all data together

    # Step 2: Detect columns
    if len(all_data) == 0:
        raise ValueError("No data found in the ZIP files.")

    train_data, test_data = train_test_split(all_data, test_size=0.2, shuffle=True, random_state=42)
    state_columns, fitness_column = detect_columns(all_data[0][0])
    global_mean, global_std = 0, 0

    # Step 3: Compute training set statistics
    # global_mean, global_std = compute_global_mean_std(
    #     train_data, state_columns, fitness_column, device
    # )

    # Step 4: Normalize and process trajectories
    def process_data(data_list, global_mean, global_std):
        trajectories = []
        for data1 in data_list:
            # data = normalize_data_gaussian(
            #     data,
            #     state_columns,
            #     fitness_column,
            #     global_mean,
            #     global_std,
            #     device
            # )
            data = data1[0]
            # Separate "Optimum" row if it exists
            optimum_row = data[data['NFE'] == 'Optimum']
            data = data[data['NFE'] != 'Optimum']

            # Convert each observation to a tensor
            observations = [
                torch.tensor(row, dtype=torch.float32, device=device)
                for row in data[state_columns].to_numpy()
            ]
            rewards = data[fitness_column].to_numpy()

            trajectories.append({
                "observations": torch.stack(observations).cpu().numpy(),
                "rewards": torch.tensor(rewards, dtype=torch.float32, device=device).cpu().numpy(),
                "optimum": optimum_row.to_numpy()[0][1:] if not optimum_row.empty else None,
                "problem": data1[1],
                "instance": data1[2]

            })

        return trajectories

    train_trajectories = process_data(train_data, global_mean, global_std)
    test_trajectories = process_data(test_data, global_mean, global_std)

    return train_trajectories, test_trajectories, (global_mean, global_std)


# ------------------------------------------

def get_batch_pso(dataset, start_index, batch_size=256, device='cuda:0'):
    batch = dataset[start_index:min(start_index + batch_size, len(dataset))]

    # Convert lists to numpy arrays first for efficiency
    s = torch.tensor(np.array([sample['observations'] for sample in batch]), dtype=torch.float32, device=device)
    r = torch.tensor(np.array([sample['rewards'] for sample in batch]), dtype=torch.float32, device=device)
    rtg = torch.tensor(np.array([sample['rtg'] for sample in batch]), dtype=torch.float32, device=device)
    timesteps = torch.tensor(np.array([sample['timesteps'] for sample in batch]), dtype=torch.long, device=device)
    mask = torch.tensor(np.array([sample['mask'] for sample in batch]), dtype=torch.float32, device=device)
    sampled_trajectories = [sample['sampled_trajectories'] for sample in batch]
    # prob_ins = [(sample['problem'], sample['instance']) for sample in batch]

    return s, r, rtg, timesteps, mask, sampled_trajectories


# Ensure the directory exists to save models
def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


# Save model function
def save_model(model, optimizer, scheduler, iteration, save_path):
    torch.save({
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict()
    }, save_path)


def find_file(root_dir, filename):
    matches = []
    for root, _, files in os.walk(root_dir):
        if filename in files:
            matches.append(os.path.join(root, filename))

    return matches


def experiment(variant):
    start = variant['start']
    end = variant['end']
    algorithm = variant['algo_type']
    pop_size = variant['pop_size']
    iteration_algo = variant['iteration_algo']
    K = variant['K']
    num_runs = variant['num_runs']
    batch_size = variant['batch_size']
    num_instance = variant['num_instance']
    # for i in range(start, end):
    #     op = [f"{proj_dir}/models/models_problem_CMAES_{i}_50/model_iteration_3.pth"]
    #     print(f"{i}:")
    #     test3(proj_dir, variant, op=op, iteration_algo=iteration_algo)
    #     test2(proj_dir, variant, op=op, iteration_algo=iteration_algo)
    for i in range(start, end + 1):
        generate_data(pop_size, iteration_algo, i, proj_dir, num_runs, algorithm, num_instance)
    input1 = str(input("test or train? \n"))
    # input1 = "train"
    for problem in range(start, end + 1):

        device = variant.get('device', 'cuda')
        zip_folder = f'{proj_dir}/data/{algorithm}_{problem}_2'
        train_trajectories = None
        train_fixed_trajectories = None
        train_stats = None
        if input1 == "train":
            train_file = f'{proj_dir}/data/{algorithm}_{problem}_2/limited_train_trajectories_{algorithm}_{problem}_{K}.pkl'
            test_file = f'{proj_dir}/data/{algorithm}_{problem}_2/limited_test_trajectories_{algorithm}_{problem}_{K}.pkl'
            test_file2 = f'{proj_dir}/data/{algorithm}_{problem}_2/real_test_trajectories_{algorithm}_{problem}.pkl'
            # if not os.path.exists(train_file):
            train_trajectories, test_trajectories, train_stats = extract_trajectories_with_train_stats(
                zip_folder, max_states_per_nfe=10, device=device
            )
            # normalize
            all_obs = []

            for traj in train_trajectories:
                obs = traj['observations']  # (T, 10)
                # shift = np.random.uniform(-15, 15)
                # scale = np.random.uniform(0.5, 5.0)
                # obs = shift + scale * obs
                # traj['optimum'] = shift + scale * traj['optimum']
                # traj['optimum'] = traj['optimum'][:10] - obs[0]
                # obs_rel = obs - obs[0]
                # traj['obs_rel'] = obs_rel
                all_obs.append(obs.reshape(-1, 10))

            concat = np.concatenate(all_obs, axis=0)
            train_mean = concat.mean(axis=0)
            train_std = concat.std(axis=0)

            for traj in train_trajectories + test_trajectories:
                obs = traj['observations']
                obs_norm = (obs - train_mean) / (train_std + 1e-6)
                # traj['optimum'] = (traj['optimum'] - train_mean) / (train_std + 1e-6)
                traj['observations'] = obs_norm.astype(np.float32)
                # if 'obs_rel' in traj:
                #     del traj['obs_rel']
            print("normalize finished")
            train_fixed_trajectories = create_test_trajectories(K, train_trajectories)
            with open(train_file, 'wb') as f:
                pickle.dump(train_fixed_trajectories, f)
            test_fixed_trajectories = create_test_trajectories(K, test_trajectories)
            with open(test_file, 'wb') as f:
                pickle.dump(test_fixed_trajectories, f)
            with open(test_file2, 'wb') as f:
                pickle.dump(test_trajectories, f)
            print(f"Preprocessing finished")
            with open(f'{proj_dir}/data/{algorithm}_{problem}_2/train_stats.pkl', 'wb') as f:
                pickle.dump({'mean': train_mean, 'std': train_std}, f)
            # else:
            #     with open(train_file, 'rb') as f:
            #         train_fixed_trajectories = pickle.load(f)
            print(f"Creating test dataset finished")

        # Parameters
        state_dim = 10  #10

        model = DecisionTransformer(
            state_dim=state_dim,
            max_length=K,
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

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=variant['learning_rate'],
            weight_decay=variant['weight_decay'],
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda steps: min((steps + 1) / variant['warmup_steps'], 1),
        )

        trainer = SequenceTrainer(
            model=model,
            optimizer=optimizer,
            batch_size=batch_size,
            scheduler=scheduler,
        )
        if input1 == "test":
            test_all_models(
                model=model,
                # 0,  # train_state_mean
                # 0,  # train_state_std
                proj_dir=proj_dir,
                K=K,
                # train_stats[2],  # train_fitness_mean
                # train_stats[3],  # train_fitness_std
                device=device,
                # variant=variant
            )
        if input1 == "train":
            save_dir = variant.get('save_dir', f'{proj_dir}/models/models_problem_{algorithm}_{problem}_{K}')
            ensure_dir(save_dir)
            a = True
            i = 0
            # model_path = "F:/rostam/DT/models_problem2/model_iteration_6.pth"
            # checkpoint = torch.load(model_path, map_location=device)
            # model.load_state_dict(checkpoint['model_state_dict'])
            for iter in range(0, variant['max_iters'] + 1):
                # if a and i < 3:
                a = trainer.train_iteration(variant=variant,
                                            iter_num=iter,
                                            dataset=train_fixed_trajectories,
                                            proj_dir=proj_dir,
                                            print_logs=True,
                                            problem=problem,
                                            save_dir=save_dir,
                                            device=device)

                # Save model after each iteration
                save_path = os.path.join(save_dir, f'model_iteration_{iter}.pth')
                save_model(model, optimizer, scheduler, iter, save_path)
                print(f"Model saved after iteration {iter} at {save_path}\n")

                # elif not a:
                #     i += 1

                Trainer.plot_logs(trainer, iter, save_dir)
            max_iters = variant['max_iters']
            test3(proj_dir, variant, op=[f'{save_dir}//model_iteration_{max_iters}.pth'],
                  iteration_algo=iteration_algo)
            test2(proj_dir, variant, op=[f'{save_dir}//model_iteration_{max_iters}.pth'],
                  iteration_algo=iteration_algo)


if __name__ == '__main__':

    # numbers = [5, 20, 50]
    # for i in numbers:
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=2)
    parser.add_argument('--K', type=int, default=50)
    parser.add_argument('--num_runs', type=int, default=100)
    parser.add_argument('--num_instance', type=int, default=10)
    parser.add_argument('--pop_size', type=int, default=10)
    parser.add_argument('--iteration_algo', type=int, default=200)
    parser.add_argument('--algo_type', type=str, default='CMAES')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--n_layer', type=int, default=8)
    parser.add_argument('--n_head', type=int, default=16)
    parser.add_argument('--activation_function', type=str, default='relu')
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=5000)
    parser.add_argument('--max_iters', type=int, default=5)
    parser.add_argument('--num_steps_per_iter', type=int, default=5000)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()
    experiment(vars(args))
