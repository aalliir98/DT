import math
import os

import matplotlib
import numpy as np
import torch
import time

from tqdm import tqdm

from decision_transformer.evaluation.evaluate_episodes import evaluate_model_with_accuracy

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


class Trainer:

    def __init__(self, model, optimizer, batch_size, scheduler=None, eval_fns=None):
        self.model = model
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.scheduler = scheduler
        self.eval_fns = [evaluate_model_with_accuracy] if eval_fns is None else eval_fns
        self.diagnostics = dict()
        self.train_losses_mean_history = []
        self.eval_losses_mean_history = []

        self.start_time = time.time()

    def train_iteration(self, variant, dataset, proj_dir, problem, save_dir, iter_num=0, print_logs=True,
                        device='cuda'):
        train_losses = []
        logs = dict()
        start_index = 0
        train_start = time.time()
        batch_size = variant['batch_size']
        K = variant['K']
        iteration_algo = variant['iteration_algo']
        max_iters = variant['max_iters']
        algorithm = variant['algo_type']
        # if os.path.exists(f'{save_dir}/model_iteration_{max_iters}.pth'):
        if iter_num == 0:
            print("Evaluating the model on training set before training...")
            self.model.eval()  # Set model to evaluation mode
            with torch.no_grad():  # Disable gradient calculations
                for _ in tqdm(range(int(len(dataset) // batch_size)), desc=f"Evaluating Initial Loss"):
                    if start_index + batch_size >= len(dataset):
                        start_index = 0
                    train_loss = self.train_step(K, iteration_algo, iter_num, self.batch_size, start_index=start_index,
                                                 dataset=dataset)  # Call train_step to calculate loss without training
                    train_losses.append(train_loss)
                    start_index += batch_size
            logs['training/eval_loss_mean'] = np.mean(train_losses)
            logs['training/eval_loss_std'] = np.std(train_losses)

            eval_start = time.time()
            test_mean, test_std = evaluate_model_with_accuracy(K, iteration_algo=iteration_algo, model=self.model,
                                                               device=device, batch_size=self.batch_size,
                                                               proj_dir=proj_dir, algorithm=algorithm, problem=problem)
            logs[f'Testing/test_loss_mean'] = test_mean
            logs[f'Testing/test_loss_std'] = test_std
            # Save evaluation results for plotting
            self.eval_losses_mean_history.append(test_mean)
        else:
            self.model.train()
            # Add tqdm for progress bar
            for _ in tqdm(range(int(len(dataset) // batch_size)), desc=f"Training Iteration {iter_num}/{max_iters}"):
                train_loss = self.train_step(K, iteration_algo, iter_num, self.batch_size, start_index=start_index,
                                             dataset=dataset)
                if start_index + batch_size >= len(dataset):
                    start_index = 0
                train_losses.append(train_loss)
                start_index += batch_size
                if self.scheduler is not None:
                    self.scheduler.step()

            logs['time/training'] = time.time() - train_start

            eval_start = time.time()
            # if iter_num == max_iters:
            self.model.eval()
            for eval_func in self.eval_fns:
                test_mean, test_std = eval_func(K, iteration_algo=iteration_algo, model=self.model, device=device,
                                                batch_size=self.batch_size, proj_dir=proj_dir, algorithm=algorithm,
                                                problem=problem)
                logs[f'Testing/test_loss_mean'] = test_mean
                logs[f'Testing/test_loss_std'] = test_std
                # Save evaluation results for plotting
                self.eval_losses_mean_history.append(test_mean)

        logs['time/total'] = time.time() - self.start_time
        logs['time/evaluation'] = time.time() - eval_start
        logs['training/train_loss_mean'] = np.mean(train_losses)
        logs['training/train_loss_std'] = np.std(train_losses)

        # Save training loss for plotting
        self.train_losses_mean_history.append(np.mean(train_losses))

        for k in self.diagnostics:
            logs[k] = self.diagnostics[k]
        with open(f"{save_dir}/logs.txt", "a") as log_file:
            if print_logs:
                print('=' * 80)
                log_file.write('=' * 80 + '\n')
                print(f'Epoch {iter_num}')
                log_file.write(f'Epoch {iter_num}\n')
                for k, v in logs.items():
                    print(f'{k}: {v}')
                    log_file.write(f'{k}: {v}\n')
        if len(self.eval_losses_mean_history) > 1 and logs[f'training/train_loss_mean'] > self.eval_losses_mean_history[
            -2]:
            return False
        else:
            return True

    def train_step(self, K, iteration_algo, iter_num, batch_size, start_index, dataset):
        states, rewards, returns, timesteps, attention_mask = self.get_batch(self.batch_size)
        state_target, reward_target = torch.clone(states), torch.clone(rewards)

        # Use model.forward to predict next states and rewards (no actions involved)
        state_preds, reward_preds = self.model.forward(
            states, rewards, timesteps=timesteps, attention_mask=attention_mask, target_return=returns,
        )

        # Compute loss based on predicted states and rewards (no actions involved)
        loss = self.loss_fn(
            state_preds, reward_preds,
            state_target.view(state_target.size(0), state_target.size(1), -1),  # Flatten target
            reward_target.unsqueeze(-1)  # Add a dimension to reward_target for broadcasting
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.detach().cpu().item()

    def plot_logs(self, iter, folder_path):
        """Plot training and evaluation losses."""
        plt.figure(figsize=(10, 6))

        # Multiply loss values by 1000
        train_losses_mean_history_1000 = [loss * 1 for loss in self.train_losses_mean_history]

        # Plot training losses
        plt.plot(train_losses_mean_history_1000, label='Train Loss Mean', marker='o')

        # Set x-axis ticks to match the iterations
        x_ticks = list(range(len(self.train_losses_mean_history)))
        plt.xticks(x_ticks)

        # Plot evaluation losses if available
        if self.eval_losses_mean_history:
            eval_losses_mean_history_1000 = [loss * 1 for loss in self.eval_losses_mean_history]
            plt.plot(eval_losses_mean_history_1000, label='Test Loss Mean', marker='o')

        plt.title('Training and Testing Losses (x1000)')
        plt.xlabel('Iteration')
        plt.ylabel('Loss Mean')
        plt.legend()
        plt.grid()

        # Save the plot
        plot_path = os.path.join(f"{folder_path}",
                                 f'training_testing_losses_iter_{iter}.png')
        plt.savefig(plot_path)
        plt.close()
