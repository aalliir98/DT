import ioh
import numpy as np
import torch

from decision_transformer.training.trainer import Trainer
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch.nn.functional as F


class SequenceTrainer(Trainer):
    def train_step(self, K, iteration_algo, iter_num, batch_size, start_index, dataset):
        from experiment import get_batch_pso
        states, rewards, rtg, timesteps, attention_mask, sampled_trajectories = get_batch_pso(
            start_index=start_index,
            dataset=dataset,
            batch_size=self.batch_size
        )

        state_preds, return_preds = self.model.forward(
            states, rewards, rtg, timesteps, attention_mask=attention_mask,
        )

        mean_reward_norms = []

        for i in range(batch_size):
            state_pred_tensor = state_preds[i].float()
            # # Calculate remaining steps (number of states left to compare)
            next_index = sampled_trajectories[i][1]
            remaining_steps = iteration_algo - next_index  # Remaining states after the next_index

            # Extract the actual next states from 'observations'
            actual_next_states = sampled_trajectories[i][0]['observations'][next_index:next_index + K]
            actual_next_states = np.array(actual_next_states).astype(np.float32)

            actual_next_tensor = torch.tensor(actual_next_states, dtype=torch.float32).to(state_pred_tensor.device)

            # Compare each actual state with the model's prediction
            # Using a vectorized approach to compute the MSE for the entire sequence
            state_diff = F.mse_loss(state_pred_tensor[:remaining_steps], actual_next_tensor[:remaining_steps])
            mean_reward_norms.append(state_diff)

            # optimum_point = sampled_trajectories[i][0]['optimum'][0:10]  # ← باید در هر traj ذخیره شده باشه
            # optimum_point = np.array(optimum_point, dtype=np.float32)
            # # print('OPTIMUM TYPE:', type(optimum_point), 'SHAPE:', np.shape(optimum_point))
            # # print('CONTENT:', optimum_point)
            # optimum_tensor = torch.tensor(optimum_point, dtype=torch.float32).to(state_pred_tensor.device)
            #
            # optimum_tensor_repeated = optimum_tensor.unsqueeze(0).repeat(K, 1)  # (K, 10)
            #
            # state_diff = F.mse_loss(state_pred_tensor[:K], optimum_tensor_repeated[:K])
            # mean_reward_norms.append(state_diff)

        # Calculate the mean MSE loss for all compared states
        loss = torch.stack(mean_reward_norms).mean()

        if iter_num != 0:
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.25)
            self.optimizer.step()

        return loss.detach().cpu().item()
