import ioh
import numpy as np
import torch

from decision_transformer.training.trainer import Trainer
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch.nn.functional as F


# from experiment import compute_rtg_seq


class SequenceTrainer(Trainer):
    def train_step(self, iter_num, batch_size, start_index, dataset):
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
        #
        # loss = torch.stack(mean_reward_norms).mean()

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

        if iter_num != 0:
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.25)
            self.optimizer.step()

        return loss.detach().cpu().item()
