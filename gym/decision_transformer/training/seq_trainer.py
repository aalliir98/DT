import ioh
import numpy as np
import torch

from decision_transformer.training.trainer import Trainer
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch.nn.functional as F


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

        for i in range(batch_size):
            state_pred_tensor = state_preds[i].float()

            optimum_data = sampled_trajectories[i][0]['optimum'][0, 1:11]
            next_state = sampled_trajectories[i][0]['observations'][sampled_trajectories[i][1]]
            # Debugging: Inspect 'optimum_data'
            # print(f"Sample {i} - optimum_data type: {type(optimum_data)}")
            # print(f"Sample {i} - optimum_data content: {optimum_data}")
            next_state = next_state.astype(np.float32)
            optimum_tensor = torch.tensor(next_state, dtype=torch.float32).to(state_pred_tensor.device)

            state_diff = F.mse_loss(optimum_tensor.unsqueeze(0), state_pred_tensor)

            mean_reward_norms.append(state_diff)

        loss = torch.stack(mean_reward_norms).mean()

        if iter_num != 0:
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.25)
            self.optimizer.step()

        return loss.detach().cpu().item()
