import numpy as np
import torch
from torch.nn import functional as F

from decision_transformer.training.trainer import Trainer


class SequenceTrainer(Trainer):
    def train_step(self, K, iteration_algo, iter_num, batch_size, start_index, dataset):
        from experiment import get_batch_pso

        device = next(self.model.parameters()).device
        states, rewards, rtg, times, mask, samples = get_batch_pso(
            start_index=start_index, dataset=dataset, batch_size=batch_size, device=device
        )
        predictions, _ = self.model(states, rewards, rtg, times, attention_mask=mask)
        # Each window has exactly K future observations, including the final window.
        future = np.stack([traj["observations"][end:end + K] for traj, end in samples])
        target = torch.as_tensor(future, dtype=torch.float32, device=device)
        if target.shape != predictions.shape:
            raise ValueError(f"Forecast {predictions.shape} and targets {target.shape} differ")
        loss = F.mse_loss(predictions.float(), target)
        if iter_num != 0:
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.25)
            self.optimizer.step()
        return loss.item()
