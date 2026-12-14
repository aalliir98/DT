import torch.nn as nn

class TrajectoryModel(nn.Module):
    """
    Base model class for trajectory prediction. This model no longer predicts actions.
    """
    def __init__(self, state_dim, act_dim=0, max_length=None):
        super().__init__()

        self.state_dim = state_dim
        self.act_dim = act_dim  # No actions for this task
        self.max_length = max_length

    def forward(self, states, rewards=None, returns_to_go=None, timesteps=None, attention_mask=None):
        """
        Forward pass:
        - states: Input sequence of states (solutions).
        - rewards: Rewards corresponding to the sequence (optional).
        - returns_to_go: Future rewards (returns to go) (optional).
        - timesteps: Timesteps for positional encoding.
        """
        return None, None  # Return placeholders (no actions predicted)

    def get_action(self, states, rewards=None, returns_to_go=None, timesteps=None, **kwargs):
        """
        This function is not used since we don't predict actions anymore.
        """
        return None  # No action prediction

