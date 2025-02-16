import random

import torch
import torch.nn as nn
import transformers
import torch.nn.functional as F
from ..models.model import TrajectoryModel
from ..models.trajectory_gpt2 import GPT2Model


class DecisionTransformer(TrajectoryModel):
    """
    This model uses GPT to model sequences of generations in the PSO algorithm.
    The input is a sequence of past generations (solutions), and the output is the predicted next generation.
    """

    def __init__(
            self,
            state_dim,
            max_states_per_nfe,
            hidden_size,
            n_head,
            max_length=None,
            max_ep_len=4096,
            **kwargs
    ):
        # self.flattened_dim = state_dim  # Compute flattened input size
        self.flattened_dim = max_states_per_nfe * state_dim  # Compute flattened input size
        super().__init__(state_dim, act_dim=0, max_length=max_length)  # No actions, hence act_dim=0

        self.state_dim = state_dim
        self.hidden_size = hidden_size
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            n_ctx=max_length,
            n_head=n_head,
            **kwargs
        )

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)

        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.flattened_dim, hidden_size)  # Adjusted for flattened dimension

        self.embed_ln = nn.LayerNorm(hidden_size)

        # Predict next state and return (since no actions)
        self.predict_state = torch.nn.Linear(hidden_size, self.flattened_dim)  # Output matches flattened state size
        self.predict_return = torch.nn.Linear(hidden_size, 1)

    def forward(self, states, rewards=None, returns_to_go=None, timesteps=None, attention_mask=None, temperature=1.0,
                top_k=50, top_p=0.9):
        """
        Forward pass:
        - states: Input sequence of generations with shape (batch_size, seq_length, max_states_per_nfe, state_dim).
        - rewards: Rewards corresponding to the sequence.
        - returns_to_go: Future rewards (returns to go).
        - timesteps: Timesteps for positional encoding.
        """

        # Flatten states: merge `max_states_per_nfe` and `state_dim` dimensions
        batch_size, seq_length, max_states_per_nfe, state_dim = states.shape
        # Use reshape instead of view
        states = states.reshape(batch_size, seq_length,
                                self.flattened_dim)  # Shape: (batch_size, seq_length, flattened_dim)
        if attention_mask is None:
            # Attention mask for GPT: 1 if it can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long, device=states.device)

        # Project state embeddings to match hidden_size
        state_embeddings = self.embed_state(states)  # Shape: (batch_size, seq_length, hidden_size)
        returns_embeddings = self.embed_return(
            returns_to_go.unsqueeze(-1))  # Shape: (batch_size, seq_length, hidden_size)
        time_embeddings = self.embed_timestep(timesteps)  # Shape: (batch_size, seq_length, hidden_size)

        # Add time embeddings to state and returns embeddings
        state_embeddings = state_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings

        # Stack inputs
        stacked_inputs = torch.cat([returns_embeddings, state_embeddings],
                                   dim=1)  # Concatenate along the sequence length
        stacked_inputs = self.embed_ln(stacked_inputs)

        # Adjust attention mask for the stacked inputs
        stacked_attention_mask = torch.cat([attention_mask, attention_mask], dim=1)

        # Feed the input embeddings to the GPT2 model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']  # Shape: (batch_size, seq_length * 2, hidden_size)

        # Separate outputs for states and returns
        x_returns, x_states = torch.chunk(x, 2, dim=1)

        # Compute mean over sequence length for states and rewards
        x_states = x_states[:, :1, :]  # Shape: (batch_size, 1, hidden_size)
        x_returns = x_returns[:, :1, :]  # Shape: (batch_size, 1, hidden_size)

        # Predict next state and return
        state_preds = self.predict_state(x_states)

        return_preds = self.predict_return(x_returns)

        return state_preds, return_preds



        # Flatten states: merge `max_states_per_nfe` and `state_dim` dimensions
        # batch_size, seq_length, state_dim = states.shape
        # states = states.reshape(batch_size, seq_length, self.flattened_dim)
        #
        # if attention_mask is None:
        #     # Attention mask for GPT: 1 if it can be attended to, 0 if not
        #     attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long, device=states.device)
        #
        # # Project state embeddings to match hidden_size
        # state_embeddings = self.embed_state(states)
        # returns_embeddings = self.embed_return(returns_to_go.unsqueeze(-1))
        # time_embeddings = self.embed_timestep(timesteps)
        #
        # # Add time embeddings to state and returns embeddings
        # state_embeddings = state_embeddings + time_embeddings
        # returns_embeddings = returns_embeddings + time_embeddings
        #
        # # Stack inputs
        # stacked_inputs = torch.cat([returns_embeddings, state_embeddings], dim=1)
        # stacked_inputs = self.embed_ln(stacked_inputs)
        #
        # # Adjust attention mask for the stacked inputs
        # stacked_attention_mask = torch.cat([attention_mask, attention_mask], dim=1)
        #
        # # Feed the input embeddings to the GPT2 model
        # transformer_outputs = self.transformer(
        #     inputs_embeds=stacked_inputs,
        #     attention_mask=stacked_attention_mask,
        # )
        # logits = transformer_outputs['last_hidden_state']  # Shape: (batch_size, seq_length * 2, hidden_size)
        #
        # # Apply temperature scaling, top-k, and top-p sampling to logits
        # # logits = self.apply_sampling(logits, temperature, top_k, top_p)
        # # logits = self.sample_with_softmax(logits, temperature=10)
        # # Separate outputs for states and returns
        # x_returns, x_states = torch.chunk(logits, 2, dim=1)
        #
        # # Compute mean over sequence length for states and rewards
        # # inx = random.randint(0, 98)
        # x_states = x_states[:, :1, :]  # Shape: (batch_size, 1, hidden_size)
        # x_returns = x_returns[:, :1, :]  # Shape: (batch_size, 1, hidden_size)
        #
        # # Predict next state and return
        # state_preds = self.predict_state(x_states)
        # return_preds = self.predict_return(x_returns)
        #
        # return state_preds, return_preds

    # def apply_sampling(self, logits, temperature=1.0, top_k=50, top_p=0.5):
    #     """
    #     Apply temperature scaling, top-k and top-p sampling to logits.
    #     """
    #     # Apply temperature scaling
    #     logits = logits / temperature
    #
    #     # Apply top-k sampling
    #     if top_k > 0:
    #         # Get the top-k logits and their indices
    #         top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)
    #
    #         # Create a mask that keeps only the top-k logits, masking the others
    #         top_k_mask = torch.full_like(logits, -float('Inf'))  # Shape: same as logits
    #         top_k_mask.scatter_(-1, top_k_indices, top_k_logits)  # Place the top-k logits into the mask
    #
    #         logits = top_k_mask  # Apply the top-k mask to logits
    #
    #     # Apply top-p sampling (Nucleus sampling)
    #     if top_p < 1.0:
    #         sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    #         cumulative_probs = torch.cumsum(torch.nn.functional.softmax(sorted_logits, dim=-1), dim=-1)
    #
    #         # Mask logits that go beyond the cumulative probability threshold p
    #         sorted_logits[cumulative_probs > top_p] = -float('Inf')
    #
    #         # Gather back the logits to the original order
    #         logits = torch.gather(sorted_logits, -1, sorted_indices)
    #
    #     return logits
    #
    # def sample_with_softmax(self, logits, temperature=1.0):
    #     # Apply temperature scaling
    #     logits = logits / temperature
    #
    #     # Convert logits to probabilities using softmax
    #     probs = F.softmax(logits, dim=-1)
    #
    #     # If logits are of shape [batch_size, seq_length, vocab_size], we need to sample for each token
    #     # Ensure that probs has the shape [batch_size, seq_length, vocab_size]
    #
    #     # If we want to sample over the vocab (across the batch), we need to reshape probs to be 2D
    #     if probs.dim() == 3:  # [batch_size, seq_length, vocab_size]
    #         batch_size, seq_length, vocab_size = probs.shape
    #         probs = probs.view(-1, vocab_size)  # Flatten to [batch_size * seq_length, vocab_size]
    #
    #         # Sample from each row (sequence element), one sample per sequence element in the batch
    #         sampled_token = torch.multinomial(probs, num_samples=1)  # Shape: [batch_size * seq_length, 1]
    #
    #         # Reshape back to the original batch and sequence shape
    #         sampled_token = sampled_token.view(batch_size, seq_length)  # Shape: [batch_size, seq_length]
    #     else:
    #         # In case logits are already [batch_size, vocab_size], we just sample once
    #         sampled_token = torch.multinomial(probs, num_samples=1)  # Shape: [batch_size, 1]
    #
    #     return sampled_token