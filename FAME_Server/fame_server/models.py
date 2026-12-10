import torch
import numpy as np
import random
# Step 3: Neural Network Architectures & Replay Buffers
# Adapted directly from model.py and replay.py

import torch.nn as nn
import torch.nn.functional as F
from collections import deque

class CNN(nn.Module):
    """
    Q-Network for MinAtar (10x10 grid with channel depth = num_channels).
    Shared architecture for Fast Learner, Meta Learner, and Target Network.
    """
    def __init__(self, in_channels, num_actions):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1)

        def size_linear_unit(size, kernel_size=3, stride=1):
            return (size - (kernel_size - 1) - 1) // stride + 1
        num_linear_units = size_linear_unit(10) * size_linear_unit(10) * 32

        self.fc_hidden = nn.Linear(in_features=num_linear_units, out_features=256)
        self.output = nn.Linear(in_features=256, out_features=num_actions)
        self._init_weights()

    def _init_weights(self):
        torch.nn.init.kaiming_normal_(self.conv.weight, nonlinearity='relu')
        torch.nn.init.kaiming_normal_(self.fc_hidden.weight, nonlinearity='relu')
        torch.nn.init.kaiming_normal_(self.output.weight, nonlinearity='relu')

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = F.relu(self.fc_hidden(x.view(x.size(0), -1)))
        return self.output(x)


class expReplay:
    """Experience Replay for Fast Learner (DQN transitions: s, a, s', r, done)."""
    def __init__(self, batch_size, device, max_size=100000):
        self.memory = deque(maxlen=max_size)
        self.batch_size = batch_size
        self.device = device

    def store(self, obs, action, next_obs, reward, done):
        state = torch.tensor(np.moveaxis(obs, 2, 0), dtype=torch.float)
        next_state = torch.tensor(np.moveaxis(next_obs, 2, 0), dtype=torch.float)
        action = torch.tensor([action], dtype=torch.int64)
        reward = torch.tensor([reward], dtype=torch.float)
        done = torch.tensor([float(done)], dtype=torch.float)
        self.memory.append((state, action, next_state, reward, done))

    def sample(self):
        batch = random.sample(self.memory, min(len(self.memory), self.batch_size))
        state, action, next_state, reward, done = map(torch.stack, zip(*batch))
        return (state.to(self.device), action.to(self.device),
                next_state.to(self.device), reward.to(self.device), done.to(self.device))

    def size(self):
        return len(self.memory)

    def delete(self):
        self.memory.clear()


class expReplay_Meta:
    """Knowledge buffer for Meta Learner distillation (state, action pairs)."""
    def __init__(self, batch_size, device, max_size=100000):
        self.memory = deque(maxlen=max_size)
        self.batch_size = batch_size
        self.device = device

    def store(self, obs, action):
        state = torch.tensor(np.moveaxis(obs, 2, 0), dtype=torch.float)
        action = torch.tensor([action], dtype=torch.int64)
        self.memory.append((state, action))

    def sample(self):
        batch = random.sample(self.memory, min(len(self.memory), self.batch_size))
        state, action = map(torch.stack, zip(*batch))
        return state.to(self.device), action.to(self.device)

    def size(self):
        return len(self.memory)

    def delete(self):
        self.memory.clear()

    def copy_to(self, target_buffer):
        for item in self.memory:
            target_buffer.memory.append(item)
        return target_buffer

