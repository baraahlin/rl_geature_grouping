import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class DQNAgent:
    def __init__(self, state_dim, action_dim):

        self.model = DQN(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.loss_fn = nn.MSELoss()

        self.gamma = 0.99
        self.epsilon = 1.0
        #self.eps_decay = 0.95
        self.eps_decay = 0.98
        self.eps_min = 0.05

    def select_action(self, state, mask):
        if np.random.rand() < self.epsilon:
            return np.random.choice(np.where(mask)[0])

        with torch.no_grad():
            q = self.model(torch.FloatTensor(state)).numpy()

        q[~mask] = -np.inf
        return int(np.argmax(q))

    def train_step(self, s, a, r, s_next, done):

        s = torch.FloatTensor(s)
        s_next = torch.FloatTensor(s_next)

        q_values = self.model(s)
        q = q_values[a]

        with torch.no_grad():
            q_next = self.model(s_next).max()

        target = r + (0 if done else self.gamma * q_next)

        # 🔥 FIX: convert target to tensor
        target = target.detach() if isinstance(target, torch.Tensor) else torch.tensor(target, dtype=torch.float32)

        loss = self.loss_fn(q, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.optimizer.step()

        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)