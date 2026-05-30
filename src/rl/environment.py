import numpy as np
from .state_builder import build_state
from .reward import compute_reward

class FeatureGroupingEnv:

    def __init__(self, X, stats, num_tasks, lambdas,
                 task_capacity=None, hard_mask=True):

        self.X = X
        self.relevance = stats.relevance
        self.class_contrib = stats.class_contrib
        self.corr = stats.corr_matrix

        self.num_tasks = num_tasks
        self.discard_action = num_tasks
        self.action_dim = num_tasks + 1

        self.lambdas = lambdas
        self.task_capacity = task_capacity
        self.hard_mask = hard_mask

        self.n_features = X.shape[1]

    def reset(self):
        self.tasks = {k: [] for k in range(self.num_tasks)}
        self.discarded = []
        self.usage = np.zeros(self.n_features)

        self.order = np.random.permutation(self.n_features)
        self.idx = 0

        return self._get_state()

    def _get_state(self):
        i = self.order[self.idx]
        return build_state(i, self.tasks, self.usage,
                           self.relevance, self.class_contrib,
                           self.corr, self.X)

    def valid_mask(self):
        mask = np.ones(self.action_dim, dtype=bool)

        if self.hard_mask and self.task_capacity:
            for k in range(self.num_tasks):
                if len(self.tasks[k]) >= self.task_capacity:
                    mask[k] = False
        return mask
    def step(self, action):
        i = self.order[self.idx]

        reward = compute_reward(
            i, action, self.tasks,
            self.relevance, self.class_contrib,
            self.corr, self.X,
            self.lambdas,
            self.discard_action,
            self.task_capacity
        )

        if action == self.discard_action:
            self.discarded.append(i)
        else:
            self.tasks[action].append(i)

        self.usage[i] += 1
        self.idx += 1

        done = self.idx >= self.n_features

        if done:
            dummy_state = np.zeros(3 + 2*self.num_tasks, dtype=np.float32)
            return dummy_state, reward, True, {}

        return self._get_state(), reward, False, {}