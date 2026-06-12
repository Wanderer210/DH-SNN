from collections import deque

import numpy as np


class ObservationPerturbation:
    def __init__(self, condition="clean", value=0.0, seed=0):
        self.condition = condition
        self.value = value
        self.rng = np.random.default_rng(seed)
        self.buffer = deque()
        self.last = None

    def reset(self):
        self.buffer.clear()
        self.last = None

    def apply(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if self.condition == "noise":
            return obs + self.rng.normal(0.0, self.value, size=obs.shape).astype(np.float32)
        if self.condition == "delay":
            delay = int(self.value)
            self.buffer.append(obs.copy())
            if len(self.buffer) <= delay:
                return self.buffer[0].copy()
            while len(self.buffer) > delay + 1:
                self.buffer.popleft()
            return self.buffer[0].copy()
        if self.condition == "hold":
            if self.last is None:
                self.last = obs.copy()
                return obs
            if self.rng.random() < float(self.value):
                return self.last.copy()
            self.last = obs.copy()
            return obs
        return obs
