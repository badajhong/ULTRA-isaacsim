"""KL snapshot scheduling and one bounded, generation-aware state replay."""

import math
from collections import deque
from pathlib import Path

import torch


class KLSnapshotSchedule:
    """Compare adjacent, sample-weighted KL windows after the minimum lifetime.

    A plateau requires a small absolute relative change, so a large KL increase
    does not count as convergence. The maximum lifetime overrides the windows.
    Each observe call represents one completed vector-environment step.
    """
    def __init__(self, config):
        self.config = config
        self.history = deque(maxlen=2 * config.plateau_window)
        self.reset()

    def reset(self):
        self.history.clear()
        self.age = 0
        self.streak = 0
        self.improvement = None
        self.last_kl = None

    def observe(self, kl_sum, count):
        self.age += 1
        if not math.isfinite(kl_sum) or kl_sum < 0 or count <= 0:
            self.history.clear()
            self.streak = 0
            self.improvement = self.last_kl = None
            return
        self.history.append((float(kl_sum), int(count)))
        self.last_kl = kl_sum / count
        cfg = self.config
        if self.age < cfg.snapshot_min_iters or len(self.history) < 2 * cfg.plateau_window:
            self.streak = 0
            return
        if self.age % cfg.plateau_check_interval:
            return
        entries = list(self.history)
        window = cfg.plateau_window
        previous = sum(v for v, _ in entries[:window]) / sum(n for _, n in entries[:window])
        current = sum(v for v, _ in entries[window:]) / sum(n for _, n in entries[window:])
        self.improvement = (previous - current) / max(previous, 1e-12)
        self.streak = self.streak + 1 if abs(self.improvement) < cfg.plateau_tol else 0

    def replacement_reason(self):
        if self.age >= self.config.snapshot_max_iters:
            return 'snapshot_max'
        if (self.config.snapshot_update_mode == 'plateau'
                and self.age >= self.config.snapshot_min_iters
                and self.streak >= self.config.plateau_patience):
            return 'kl_plateau'
        return None

    def state_dict(self):
        return dict(history=list(self.history), age=self.age, streak=self.streak,
                    improvement=self.improvement, last_kl=self.last_kl)

    def load_state_dict(self, state):
        self.history.clear()
        self.history.extend(state['history'])
        for name in ('age', 'streak', 'improvement', 'last_kl'):
            setattr(self, name, state[name])


class LatentReplay:
    """TEACH-style FIFO generations with one state slot per environment/time.

    Row t+1 stores the true pre-reset next state of transition t. After a reset,
    the first transition is not sampled: its slot holds the previous episode's
    terminal state. This preserves time-limit bootstrapping without duplicating
    every next state. At generation boundaries the old final row is excluded,
    since the first new state replaces that row's bootstrap state.

    New rows overwrite the oldest rows in this one ring. During handover only
    old-generation rows are sampled; once enough new valid rows exist, sampling
    switches exclusively to the new generation. No second replay is allocated.
    """
    @staticmethod
    def estimate_nbytes(capacity, state_dim, action_dim, num_envs,
                        obs_dtype=torch.float16, store_teacher=True):
        steps = capacity // num_envs
        state_bytes = torch.empty((), dtype=obs_dtype).element_size()
        row_bytes = (state_dim + (action_dim if store_teacher else 0)) * state_bytes + action_dim * 4 + 8
        return steps * num_envs * row_bytes + steps * 8

    def __init__(self, capacity, state_dim, action_dim, num_envs, min_length,
                 generation=0, obs_dtype=torch.float16, n_step=1, gamma=0.99,
                 store_teacher=True):
        self.num_envs = num_envs
        self.n_step, self.gamma = n_step, gamma
        self.T = capacity // num_envs
        if n_step < 1 or self.T < n_step + 2:
            raise ValueError('replay_capacity must hold at least n_step + 2 vector steps')
        if min_length > (self.T - n_step) * num_envs:
            raise ValueError('learning_starts exceeds the replay sampling capacity')
        self.capacity = self.T * num_envs
        self.min_length = min_length
        self.step = self.gen_start = 0
        self.generation = generation
        self._held = None
        self._needs_obs = True
        shape = (self.T, num_envs)
        required = self.estimate_nbytes(capacity, state_dim, action_dim, num_envs,
                                        obs_dtype, store_teacher)
        available = next((int(line.split()[1]) * 1024 for line in
                          Path('/proc/meminfo').read_text().splitlines()
                          if line.startswith('MemAvailable:')), required + 2**30)
        if required > available - 2**30:
            raise MemoryError(f'Latent replay needs {required / 2**30:.1f} GiB. '
                              'Reduce --replay-capacity.')
        self.obs = torch.empty(*shape, state_dim, dtype=obs_dtype)
        self.teacher = torch.empty(*shape, action_dim, dtype=obs_dtype) if store_teacher else None
        self.action = torch.empty(*shape, action_dim)
        self.reward = torch.empty(shape)
        self.terminated = torch.empty(shape, dtype=torch.bool)
        self.done = torch.empty(shape, dtype=torch.bool)
        self.intervened = torch.empty(shape, dtype=torch.bool)
        self.valid = torch.zeros(shape, dtype=torch.bool)
        self.row_counts = torch.zeros(self.T, dtype=torch.long)

    @property
    def needs_obs(self):
        return self._needs_obs

    @property
    def filling(self):
        return self._held is not None

    @property
    def sample_generation(self):
        return self.generation - 1 if self.filling else self.generation

    def nbytes(self):
        return sum(value.numel() * value.element_size() for value in
                   (self.obs, self.teacher, self.action, self.reward,
                    self.terminated, self.done, self.intervened, self.valid, self.row_counts)
                   if value is not None)

    def _oldest(self):
        return max(0, self.step - self.T + 1)

    def _bounds(self):
        if self.filling:
            low, high = self._held
            return max(low, self._oldest()), high
        return max(self.gen_start, self._oldest()), self.step - self.n_step

    def _count(self, low, high):
        if high < low:
            return 0
        rows = torch.arange(low, high + 1) % self.T
        return int(self.row_counts[rows].sum())

    @property
    def size(self):
        """Number of valid transitions currently eligible for sampling."""
        return self._count(*self._bounds())

    def new_generation_rows(self):
        return self._count(max(self.gen_start, self._oldest()), self.step - self.n_step)

    def can_sample(self):
        return self.size >= self.min_length

    def can_begin_generation(self):
        return not self.filling and self._count(max(self.gen_start, self._oldest()),
                                               self.step - self.n_step - 1) >= self.min_length

    def begin_generation(self):
        if not self.can_begin_generation():
            raise RuntimeError('Wait for replay warmup/handover before replacing the snapshot')
        self._held = (max(self.gen_start, self._oldest()), self.step - self.n_step - 1)
        self.gen_start = self.step
        self.generation += 1
        self._needs_obs = True

    def finish_generation(self):
        if not self.filling or self.new_generation_rows() < self.min_length:
            raise RuntimeError('New-generation replay has not reached learning_starts')
        self._held = None

    @torch.no_grad()
    def add(self, obs, next_obs, action, teacher, next_teacher, reward, terminated, valid,
            done=None, intervened=None):
        if self.teacher is not None and (teacher is None or next_teacher is None):
            raise ValueError('Teacher action storage requires both current and next teacher actions')
        row, following = self.step % self.T, (self.step + 1) % self.T
        if self._needs_obs:
            self.obs[row].copy_(obs)
            if self.teacher is not None:
                self.teacher[row].copy_(teacher)
            self._needs_obs = False
        self.action[row].copy_(action)
        self.reward[row].copy_(reward.reshape(-1))
        self.terminated[row].copy_(terminated.reshape(-1))
        self.done[row].copy_((terminated if done is None else done).reshape(-1))
        if intervened is None:
            self.intervened[row].zero_()
        else:
            self.intervened[row].copy_(intervened.reshape(-1))
        self.valid[row].copy_(valid.reshape(-1))
        self.row_counts[row] = self.valid[row].sum()
        self.obs[following].copy_(next_obs)
        if self.teacher is not None:
            self.teacher[following].copy_(next_teacher)
        self.valid[following].zero_()
        self.row_counts[following] = 0
        self.step += 1

    def sample(self, batch_size, device):
        low, high = self._bounds()
        if self.size == 0:
            raise RuntimeError('No valid replay transitions to sample')
        # Uniform row/env sampling with rejection avoids an O(capacity) index list.
        count = (high - low + 1) * self.num_envs
        indices = torch.randint(count, (batch_size,))
        row, env = (low + indices // self.num_envs) % self.T, indices % self.num_envs
        retry = ~self.valid[row, env]
        while retry.any():
            indices = torch.randint(count, (int(retry.sum()),))
            row[retry] = (low + indices // self.num_envs) % self.T
            env[retry] = indices % self.num_envs
            retry = ~self.valid[row, env]
        return self.gather(row, env, device)

    def gather(self, row, env, device):
        """Stop n-step windows at episode ends or before the next teacher action.

        The critic uses gamma**n_step. As in TEACH, 1-terminated compensates
        for shorter timeout/intervention windows and can exceed one.
        """
        reward = torch.zeros(len(row))
        continuation = torch.ones(len(row))
        alive = torch.ones(len(row), dtype=torch.bool)
        following = (row + self.n_step) % self.T
        for offset in range(self.n_step):
            current = (row + offset) % self.T
            if offset:
                stop = alive & self.intervened[current, env]
                following = torch.where(stop, current, following)
                continuation = torch.where(stop, self.gamma ** (offset - self.n_step), continuation)
                alive &= ~stop
            reward += alive * self.gamma**offset * self.reward[current, env]
            ends = alive & self.done[current, env]
            following = torch.where(ends, (current + 1) % self.T, following)
            end_cont = (~self.terminated[current, env]).float() * self.gamma**(offset + 1 - self.n_step)
            continuation = torch.where(ends, end_cont, continuation)
            alive &= ~self.done[current, env]
        fields = dict(obs=self.obs[row, env], next_obs=self.obs[following, env],
                      action=self.action[row, env], reward=reward[:, None],
                      terminated=1 - continuation[:, None])
        if self.teacher is not None:
            fields.update(teacher=self.teacher[row, env], next_teacher=self.teacher[following, env])
        return {name: value.to(device=device, dtype=torch.float32) for name, value in fields.items()}
