"""Bounded CPU rollout for full-data prior minibatch epochs."""

import torch


class PriorRollout:
    def __init__(self, config):
        self.config = config
        self.rows = []

    def add(self, obs, teacher_obs):
        # Copies are required: the simulator reuses observation buffers.
        self.rows.append((obs.detach().to('cpu', copy=True),
                          teacher_obs.detach().to('cpu', copy=True)))

    @property
    def ready(self):
        return len(self.rows) >= self.config.prior_horizon_length

    def update(self, trainer):
        if not self.rows:
            return {}
        obs = torch.cat([row[0] for row in self.rows])
        teacher = torch.cat([row[1] for row in self.rows])
        self.rows.clear()
        total_loss, presentations, updates = 0., 0, 0
        for _ in range(self.config.prior_mini_epochs):
            order = torch.randperm(len(obs))
            for ids in order.split(self.config.prior_batch_size):
                loss = trainer.update_prior(obs[ids].to(trainer.device),
                                            teacher[ids].to(trainer.device))
                total_loss += loss * len(ids)
                presentations += len(ids)
                updates += 1
        return {'prior_loss': total_loss / presentations,
                'prior/rollout_rows': len(obs), 'prior/optimizer_updates': updates,
                'prior/sample_presentations': presentations}
