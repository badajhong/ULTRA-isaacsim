from types import SimpleNamespace

import pytest
import torch

from learning.flashsac_finetune import FlashSACConfig
from learning.flashsac_prior_rollout import PriorRollout


def test_default_update_counts():
    cfg = FlashSACConfig()
    cfg.validate()
    assert 8192 * cfg.prior_horizon_length == 131072
    assert 131072 // cfg.prior_batch_size * cfg.prior_mini_epochs == 32
    assert cfg.updates_per_step * 16 == 32
    assert cfg.actor_update_period == 1
    assert cfg.batch_size == cfg.prior_batch_size == 16384


@pytest.mark.parametrize('steps', [16, 3])
def test_rollout_epochs_cover_every_row_and_flush_partial(steps):
    cfg = FlashSACConfig(prior_batch_size=16)
    rollout = PriorRollout(cfg)
    seen = []

    def update(obs, teacher):
        torch.testing.assert_close(teacher, obs + 1000)
        seen.extend(obs.flatten().tolist())
        return 2.

    trainer = SimpleNamespace(device='cpu', update_prior=update)
    for step in range(steps):
        obs = torch.arange(step * 8, (step + 1) * 8).float()[:, None]
        teacher = obs + 1000
        rollout.add(obs, teacher)
        obs.zero_()
        teacher.zero_()
        assert rollout.ready == (step == 15)
    metrics = rollout.update(trainer)
    rows = steps * 8
    assert metrics['prior_loss'] == 2.
    assert metrics['prior/optimizer_updates'] == ((rows + 15) // 16) * 4
    assert metrics['prior/sample_presentations'] == rows * 4
    for epoch in range(4):
        assert sorted(seen[epoch * rows:(epoch + 1) * rows]) == list(range(rows))
    assert rollout.update(trainer) == {}


@pytest.mark.parametrize('name', ['prior_batch_size', 'prior_horizon_length', 'prior_mini_epochs',
                                  'obs_curriculum_epoch_steps', 'temperature_learning_rate',
                                  'temperature_learning_rate_end'])
def test_invalid_prior_schedule(name):
    with pytest.raises(ValueError, match=name):
        FlashSACConfig(**{name: 0}).validate()


@pytest.mark.parametrize('steps,epoch', [(0, 1), (15, 1), (16, 2), (7999, 500),
                                      (8000, 501), (87983, 5499), (87984, 5500)])
def test_observation_curriculum_uses_rollout_epochs(steps, epoch):
    from run_flashsac_finetune import observation_curriculum_epoch
    assert observation_curriculum_epoch(steps, 16) == epoch
