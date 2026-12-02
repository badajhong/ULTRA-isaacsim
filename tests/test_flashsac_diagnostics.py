import copy

import torch

from learning.flashsac_cycle import LatentReplay
from learning.flashsac_diagnostics import audit_critic_batchnorm, audit_replay_batchnorm, sample_env_partition
from learning.flashsac_finetune import FlashSACConfig, FlashSACFinetune
from test_flashsac_finetune import student, batch, replay_batch


def test_bn_audit_preserves_weights_buffers_rng_and_separates_envs(student):
    cfg = FlashSACConfig(compact_critic_obs=False, hidden_dim=8, num_blocks=1,
                         critic_state_encoder_dim=8, critic_action_encoder_dim=8)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    replay = LatentReplay(80, trainer.replay_layout.storage_dim, 3, 4, 4,
                          n_step=3, store_teacher=False)
    for step in range(12):
        raw = torch.randn(4, student.obs_dim)
        packed = trainer.pack_replay(raw, torch.randn(4, student.teacher_obs_dim))
        replay.add(packed, packed + .001, torch.zeros(4, 3), None, None,
                   torch.ones(4) * .1, torch.zeros(4), torch.ones(4, dtype=torch.bool))
    rows, envs = sample_env_partition(replay, torch.tensor([3]), 16)
    assert (envs == 3).all() and replay.valid[rows, envs].all()
    before = {name: copy.deepcopy(getattr(trainer, name).state_dict())
              for name in ('actor', 'critic', 'target')}
    rng = torch.get_rng_state().clone()
    with torch.inference_mode():
        result = audit_critic_batchnorm(trainer, replay, updates=3, batch_size=8)
    assert result['calibration_env_ids'] == [0, 1, 2]
    assert result['heldout_env_ids'] == [3]
    assert [row['bn_updates'] for row in result['checkpoints']] == [0, 3]
    assert result['weights_unchanged'] and result['original_buffers_unchanged']
    assert set(result['isolated_buffer_replacements']) == {
        'state_input', 'fusion_state', 'fusion_action', 'residual'}
    assert any(value > 0 for value in result['normalized_mean_shift_by_layer'].values())
    assert torch.equal(torch.get_rng_state(), rng)
    for name, state in before.items():
        for key, value in getattr(trainer, name).state_dict().items():
            assert torch.equal(value, state[key])


def test_replay_bn_probe_does_not_change_the_next_optimizer_update(student):
    cfg = FlashSACConfig(compact_critic_obs=False, hidden_dim=8, num_blocks=1,
                         critic_state_encoder_dim=8, critic_action_encoder_dim=8)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    data = replay_batch(trainer, batch(student))
    trainer.update(data)
    control = copy.deepcopy(trainer)
    rng = torch.get_rng_state().clone()
    with torch.inference_mode():
        result = audit_replay_batchnorm(trainer, data)
    assert torch.equal(torch.get_rng_state(), rng)
    assert result['critic/q_mode_gap_mae'] > 0
    assert result['actor/paired_sample_action_mae'] > 0
    assert result['actor/input_bn_only_mean_action_mae'] > 0
    assert result['critic/state_input_only_q_gap_mae'] > 0
    assert 'critic/embedder.norm/action/std_ratio_p50' in result
    assert 'critic/embedder.norm/state/std_ratio_p50' in result
    for name in ('actor', 'critic', 'target'):
        for key, value in getattr(trainer, name).state_dict().items():
            assert torch.equal(value, getattr(control, name).state_dict()[key])
    actual = trainer.update(data)
    torch.set_rng_state(rng)
    expected = control.update(data)
    assert actual == expected
    for name in ('actor', 'critic', 'target'):
        for key, value in getattr(trainer, name).state_dict().items():
            assert torch.equal(value, getattr(control, name).state_dict()[key])
