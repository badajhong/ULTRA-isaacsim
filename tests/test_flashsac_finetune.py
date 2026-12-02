"""Regression tests for transfer, gradient ownership, replay and SAC targets."""

import copy
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ultra'))
from learning.flashsac_cycle import KLSnapshotSchedule, LatentReplay
from learning.flashsac_finetune import (
    FlashSACConfig, FlashSACFinetune, Replay, TeacherIntervention,
    build_student, categorical_target,
)


@pytest.fixture
def student():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = yaml.safe_load((ROOT / 'ultra/data/cfg/train/rlg/g1_student_vae.yaml').read_text())['params']['network']
    config['mlp']['units'] = [32, 16]
    config['vae_dim'] = 8
    config['point_cloud'].update(num_points=4, raw_obs_dim=12, hidden_dim=16, output_dim=16)
    config['modal_config'].update(token_dim=16, fusion_hidden=32, transformer_layers=1,
                                 transformer_ffn_dim=32, teacher_obs_dim=32,
                                 raw_point_obs_dim=12, task_obs_dim=24, mask_dim=62,
                                 debug_modal_layout=False)
    return build_student(config, 256, 3)


def batch(student):
    obs = torch.randn(4, student.obs_dim) * 0.1
    return dict(obs=obs, next_obs=obs + 0.01, action=torch.zeros(4, 3),
                teacher=torch.zeros(4, 3), next_teacher=torch.zeros(4, 3),
                reward=torch.ones(4, 1), terminated=torch.zeros(4, 1))


def replay_batch(trainer, data):
    packed = dict(data)
    for key in ('obs', 'next_obs'):
        raw = data[key]
        teacher_obs = torch.randn(len(raw), trainer.actor.student.teacher_obs_dim)
        packed[key] = trainer.pack_replay(raw, teacher_obs)
    return packed


@pytest.mark.parametrize('mode', ['checkpoint', 'flashsac'])
@pytest.mark.parametrize('cycle', [True, False])
def test_gradient_ownership_and_checkpoint_roundtrip(student, mode, cycle, tmp_path):
    config = FlashSACConfig(compact_critic_obs=False, decoder_init=mode, cycle_mode=cycle, hidden_dim=16, num_blocks=1, num_bins=11)
    trainer = FlashSACFinetune(student, 3, config, 'cpu')
    data = batch(student)
    frozen = {k: v.clone() for k, v in trainer.reference.state_dict().items()}
    encoder = copy.deepcopy(student.encoder_net.state_dict())
    assert not hasattr(student, 'rl_finetune_film')
    prior_before = [p.detach().clone() for p in trainer.prior_parameters]
    trainer.update_prior(data['obs'], torch.randn(4, 32))
    assert any(not torch.equal(a, b) for a, b in zip(prior_before, trainer.prior_parameters))
    prior_before = [p.detach().clone() for p in trainer.prior_parameters]
    decoder_before = [p.detach().clone() for p in trainer.decoder_parameters]
    critic_before = [p.detach().clone() for p in trainer.critic.parameters()]
    data = replay_batch(trainer, data)
    metrics = trainer.update(data)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert all(torch.equal(a, b) for a, b in zip(prior_before, trainer.prior_parameters))
    assert any(not torch.equal(a, b) for a, b in zip(decoder_before, trainer.decoder_parameters))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, trainer.critic.parameters()))
    assert all(torch.equal(v, trainer.reference.state_dict()[k]) for k, v in frozen.items())
    assert all(torch.equal(v, student.encoder_net.state_dict()[k]) for k, v in encoder.items())
    assert all(not p.requires_grad for p in student.encoder_net.parameters())
    with torch.no_grad():
        expected = trainer.act(trainer.replay_layout.unpack(data['obs'])[0], deterministic=True)[0]
    intervention = TeacherIntervention(4, 'cpu', config)
    trainer.save(tmp_path / 'checkpoint.pth', {}, intervention)
    trainer.update(data)
    trainer.restore(torch.load(tmp_path / 'checkpoint.pth', weights_only=False), intervention)
    with torch.no_grad():
        actual = trainer.act(trainer.replay_layout.unpack(data['obs'])[0], deterministic=True)[0]
    torch.testing.assert_close(actual, expected)


def test_checkpoint_decoder_preserves_deterministic_action(student):
    config = FlashSACConfig(compact_critic_obs=False, decoder_init='checkpoint', hidden_dim=16, num_blocks=1)
    obs = batch(student)['obs']
    student.eval()
    with torch.no_grad():
        expected = student.forward_deploy(obs, torch.zeros(4, student.vae_dim)).clamp(-0.999999, 0.999999)
    trainer = FlashSACFinetune(student, 3, config, 'cpu')
    with torch.no_grad():
        actual = trainer.act(trainer.encode(obs), deterministic=True)[0]
    torch.testing.assert_close(actual, expected)


def test_replay_copies_terminal_observations_and_wraps():
    replay = Replay(3, 2, 1)
    obs = torch.tensor([[1., 2.], [3., 4.]])
    def add(next_obs):
        replay.add(obs=obs, next_obs=next_obs, action=torch.zeros(2, 1),
                   teacher=torch.zeros(2, 1), next_teacher=torch.zeros(2, 1),
                   reward=torch.ones(2), terminated=torch.tensor([1, 0]))
    final = obs + 10
    add(final)
    final.zero_()  # Simulate environment.reset overwriting its buffers.
    torch.testing.assert_close(replay.data['next_obs'][:2], obs + 10)
    assert replay.data['terminated'][1] == 0  # Time limits still bootstrap.
    add(obs + 20)
    assert replay.size == 3 and replay.position == 1
    torch.testing.assert_close(replay.data['next_obs'][0], obs[1] + 20)


def test_distributional_target_terminal_and_timeout():
    log_probs = torch.log(torch.tensor([[0., 1., 0.], [0., 1., 0.]]).clamp_min(1e-30))
    target = categorical_target(log_probs, torch.tensor([0., 0.]), torch.tensor([1., 0.]),
                                torch.tensor([-1., -1.]), 1., -1., 1.)
    torch.testing.assert_close(target.sum(-1), torch.ones(2))
    torch.testing.assert_close(target[0], torch.tensor([0., 1., 0.]), atol=1e-6, rtol=0)
    torch.testing.assert_close(target[1], torch.tensor([0., 0., 1.]), atol=1e-6, rtol=0)


def test_intervention_mixed_envs_and_decay_to_zero():
    config = FlashSACConfig(compact_critic_obs=False, intervention_rate_init=0.6)
    intervention = TeacherIntervention(4, 'cpu', config)
    action = torch.zeros(4, 3)
    teacher = torch.ones(4, 3)
    executed, selected = intervention.select(action, action, teacher, 0.)
    assert selected.tolist() == [False, True, False, True]
    torch.testing.assert_close(executed[selected], teacher[selected])
    executed, selected = intervention.select(action, action, teacher, 1.)
    assert not selected.any()
    torch.testing.assert_close(executed, action)


def test_bad_checkpoint_fails_before_training(student):
    # Same tensor names with incompatible shapes must not silently skip transfer.
    import yaml
    config = yaml.safe_load((ROOT / 'ultra/data/cfg/train/rlg/g1_student_vae.yaml').read_text())['params']['network']
    saved = {'model': {'a2c_network.' + k: v for k, v in student.state_dict().items()}}
    with pytest.raises(ValueError, match='checkpoint/config mismatch'):
        build_student(config, 256, 3, saved)


def schedule_config(**overrides):
    return FlashSACConfig(compact_critic_obs=False, **dict(dict(snapshot_min_iters=4, snapshot_max_iters=12,
                                      plateau_window=2, plateau_patience=2,
                                      plateau_check_interval=1), **overrides))


def test_kl_plateau_waits_for_minimum_and_patience():
    schedule = KLSnapshotSchedule(schedule_config())
    for _ in range(3):
        schedule.observe(1., 1)
        assert schedule.replacement_reason() is None
    schedule.observe(1., 1)
    assert schedule.streak == 1 and schedule.replacement_reason() is None
    schedule.observe(1., 1)
    assert schedule.replacement_reason() == 'kl_plateau'
    assert schedule.improvement == 0
    schedule.reset()
    assert schedule.age == 0 and not schedule.history and schedule.streak == 0


@pytest.mark.parametrize('values', [[16, 8, 4, 2, 1], [1, 2, 4, 8, 16]])
def test_kl_large_improvement_or_regression_is_not_plateau(values):
    schedule = KLSnapshotSchedule(schedule_config())
    for value in values:
        schedule.observe(value, 1)
        assert schedule.replacement_reason() is None


def test_kl_maximum_overrides_windows_and_invalid_metrics():
    schedule = KLSnapshotSchedule(schedule_config(snapshot_max_iters=4, plateau_window=20))
    for _ in range(4):
        schedule.observe(float('nan'), 1)
    assert schedule.replacement_reason() == 'snapshot_max'
    assert not schedule.history


def test_kl_windows_weight_counts_and_restore_decision():
    config = schedule_config(plateau_tol=0.01, plateau_patience=1)
    schedule = KLSnapshotSchedule(config)
    # Both windows have weighted mean 1.1, despite different per-iteration means.
    for total, count in [(10, 9), (1, 1), (5.5, 5), (5.5, 5)]:
        schedule.observe(total, count)
    restored = KLSnapshotSchedule(config)
    restored.load_state_dict(schedule.state_dict())
    assert restored.replacement_reason() == 'kl_plateau'
    assert restored.state_dict() == schedule.state_dict()


def add_row(replay, current, following=None, valid=True, terminated=False):
    following = current + 1 if following is None else following
    replay.add(obs=torch.tensor([[float(current)]]), next_obs=torch.tensor([[float(following)]]),
               action=torch.zeros(1, 1), teacher=torch.tensor([[float(current)]]),
               next_teacher=torch.tensor([[float(following)]]), reward=torch.ones(1),
               terminated=torch.tensor([terminated]), valid=torch.tensor([valid]))


def test_latent_fifo_handover_excludes_mixed_generations_and_wraps():
    replay = LatentReplay(10, 1, 1, 1, min_length=2)
    allocation = replay.obs.data_ptr()
    for t in range(4):
        add_row(replay, t)
    replay.begin_generation()
    assert replay.sample_generation == 0 and replay.generation == 1
    add_row(replay, 100)
    old = replay.sample(100, 'cpu')
    assert old['obs'].max() <= 2 and old['next_obs'].max() <= 3
    with pytest.raises(RuntimeError, match='learning_starts'):
        replay.finish_generation()
    add_row(replay, 101)
    replay.finish_generation()
    assert replay.sample_generation == 1
    for t in range(102, 120):
        add_row(replay, t)
    new = replay.sample(100, 'cpu')
    assert new['obs'].min() >= 100
    torch.testing.assert_close(new['next_obs'], new['obs'] + 1)
    assert replay.obs.data_ptr() == allocation
    assert replay.obs.dtype == torch.float16
    assert replay.size == 9  # One state slot is reserved for bootstrapping.
    assert not hasattr(replay, 'next_obs')


def test_latent_replay_preserves_timeout_state_across_reset():
    replay = LatentReplay(6, 1, 1, 1, min_length=1)
    add_row(replay, 1, following=9, terminated=False)
    add_row(replay, 100, following=101, valid=False)
    # The reset row is excluded and still holds the preceding terminal state.
    sampled = replay.sample(20, 'cpu')
    assert (sampled['obs'] == 1).all() and (sampled['next_obs'] == 9).all()
    assert (sampled['terminated'] == 0).all()
    add_row(replay, 101)
    assert replay.size == 2
    assert replay.obs[1, 0, 0] == 9


def test_snapshot_is_frozen_until_swap_and_handover_defers_next_swap(student, tmp_path):
    config = schedule_config(snapshot_min_iters=1, snapshot_max_iters=1,
                             snapshot_update_mode='max_only', hidden_dim=16, num_blocks=1)
    trainer = FlashSACFinetune(student, 3, config, 'cpu')
    raw = batch(student)['obs']
    initial = trainer.encode(raw).clone()
    trainer.update_prior(raw, torch.randn(4, 32))
    torch.testing.assert_close(trainer.encode(raw), initial, rtol=0, atol=0)
    assert not torch.equal(trainer.actor.encode(raw, trainer.prior_ema), initial)
    replay = LatentReplay(10, 1, 1, 1, min_length=2)
    for t in range(4):
        add_row(replay, t)
    metrics = trainer.advance_cycle(replay)
    assert metrics['cycle/replacement_reason'] == 'snapshot_max'
    assert trainer.snapshot_generation == 1 and replay.filling
    torch.testing.assert_close(trainer.encode(raw), trainer.actor.encode(raw, trainer.prior_ema))
    trainer.advance_cycle(replay)
    assert trainer.snapshot_generation == 1  # Even max_iters waits for handover.
    intervention = TeacherIntervention(4, 'cpu', config)
    trainer.save(tmp_path / 'cycle.pth', {}, intervention)
    saved = torch.load(tmp_path / 'cycle.pth', weights_only=False)
    trainer.schedule.reset()
    trainer.snapshot_generation = 0
    trainer.restore(saved, intervention)
    assert trainer.snapshot_generation == 1 and trainer.schedule.age == 1
    assert all(not p.requires_grad for p in trainer.snapshot.parameters())


@pytest.mark.parametrize('mode', ['checkpoint', 'flashsac'])
def test_compact_decoder_matches_full_observation_path(student, mode):
    config = FlashSACConfig(compact_critic_obs=False, decoder_init=mode, hidden_dim=16, num_blocks=1)
    trainer = FlashSACFinetune(student, 3, config, 'cpu')
    raw = batch(student)['obs']
    with torch.no_grad():
        expected = trainer.actor(raw, deterministic=True)[0]
        actual = trainer.act(trainer.encode(raw), deterministic=True)[0]
    torch.testing.assert_close(actual, expected)
    assert trainer.state_dim < student.obs_dim


@pytest.mark.parametrize('version', ['v1', 'v2', 'v3'])
def test_legacy_checkpoint_cannot_silently_resume_changed_sac(student, tmp_path, version):
    config = FlashSACConfig(compact_critic_obs=False, hidden_dim=16, num_blocks=1)
    trainer = FlashSACFinetune(student, 3, config, 'cpu')
    intervention = TeacherIntervention(4, 'cpu', config)
    trainer.save(tmp_path / 'legacy.pth', {}, intervention)
    legacy = torch.load(tmp_path / 'legacy.pth', weights_only=False)
    legacy['format'] = 'ultra_flashsac_finetune_' + version
    with pytest.raises(ValueError, match='exact resume requires a v4'):
        trainer.restore(legacy, intervention)


def test_vendored_flashsac_hashes():
    import hashlib
    import json
    root = ROOT / 'ultra/learning/flashsac_upstream'
    manifest = json.loads((root / 'SOURCE.json').read_text())
    for name, info in manifest['files'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == info['vendored_sha256'], name


def test_actor_critic_dimensions_and_branches_are_independent(student):
    cfg = FlashSACConfig(compact_critic_obs=False, actor_hidden_dim=12, critic_hidden_dim=20,
                         actor_num_blocks=1, critic_num_blocks=3,
                         critic_state_encoder_dim=24, critic_action_encoder_dim=8)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    assert trainer.actor.decoder.embedder.w.w.weight.shape == (12, trainer.state_dim)
    assert trainer.critic.state_projection.weight.shape == (2, 24, student.teacher_obs_dim + student.obs_dim + student.mask_dim)
    assert trainer.critic.action_projection.weight.shape == (2, 8, 3)
    assert trainer.critic.embedder.w.weight.shape == (2, 20, 32)
    assert len(trainer.actor.decoder.encoder) == 1 and len(trainer.critic.encoder) == 3
    state = student._build_critic_input(batch(student)['obs'], torch.randn(4, student.teacher_obs_dim))
    q, info = trainer.critic(state, torch.zeros(4, 3), training=False)
    assert q.shape == (2, 4) and info['log_prob'].shape == (2, 4, 101)


def test_checkpoint_architecture_distinguishes_actor_input_and_cached_skip_inputs(student):
    trainer = FlashSACFinetune(student, 3, FlashSACConfig(compact_critic_obs=False, decoder_init='checkpoint'), 'cpu')
    shape = trainer.architecture()
    assert shape['actor_input_dim'] == student.actor_encoder[0].in_features
    assert shape['cached_state_dim'] == shape['actor_input_dim'] + student.local_goal_dim + 1
    assert shape['critic_state_dim'] == student.teacher_obs_dim + student.obs_dim + student.mask_dim
    assert shape['actor_hidden_dim'] is None and shape['actor_num_blocks'] is None
    assert shape['checkpoint_actor_mlp_units'] == [32, 16]


def test_state_bn_momentum_changes_only_online_critic_input_and_resumes(student, tmp_path):
    from learning.flashsac_upstream.layer import UnitBatchNorm, EnsembleUnitBatchNorm
    cfg = FlashSACConfig(compact_critic_obs=False, hidden_dim=8, num_blocks=1,
                         critic_state_encoder_dim=8, critic_action_encoder_dim=8,
                         critic_state_bn_momentum=.04)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    for prefix in ('critic', 'target', 'actor'):
        for name, module in getattr(trainer, prefix).named_modules():
            if isinstance(module, (UnitBatchNorm, EnsembleUnitBatchNorm)):
                assert module.momentum == (.04 if (prefix, name) == ('critic', 'state_norm') else .01)
    intervention = TeacherIntervention(4, 'cpu', cfg)
    trainer.save(tmp_path / 'bn.pth', {}, intervention)
    saved = torch.load(tmp_path / 'bn.pth', weights_only=False)
    trainer.restore(saved, intervention)
    assert trainer.critic.state_norm.momentum == .04
    saved['config'].pop('critic_state_bn_momentum')
    with pytest.raises(ValueError, match='same FlashSAC options'):
        trainer.restore(saved, intervention)
    original_cfg = FlashSACConfig(compact_critic_obs=False, hidden_dim=8, num_blocks=1,
                                  critic_state_encoder_dim=8, critic_action_encoder_dim=8)
    original = FlashSACFinetune(copy.deepcopy(student), 3, original_cfg, 'cpu')
    original.restore(saved, TeacherIntervention(4, 'cpu', original_cfg))
    assert original.critic.state_norm.momentum == .01


@pytest.mark.parametrize('mode', ['entropy', 'cosil', 'cosil_entropy'])
def test_delayed_actor_temperature_and_beta_ownership(student, mode):
    cfg = FlashSACConfig(actor_update_period=2, compact_critic_obs=False, hidden_dim=16, num_blocks=1, cosil_mode=mode)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    data = batch(student)
    data = replay_batch(trainer, data)
    alpha, beta = trainer.log_alpha.clone(), trainer.log_beta.clone()
    trainer.update(data)
    assert torch.equal(alpha, trainer.log_alpha) == (mode == 'cosil')
    assert torch.equal(beta, trainer.log_beta) == (mode == 'entropy')
    actor = copy.deepcopy(trainer.actor.state_dict())
    alpha, beta = trainer.log_alpha.clone(), trainer.log_beta.clone()
    critic = [p.clone() for p in trainer.critic.parameters()]
    metrics = trainer.update(data)
    assert 'actor_loss' not in metrics
    assert all(torch.equal(v, trainer.actor.state_dict()[k]) for k, v in actor.items())
    assert torch.equal(alpha, trainer.log_alpha) and torch.equal(beta, trainer.log_beta)
    assert any(not torch.equal(a, b) for a, b in zip(critic, trainer.critic.parameters()))


def test_nstep_rewards_timeout_termination_and_intervention():
    replay = LatentReplay(40, 1, 1, 4, min_length=4, n_step=3, gamma=0.9)
    for step in range(4):
        # env 0: ordinary, 1: timeout at step 1, 2: terminal at step 1,
        # env 3: teacher takes over at step 1 (stop BEFORE that reward).
        replay.add(obs=torch.full((4, 1), float(step)), next_obs=torch.full((4, 1), float(step + 1)),
                   teacher=torch.zeros(4, 1), next_teacher=torch.zeros(4, 1), action=torch.zeros(4, 1),
                   reward=torch.full((4,), float(step + 1)), valid=torch.ones(4, dtype=torch.bool),
                   terminated=torch.tensor([False, False, step == 1, False]),
                   done=torch.tensor([False, step == 1, step == 1, False]),
                   intervened=torch.tensor([False, False, False, step == 1]))
    sampled = replay.gather(torch.zeros(4, dtype=torch.long), torch.arange(4), 'cpu')
    torch.testing.assert_close(sampled['reward'].flatten(), torch.tensor([1 + .9 * 2 + .81 * 3, 2.8, 2.8, 1.]))
    torch.testing.assert_close(sampled['next_obs'].flatten(), torch.tensor([3., 2., 2., 1.]))
    bootstrap = .9**3 * (1 - sampled['terminated'].flatten())
    torch.testing.assert_close(bootstrap, torch.tensor([.9**3, .9**2, 0., .9]))


def test_nstep_generation_handover_never_crosses_snapshot_boundary():
    replay = LatentReplay(16, 1, 1, 1, min_length=3, n_step=3)
    for step in range(6):
        add_row(replay, step)
    assert replay.can_begin_generation()
    replay.begin_generation()
    for step in range(5):
        add_row(replay, 100 + step)
        old = replay.sample(100, 'cpu')
        assert old['obs'].max() <= 2 and old['next_obs'].max() <= 5
        assert replay.can_sample()
    assert replay.new_generation_rows() == 3
    replay.finish_generation()
    for step in range(105, 150):
        add_row(replay, step)
    sampled = replay.sample(100, 'cpu')
    torch.testing.assert_close(sampled['next_obs'], sampled['obs'] + 3)
    assert sampled['obs'].min() >= 100
    assert replay.size == replay.T - 3


def test_learning_starts_counts_valid_complete_nstep_rows():
    replay = LatentReplay(20, 1, 1, 1, min_length=3, n_step=3)
    for step in range(5):
        add_row(replay, step, valid=step != 1)
    assert replay.size == 2 and not replay.can_sample()
    add_row(replay, 5)
    assert replay.size == 3 and replay.can_sample()


def test_lr_reward_stats_and_update_phase_survive_resume(student, tmp_path):
    config = FlashSACConfig(actor_update_period=2, compact_critic_obs=False, hidden_dim=16, num_blocks=1)
    trainer = FlashSACFinetune(student, 3, config, 'cpu')
    trainer.configure_budget(100)
    trainer.reward_normalizer.update_reward_stats(torch.arange(4.), torch.zeros(4), torch.zeros(4))
    data = batch(student)
    data = replay_batch(trainer, data)
    trainer.update(data)
    trainer.final_sac_active, trainer.final_sac_completed = True, 7
    intervention = TeacherIntervention(4, 'cpu', config)
    trainer.save(tmp_path / 'resume.pth', {}, intervention)
    expected = torch.load(tmp_path / 'resume.pth', weights_only=False)
    trainer.update(data)
    trainer.restore(expected, intervention)
    assert trainer.update_step == 1 and trainer.final_sac_completed == 7
    assert trainer.final_sac_active
    assert trainer.schedulers['critic'].last_epoch == 1
    assert trainer.actor_optimizer.param_groups[0]['lr'] == expected['actor_optimizer']['param_groups'][0]['lr']
    torch.testing.assert_close(trainer.reward_normalizer.G_rms.var, expected['reward_normalizer']['var'])
    assert torch.count_nonzero(trainer.reward_normalizer.G_r) == 0
    assert 'actor_loss' not in trainer.update(data)  # Preserve delayed actor phase.


def _teach_upstream():
    """Load the local reference without importing TEACH's simulator package."""
    import importlib.util
    path = ROOT.parent / 'TEACH/active_adaptation/learning/flashsac/flashsac_upstream/__init__.py'
    if not path.exists():
        pytest.skip('Local TEACH checkout is needed for the differential audit')
    name = '_teach_flashsac_reference'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    import importlib
    return tuple(importlib.import_module(name + '.' + part) for part in ('agent', 'network', 'utils_network'))


@pytest.mark.parametrize('temperature_factor', [5, 10])
def test_temperature_lr_schedule_is_independent_and_resumes(student, tmp_path, temperature_factor):
    cfg = FlashSACConfig(compact_critic_obs=False, hidden_dim=16, num_blocks=1,
                         critic_state_encoder_dim=16, critic_action_encoder_dim=16,
                         actor_update_period=2, temperature_learning_rate=temperature_factor * 1e-4,
                         temperature_learning_rate_end=temperature_factor * 1e-5)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    trainer.configure_budget(20)
    for name in ('actor', 'critic', 'beta'):
        assert getattr(trainer, name + '_optimizer').param_groups[0]['lr'] == pytest.approx(1e-4)
    assert trainer.alpha_optimizer.param_groups[0]['lr'] == pytest.approx(temperature_factor * 1e-4)
    data = replay_batch(trainer, batch(student))
    for _ in range(3):
        trainer.update(data)
    assert trainer.schedulers['alpha'].last_epoch == 2
    assert trainer.schedulers['critic'].last_epoch == 3
    assert trainer.alpha_optimizer.param_groups[0]['lr'] == pytest.approx(
        temperature_factor * trainer.actor_optimizer.param_groups[0]['lr'])
    intervention = TeacherIntervention(4, 'cpu', cfg)
    trainer.save(tmp_path / 'temperature.pth', {}, intervention)
    saved = torch.load(tmp_path / 'temperature.pth', weights_only=False)
    trainer.update(data)
    trainer.restore(saved, intervention)
    assert trainer.alpha_optimizer.param_groups[0]['lr'] == saved['alpha_optimizer']['param_groups'][0]['lr']
    assert trainer.schedulers['alpha'].last_epoch == 2
    for name in ('actor', 'critic', 'alpha', 'beta'):
        optimizer = getattr(trainer, name + '_optimizer')
        scheduler = trainer.schedulers[name]
        final_step = 40 if name == 'critic' else 20
        while scheduler.last_epoch < final_step:
            optimizer.step()
            scheduler.step()
        expected = temperature_factor * 1e-5 if name == 'alpha' else 1e-5
        assert optimizer.param_groups[0]['lr'] == pytest.approx(expected)
    del saved['config']['obs_curriculum_epoch_steps']
    with pytest.raises(ValueError, match='predates the observation curriculum fix'):
        trainer.restore(saved, intervention)


def test_higher_temperature_lr_reduces_alpha_faster_for_high_entropy(student):
    # Controlled optimizer experiment: identical entropy and initial alpha.
    # This tests response direction/speed, not environment learning performance.
    values = []
    for lr in (1e-4, 5e-4):
        cfg = FlashSACConfig(compact_critic_obs=False, hidden_dim=16, num_blocks=1,
                             critic_state_encoder_dim=16, critic_action_encoder_dim=16,
                             temperature_learning_rate=lr)
        trainer = FlashSACFinetune(copy.deepcopy(student), 3, cfg, 'cpu')
        for _ in range(100):
            trainer._step('alpha', trainer.log_alpha.exp() * (17.58 - trainer.target_entropy))
        values.append(trainer.log_alpha.exp().item())
    assert 0 < values[1] < values[0] < .01


@pytest.mark.parametrize('actor_period', [1, 2])
@pytest.mark.parametrize('normalize_reward', [False, True])
def test_entropy_update_matches_teach_upstream_numerically(student, actor_period, normalize_reward):
    from types import SimpleNamespace
    agent, network, utils = _teach_upstream()
    config = FlashSACConfig(actor_update_period=actor_period, compact_critic_obs=False, hidden_dim=16, num_blocks=1, normalize_reward=normalize_reward,
                            critic_state_encoder_dim=16, critic_action_encoder_dim=16)
    trainer = FlashSACFinetune(student, 3, config, 'cpu')
    def wrap(model, source=None):
        return utils.Network(model, torch.optim.Adam(model.parameters(), lr=config.learning_rate) if source is None else None,
                             use_weight_normalization=True, ema_source=source,
                             ema_tau=config.tau if source is not None else None)
    actor = wrap(copy.deepcopy(trainer.actor.decoder))
    critic = wrap(copy.deepcopy(trainer.critic))
    target = wrap(copy.deepcopy(trainer.target), critic)
    temperature = network.FlashSACTemperature(config.alpha_init)
    temperature = utils.Network(temperature, torch.optim.Adam(temperature.parameters(), lr=config.temperature_learning_rate))
    cfg = SimpleNamespace(actor_bc_alpha=0, use_amp=False, temp_target_entropy=trainer.target_entropy,
                          critic_min_v=config.value_min, critic_max_v=config.value_max,
                          critic_num_bins=config.num_bins, gamma=config.gamma, n_step=config.n_step)
    data = batch(student)
    data = replay_batch(trainer, data)
    actor_obs, critic_obs = trainer.replay_layout.unpack(data['obs'])
    actor_next, critic_next = trainer.replay_layout.unpack(data['next_obs'])
    original = dict(observation=critic_obs, next_observation=critic_next,
                    actor_observation=actor_obs, actor_next_observation=actor_next,
                    action=data['action'], reward=data['reward'].flatten(), terminated=data['terminated'].flatten())
    if normalize_reward:
        trainer.reward_normalizer.update_reward_stats(
            torch.tensor([-20., -1., 2., 10.]), torch.tensor([True, False, False, False]),
            torch.tensor([False, False, True, False]))
        original['reward'] = trainer.reward_normalizer.normalize_rewards(original['reward'])
    for step in range(4):
        torch.manual_seed(412 + step)
        actual = trainer.update(data)
        torch.manual_seed(412 + step)
        expected = agent._update_networks(original, actor, critic, target, temperature, cfg,
                                          step % actor_period == 0, torch.device('cpu'), None)
        assert actual['critic_loss'] == pytest.approx(expected['critic/loss'].item(), abs=2e-6)
        for ours, reference in ((trainer.actor.decoder, actor.network), (trainer.critic, critic.network),
                                (trainer.target, target.network)):
            for key, value in ours.state_dict().items():
                torch.testing.assert_close(value, reference.state_dict()[key], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(trainer.log_alpha.exp().view(1), temperature(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize('mode', ['cosil', 'cosil_entropy'])
def test_cosil_update_matches_teach_numerically(student, mode):
    import ast
    from types import SimpleNamespace
    from learning.flashsac_upstream.distribution import safe_tanh_log_det_jacobian
    agent, network, utils = _teach_upstream()
    source = (ROOT.parent / 'TEACH/active_adaptation/learning/flashsac/dagger_cosil_joint_flashsac_vel_finetune.py').read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)
               and n.name == 'DAggerCoSILJointFlashSACVelFinetune')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in
               ('_sample_student', '_optimizer_step', '_cosil_update_networks')]
    update_module = sys.modules[agent.__package__ + '.update']
    namespace = dict(torch=torch, safe_tanh_log_det_jacobian=safe_tanh_log_det_jacobian,
                     **{name: getattr(update_module, name) for name in
                        ('_select_min_q_log_probs', '_compute_categorical_td_target',
                         'update_target_network', 'update_temperature')})
    exec(compile(ast.Module(body=methods, type_ignores=[]), '<TEACH CoSIL reference>', 'exec'), namespace)
    Reference = type('Reference', (), {n.name: namespace[n.name] for n in methods})
    cfg = FlashSACConfig(actor_update_period=2, compact_critic_obs=False, hidden_dim=16, num_blocks=1, cosil_mode=mode, normalize_reward=False,
                         critic_state_encoder_dim=16, critic_action_encoder_dim=16)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    reference = Reference()
    reference.cfg, reference.device = cfg, torch.device('cpu')
    reference.flash_cfg = SimpleNamespace(use_amp=False, gamma=cfg.gamma, n_step=cfg.n_step,
        critic_num_bins=cfg.num_bins, critic_min_v=cfg.value_min, critic_max_v=cfg.value_max,
        temp_target_entropy=trainer.target_entropy)
    def wrap(model, source=None, lr=None):
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate if lr is None else lr) if source is None else None
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.) if optimizer else None
        return utils.Network(model, optimizer, scheduler, use_weight_normalization=True,
                             ema_source=source, ema_tau=cfg.tau if source is not None else None)
    reference._student = wrap(copy.deepcopy(trainer.actor.decoder))
    reference._critic = wrap(copy.deepcopy(trainer.critic))
    reference._target_critic = wrap(copy.deepcopy(trainer.target), reference._critic)
    reference._temperature = wrap(network.FlashSACTemperature(cfg.alpha_init), lr=cfg.temperature_learning_rate)
    reference._beta = wrap(network.FlashSACTemperature(cfg.beta_init))
    data = batch(student)
    data = replay_batch(trainer, data)
    actor_obs, critic_obs = trainer.replay_layout.unpack(data['obs'])
    actor_next, critic_next = trainer.replay_layout.unpack(data['next_obs'])
    original = dict(observation=critic_obs, next_observation=critic_next,
                    actor_observation=actor_obs, actor_next_observation=actor_next,
                    action=data['action'], reward=data['reward'].flatten(), terminated=data['terminated'].flatten())
    reference._cosil_teacher_actions = lambda batch, update: (data['teacher'], data['next_teacher'])
    for step in range(4):
        torch.manual_seed(812 + step)
        actual = trainer.update(data)
        torch.manual_seed(812 + step)
        expected = reference._cosil_update_networks(original, step % 2 == 0)
        assert actual['critic_loss'] == pytest.approx(expected['critic/loss'].item(), abs=2e-6)
        for ours, theirs in ((trainer.actor.decoder, reference._student.network),
                             (trainer.critic, reference._critic.network),
                             (trainer.target, reference._target_critic.network)):
            for key, value in ours.state_dict().items():
                torch.testing.assert_close(value, theirs.state_dict()[key], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(trainer.log_alpha.exp().view(1), reference._temperature(), atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(trainer.log_beta.exp().view(1), reference._beta(), atol=1e-7, rtol=1e-6)


def test_intervention_threshold_uses_teach_exponential_update():
    import math
    cfg = FlashSACConfig(compact_critic_obs=False, intervention_rate_init=.6, intervention_rate_end=.6,
                         intervention_update_steps=4)
    intervention = TeacherIntervention(4, 'cpu', cfg)
    for _ in range(3):
        intervention.select(torch.zeros(4, 3), torch.zeros(4, 3), torch.ones(4, 3), 0.)
        assert intervention.threshold == cfg.intervention_tau_init
    intervention.select(torch.zeros(4, 3), torch.zeros(4, 3), torch.ones(4, 3), 0.)
    assert intervention.threshold == pytest.approx(.5 * math.exp(1 - .6))


@pytest.mark.parametrize('prior_horizon,prior_epochs', [(1, 1), (3, 4)])
@pytest.mark.parametrize('stop_after', [0, 4])
def test_runner_finishes_handover_then_counts_frozen_prior_tail(student, tmp_path, monkeypatch,
                                                              prior_horizon, prior_epochs, stop_after):
    import run_flashsac_finetune as runner
    from types import SimpleNamespace
    config = FlashSACConfig(compact_critic_obs=False, hidden_dim=16, num_blocks=1, critic_state_encoder_dim=16,
        critic_action_encoder_dim=16, learning_starts=4, replay_capacity=80,
        batch_size=4, updates_per_step=1, prior_batch_size=4, prior_horizon_length=prior_horizon,
        prior_mini_epochs=prior_epochs, final_sac_steps=2,
        snapshot_min_iters=1, snapshot_max_iters=1, snapshot_update_mode='max_only')
    class Environment:
        num_envs = 4
        def __init__(self):
            self.t = 0
        def reset(self, ids=None):
            return torch.full((4, student.obs_dim), self.t / 100.), dict(
                mus=torch.zeros(4, 3), teacher_obs=torch.ones(4, 32) * .1)
        def step(self, action):
            self.t += 1
            obs, expert = self.reset()
            return obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), dict(terminate=torch.zeros(4)), expert
    env = Environment()
    curriculum_epochs = []
    task = SimpleNamespace(model=torch.nn.Identity(), update_obs_keep_probabilities=curriculum_epochs.append)
    monkeypatch.setitem(sys.modules, 'utils.parse_task', SimpleNamespace(parse_task_distill=lambda *args: (task, env)))
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: None)
    monkeypatch.setattr(runner, 'parse_sim_params', lambda *args: None)
    args = SimpleNamespace(rl_device='cpu', total_frames=20, resume_training='',
                           output_path=str(tmp_path), log_every=1, save_every=100,
                           stop_after_steps=stop_after, bn_diagnostics_every=1)
    runner.train(args, config, {}, {}, student, dict(action_dim=3, obs_dim=student.obs_dim))
    saved = torch.load(next(tmp_path.glob('*/last.pth')), weights_only=False)
    if stop_after:
        assert saved['steps'] == stop_after and not saved['final_sac_active']
        assert saved['schedule_updates'] == 7  # Full 5-step budget plus 2-step tail, not shortened.
        return
    # Swap at step 4, nominal budget at step 5, n-step generation ready at step 7.
    # Only subsequent eligible steps 8 and 9 count toward the two-step SAC tail.
    assert saved['snapshot_generation'] == 1
    assert saved['steps'] == 9 and saved['final_sac_completed'] == 2
    assert saved['final_sac_active']
    assert curriculum_epochs == [1] * 9  # Independent of prior_horizon=1 or 3.
    assert all(value['step'] == 5 * prior_epochs for value in saved['prior_optimizer']['state'].values())


def test_nstep_replay_matches_teach_gather_with_resets_and_wraparound():
    import ast
    _teach_upstream()  # Skip cleanly if the reference checkout is unavailable.
    path = ROOT.parent / 'TEACH/active_adaptation/learning/flashsac/dagger_cosil_joint_flashsac_vel_finetune.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == 'InterventionNStepReplay')
    namespace = dict(torch=torch, _check_ram=lambda *args: None)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    reference = namespace['InterventionNStepReplay'](4, 2, 1, 3, .99, 48, 4, 16, 'cpu')
    replay = LatentReplay(48, 2, 1, 4, 4, n_step=3, gamma=.99, obs_dtype=torch.float32)
    previous_done = torch.zeros(4, dtype=torch.bool)
    for step in range(30):
        torch.manual_seed(1000 + step)
        obs = torch.randn(4, 2)
        next_obs = torch.randn(4, 2)
        action, reward = torch.randn(4, 1), torch.rand(4)
        done, intervened = torch.rand(4) < .3, torch.rand(4) < .3
        terminated = done & (torch.rand(4) < .5)
        valid = ~previous_done
        replay.add(obs, next_obs, action, torch.zeros(4, 1), torch.zeros(4, 1), reward,
                   terminated, valid, done=done, intervened=intervened)
        reference.add(obs, next_obs, action, reward, torch.ones(4), done, terminated, valid, intervened)
        previous_done = done
        if step >= 4:
            row = torch.tensor([step - 4, step - 3, step - 2]) % replay.T
            env = torch.tensor([0, 1, 3])
            actual, expected = replay.gather(row, env, 'cpu'), reference.gather(row, env)
            for ours, theirs in [('obs', 'observation'), ('next_obs', 'next_observation'),
                                ('action', 'action'), ('reward', 'reward'), ('terminated', 'terminated')]:
                torch.testing.assert_close(actual[ours].reshape(-1), expected[theirs].reshape(-1))


def test_balanced_critic_is_the_same_class_implementation_as_teach():
    import ast
    _teach_upstream()
    source = ROOT.parent / 'TEACH/active_adaptation/learning/flashsac/flashsac_vel_flat.py'
    copied = ROOT / 'ultra/learning/flashsac_critic.py'
    def definition(path):
        return next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.ClassDef) and node.name == 'EncoderDoubleCritic')
    assert ast.dump(definition(source)) == ast.dump(definition(copied))


@pytest.mark.parametrize('mode', ['flashsac', 'checkpoint'])
def test_packed_state_restores_actor_and_original_privileged_critic(student, mode):
    trainer = FlashSACFinetune(student, 3, FlashSACConfig(compact_critic_obs=False, decoder_init=mode, hidden_dim=16), 'cpu')
    raw = torch.randn(4, student.obs_dim)
    teacher = torch.randn(4, student.teacher_obs_dim)
    actor = trainer.encode(raw)
    expected_critic = student._build_critic_input(raw, teacher)
    packed = trainer.pack_replay(raw, teacher, actor)
    restored_actor, restored_critic = trainer.replay_layout.unpack(packed)
    torch.testing.assert_close(restored_actor, actor, atol=0, rtol=0)
    torch.testing.assert_close(restored_critic, expected_critic, atol=0, rtol=0)
    assert packed.shape[-1] == student.teacher_obs_dim + student.obs_dim + student.vae_dim
    assert packed.shape[-1] < actor.shape[-1] + expected_critic.shape[-1]
    assert not packed.requires_grad
    # The stored latent must survive changes to the current online/EMA prior.
    trainer.update_prior(raw, teacher)
    torch.testing.assert_close(trainer.replay_layout.unpack(packed)[0], actor, atol=0, rtol=0)
    # The additional teacher information reaches only the critic.
    changed = packed.clone()
    changed[:, :student.teacher_obs_dim] += 10
    changed_actor, changed_critic = trainer.replay_layout.unpack(changed)
    torch.testing.assert_close(changed_actor, actor, atol=0, rtol=0)
    torch.testing.assert_close(changed_critic[:, :student.teacher_obs_dim], teacher + 10)


def test_learned_sphere_task_features_are_cached_without_repeating_body():
    cfg = yaml.safe_load((ROOT / 'ultra/data/cfg/train/rlg/g1_student_vae.yaml').read_text())['params']['network']
    cfg['mlp']['units'] = [32, 16]
    cfg['vae_dim'] = 8
    cfg['point_cloud'].update(num_points=4, raw_obs_dim=12, hidden_dim=16, output_dim=16)
    cfg['modal_config'].update(token_dim=16, fusion_hidden=32, transformer_layers=1,
        transformer_ffn_dim=32, teacher_obs_dim=32, raw_point_obs_dim=12, task_obs_dim=24,
        mask_dim=62, debug_modal_layout=False, latent_prior_mode='learned_sphere_prior', task_repr_dim=7)
    student = build_student(cfg, 256, 3)
    trainer = FlashSACFinetune(student, 3, FlashSACConfig(compact_critic_obs=False, hidden_dim=16), 'cpu')
    raw, teacher = torch.randn(4, 256), torch.randn(4, 32)
    state = trainer.encode(raw)
    packed = trainer.pack_replay(raw, teacher, state)
    actor, critic = trainer.replay_layout.unpack(packed)
    assert packed.shape[-1] == 32 + 256 + 8 + 7
    torch.testing.assert_close(actor, state, atol=0, rtol=0)
    torch.testing.assert_close(critic, student._build_critic_input(raw, teacher), atol=0, rtol=0)


@pytest.mark.parametrize('store_teacher', [False, True])
def test_replay_memory_estimate_includes_only_allocated_fields(store_teacher):
    replay = LatentReplay(21, 17, 3, 2, 2, store_teacher=store_teacher)
    # 20 slots: float16 packed state, optional float16 teacher action, float32
    # executed action/reward, four bool flags; one int64 count per vector step.
    expected = 20 * (17 * 2 + (3 * 2 if store_teacher else 0) + 3 * 4 + 4 + 4) + 10 * 8
    assert replay.nbytes() == expected
    assert replay.estimate_nbytes(21, 17, 3, 2, store_teacher=store_teacher) == expected
    assert (replay.teacher is not None) == store_teacher
    assert not hasattr(replay, 'next_obs')


def test_entropy_replay_omits_teacher_actions_but_cosil_requires_them(student):
    cfg = FlashSACConfig(compact_critic_obs=False, hidden_dim=16, num_blocks=1)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    replay = LatentReplay(24, trainer.replay_layout.storage_dim, 3, 4, 4,
                          n_step=cfg.n_step, store_teacher=False)
    data = replay_batch(trainer, batch(student))
    for _ in range(3):
        replay.add(**data, valid=torch.ones(4, dtype=torch.bool))
    sample = replay.sample(4, 'cpu')
    assert 'teacher' not in sample and 'next_teacher' not in sample
    assert torch.isfinite(torch.tensor(trainer.update(sample)['critic_loss']))
    cfg.cosil_mode = 'cosil'
    update_step = trainer.update_step
    with pytest.raises(ValueError, match='require current and next teacher actions'):
        trainer.update(sample)
    assert trainer.update_step == update_step


def test_packed_generation_handover_preserves_privileged_and_actor_inputs(student):
    trainer = FlashSACFinetune(student, 3, FlashSACConfig(compact_critic_obs=False, hidden_dim=16), 'cpu')
    layout = trainer.replay_layout
    replay = LatentReplay(16, layout.storage_dim, 3, 1, 2, n_step=3, store_teacher=False)
    def packed(value):
        raw = torch.full((1, student.obs_dim), float(value))
        teacher = torch.full((1, student.teacher_obs_dim), float(value + 100))
        actor = torch.full((1, trainer.state_dim), float(value))
        return trainer.pack_replay(raw, teacher, actor)
    def add(value):
        current, following = packed(value), packed(value + 1)
        replay.add(obs=current, next_obs=following, action=torch.zeros(1, 3),
                   teacher=None, next_teacher=None, reward=torch.ones(1),
                   terminated=torch.zeros(1), valid=torch.ones(1, dtype=torch.bool))
        current.zero_()
        following.zero_()  # Environment-owned inputs may be reused after add().
    for step in range(6):
        add(step)
    replay.begin_generation()
    for step in range(10, 14):
        add(step)
        sample = replay.sample(32, 'cpu')
        actor, critic = layout.unpack(sample['obs'])
        next_actor, next_critic = layout.unpack(sample['next_obs'])
        assert actor.max() <= 2 and next_actor.max() <= 5
        torch.testing.assert_close(critic[:, 0], actor[:, 0] + 100)
        torch.testing.assert_close(next_critic[:, 0], next_actor[:, 0] + 100)
    replay.finish_generation()
    for step in range(14, 40):
        add(step)
    sample = replay.sample(32, 'cpu')
    actor, critic = layout.unpack(sample['obs'])
    next_actor, next_critic = layout.unpack(sample['next_obs'])
    assert actor.min() >= 10
    torch.testing.assert_close(next_actor, actor + 3)
    torch.testing.assert_close(next_critic, critic + 3)


def test_runner_stores_terminal_privileged_state_before_reset(student, tmp_path, monkeypatch):
    import run_flashsac_finetune as runner
    from types import SimpleNamespace
    config = FlashSACConfig(compact_critic_obs=False, hidden_dim=16, num_blocks=1, critic_state_encoder_dim=16,
        critic_action_encoder_dim=16, cycle_mode=False, learning_starts=2, replay_capacity=24,
        batch_size=4, updates_per_step=1, prior_batch_size=2, n_step=1, final_sac_steps=0)
    class Environment:
        num_envs = 2
        def __init__(self):
            self.t, self.position = 0, torch.zeros(2)
        def reset(self, ids=None):
            if ids is not None and ids.numel():
                self.position[ids] = 100
            return self.position[:, None].expand(2, student.obs_dim).clone() / 100, dict(
                mus=torch.zeros(2, 3), teacher_obs=(self.position[:, None] + 1000).expand(2, 32).clone() / 100)
        def step(self, action):
            self.t += 1
            self.position += 1
            obs, expert = self.reset()
            return obs, torch.ones(2), torch.tensor([self.t == 2, False]), dict(terminate=torch.zeros(2)), expert
    env = Environment()
    buffers = []
    class CaptureReplay(LatentReplay):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            buffers.append(self)
    monkeypatch.setattr(runner, 'LatentReplay', CaptureReplay)
    task = SimpleNamespace(model=torch.nn.Identity(), update_obs_keep_probabilities=lambda _: None)
    monkeypatch.setitem(sys.modules, 'utils.parse_task', SimpleNamespace(parse_task_distill=lambda *args: (task, env)))
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: None)
    monkeypatch.setattr(runner, 'parse_sim_params', lambda *args: None)
    args = SimpleNamespace(rl_device='cpu', total_frames=10, resume_training='',
                           output_path=str(tmp_path), log_every=10, save_every=100)
    runner.train(args, config, {}, {}, student, dict(action_dim=3, obs_dim=student.obs_dim))
    replay = buffers[0]
    terminal = replay.gather(torch.tensor([1]), torch.tensor([0]), 'cpu')['next_obs']
    # Half precision stores the true terminal teacher/student obs (10.02/.02),
    # never the following reset state (11.0/1.0).
    torch.testing.assert_close(terminal[:, :32], torch.full((1, 32), 10.02).half().float())
    torch.testing.assert_close(terminal[:, 32:32 + student.obs_dim],
                               torch.full((1, student.obs_dim), .02).half().float())
    assert not replay.valid[2, 0]
