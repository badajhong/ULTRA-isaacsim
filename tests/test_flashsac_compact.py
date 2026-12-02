"""Physical observation semantics and compact/full FlashSAC integration."""

import ast
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ultra'))
from env.sim.urdf_info import parse_urdf
from learning.flashsac_observations import (
    COMPACT_PRIVILEGED_DIM, CompactPrivilegedObservation, KEY_BODY_NAMES,
)
from learning.flashsac_replay import PrivilegedReplayLayout
from learning.flashsac_finetune import FlashSACConfig, FlashSACFinetune, TeacherIntervention
from learning.flashsac_cycle import LatentReplay
from utils import torch_utils
from utils.sim_torch_utils import quat_mul, quat_rotate

# Keep numerical trainer tests small; the geometry tests below use the actual
# 39-body / 29-joint observation functions and canonical URDF ordering.
from test_flashsac_finetune import student


@pytest.fixture
def physical_task():
    torch.set_num_threads(2)
    source = ast.parse((ROOT / 'ultra/env/tasks/ultra_g1_distill_obj_v3rl.py').read_text())
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef)
               and node.name == 'UltraDistillObjV3RL')
    human_fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'compute_humanoid_observations_max')
    object_fn = next(node for node in source.body if isinstance(node, ast.FunctionDef)
                     and node.name == 'compute_obj_observations')
    ns = dict(torch=torch, torch_utils=torch_utils, quat_rotate=quat_rotate, quat_mul=quat_mul,
              _rand_vec=lambda value, scale: value)
    exec(compile(ast.Module(body=[human_fn, object_fn], type_ignores=[]), '<actual-teacher-functions>', 'exec'), ns)
    body_names = parse_urdf(ROOT / 'ultra/data/assets/g1/g1_29dof.urdf').body_names
    batch = 3
    pos = torch.arange(39 * 3).float().reshape(1, 39, 3).repeat(batch, 1, 1) / 100
    pos[..., 2] += 1
    rot = torch.zeros(batch, 39, 4)
    rot[..., 3] = 1
    root = torch.zeros(batch, 13)
    root[:, :3], root[:, 3:7] = pos[:, 0], rot[:, 0]
    obj = root.clone()
    obj[:, 0] += 1
    obj[:, 2] += .25
    obj[:, 7:13] = torch.arange(6) / 10
    joints = torch.arange(29).float()[None].expand(batch, -1) / 100
    data = torch.zeros(1, 20, 747)
    for t in range(20):
        data[0, t, 13:42] = joints[0] + t / 10
        data[0, t, 71:74] = obj[0, :3] + t / 20
        data[0, t, 77] = 1
        data[0, t, 84:201] = (pos[0] + t / 100).flatten()
        data[0, t, 201:357] = rot[0].flatten()
        data[0, t, 357:591] = t / 100
        data[0, t, 591:630] = .25
        data[0, t, 630:] = t / 50
    task = SimpleNamespace(
        sim=SimpleNamespace(body_names=body_names),
        obs_buf=torch.zeros(batch, 4052), _humanoid_root_states=root,
        _target_states=obj, _dof_pos=joints.clone(),
        progress_buf=torch.tensor([2, 18, 7]), max_episode_length=torch.tensor([20]),
        data_id=torch.zeros(batch, dtype=torch.long), hoi_data=data,
        is_stand_still=torch.tensor([False, False, True]), stand_still_frame=torch.tensor([0, 0, 4]),
        rl_target_root_pos=root[:, :3] + .4,
        rl_goal_success_awarded=torch.tensor([False, True, False]),
    )
    common = dict(self=SimpleNamespace(_rand_vec=lambda value, scale: value),
        body_pos=pos, body_rot=rot, body_vel=torch.ones(batch, 39, 3) * .2,
        body_ang_vel=torch.ones(batch, 39, 3) * .3, local_root_obs=False,
        root_height_obs=True, contact_forces=torch.ones(batch, 39, 3),
        contact_body_ids=None, key_body_ids=None, key_body_ids_gt=None,
        contact_body_ids_gt=None, actions=torch.zeros(batch, 8, 29), dof_pos=joints,
        dof_vel=joints + .1, torques=torch.ones(batch, 29), last_dof_pos=joints - .1,
        last_dof_vel=joints - .2, humanoid_root_states=root, env_ids=torch.arange(batch))
    horizons = []
    for times, ig_value in ((torch.tensor([3, 19, 4]), .1), (torch.tensor([18, 19, 4]), .3)):
        reference = data[task.data_id, times]
        human = ns[human_fn.name](ref_obs=reference, **common)
        object_obs, _ = ns[object_fn.name](root, obj, torch.zeros(batch, 4, 3), reference)
        ig = torch.full((batch, 117), ig_value)
        horizons.append(torch.cat((human, object_obs, ig, reference[:, 630:] - ig), -1))
    task.obs_buf.copy_(torch.cat(horizons, -1))
    return task


def test_compact_physical_features_full_body_positions_and_reference_horizons(physical_task):
    task = physical_task
    builder = CompactPrivilegedObservation(task)
    raw_before, rng_before = task.obs_buf.clone(), torch.get_rng_state().clone()
    result = builder()
    assert result.shape == (3, 1218)
    torch.testing.assert_close(result[:, 13:42], task._dof_pos)
    torch.testing.assert_close(result[:, 42:71], task._dof_pos + .1)
    torch.testing.assert_close(result[:, 71:185], task.obs_buf[:, 1:115])
    # Includes root and links absent from KEY_BODY_NAMES, including wrist links.
    for offset, times in ((491, [3, 19, 4]), (839, [18, 19, 4])):
        expected = torch.tensor(times)[:, None].expand(-1, 117) / 100
        torch.testing.assert_close(result[:, offset:offset + 117], expected, atol=2e-7, rtol=1e-5)
    # Current object pose is raw physical state, not a reference error.
    torch.testing.assert_close(result[:, 359:362], torch.tensor([[1., 0., 1.27]]).expand(3, -1))
    # t+16 uses clamped / stand-still reference indices rather than long_term_t.
    torch.testing.assert_close(result[:, 1187:1216],
                               -torch.tensor([18, 19, 4])[:, None].expand(-1, 29) / 10)
    torch.testing.assert_close(result[:, -2], torch.full((3,), -.4))
    torch.testing.assert_close(result[:, -1], torch.tensor([0., 1., 0.]))
    # Reference IG errors use the same current IG (.1), even though the original
    # t+16 teacher observation was generated using a different current IG (.3).
    for offset, times in ((797, [3, 19, 4]), (1145, [18, 19, 4])):
        expected = torch.tensor(times)[:, None].expand(-1, 42) / 50 - .1
        torch.testing.assert_close(result[:, offset:offset + 42], expected)
    torch.testing.assert_close(task.obs_buf, raw_before, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_compact_builder_rejects_wrong_body_mapping(physical_task):
    physical_task.sim.body_names[6], physical_task.sim.body_names[7] = (
        physical_task.sim.body_names[7], physical_task.sim.body_names[6])
    with pytest.raises(ValueError, match='body ordering'):
        CompactPrivilegedObservation(physical_task)


@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('local_goal', [False, True])
@pytest.mark.parametrize('keep_local_goal', [False, True])
def test_full_size_replay_keeps_prior_inputs_and_cached_actor_identical(compact, local_goal, keep_local_goal):
    net = SimpleNamespace(teacher_obs_dim=4052, obs_dim=1496, mask_dim=242, body_dim=1012,
                          task_repr_dim=0, vae_dim=64, local_goal_dim=31, goal_dim=3,
                          command_dim=4, task_obs_dim=204)
    layout = PrivilegedReplayLayout(net, include_local_goal=local_goal, compact_critic_obs=compact)
    raw = torch.randn(3, 1496)
    raw[:, 1254:] = 1
    raw[:, 1257:1288] = float(keep_local_goal)
    before = raw.clone()
    features = torch.randn(3, 64)
    actor = torch.cat((raw[:, 38:1050], features), -1)
    if local_goal:
        actor = torch.cat((actor, raw[:, 7:38], torch.full((3, 1), float(keep_local_goal))), -1)
    privileged = torch.randn(3, 1218 if compact else 4052)
    packed = layout.pack(raw, privileged, actor)
    restored_actor, critic = layout.unpack(packed)
    assert packed.shape[-1] == (2778 if compact else 5612)
    assert critic.shape[-1] == (2714 if compact else 5790)
    torch.testing.assert_close(restored_actor, actor, atol=0, rtol=0)
    torch.testing.assert_close(critic[:, :privileged.shape[-1]], privileged, atol=0, rtol=0)
    torch.testing.assert_close(critic[:, privileged.shape[-1]:privileged.shape[-1] + 1496], raw)
    torch.testing.assert_close(raw, before, atol=0, rtol=0)


@pytest.mark.parametrize('decoder', ['flashsac', 'checkpoint'])
def test_compact_update_resume_and_reject_normalized_teacher_substitution(student, decoder, tmp_path):
    cfg = FlashSACConfig(compact_critic_obs=True, decoder_init=decoder, hidden_dim=16, num_blocks=1)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    obs, teacher = torch.randn(4, 256) * .1, torch.randn(4, 32) * .1
    with pytest.raises(ValueError, match='live privileged_obs'):
        trainer.pack_replay(obs, teacher)
    privileged = torch.randn(4, 1218) * .1
    prior_before = copy.deepcopy(trainer.reference.state_dict())
    trainer.update_prior(obs, teacher)
    packed = trainer.pack_replay(obs, teacher, privileged_obs=privileged)
    data = dict(obs=packed, next_obs=packed + .01, action=torch.zeros(4, 3),
                reward=torch.ones(4, 1), terminated=torch.zeros(4, 1))
    assert torch.isfinite(torch.tensor(trainer.update(data)['critic_loss']))
    for key, value in prior_before.items():
        torch.testing.assert_close(trainer.reference.state_dict()[key], value, atol=0, rtol=0)
    intervention = TeacherIntervention(4, 'cpu', cfg)
    trainer.save(tmp_path / 'compact.pth', {}, intervention)
    saved = torch.load(tmp_path / 'compact.pth', weights_only=False)
    assert saved['format'] == 'ultra_flashsac_finetune_v5'
    trainer.restore(saved, intervention)
    other = FlashSACFinetune(copy.deepcopy(student), 3,
                            FlashSACConfig(compact_critic_obs=False, decoder_init=decoder,
                                           hidden_dim=16, num_blocks=1), 'cpu')
    with pytest.raises(ValueError, match='same FlashSAC options'):
        other.restore(saved, intervention)


def test_original_v4_resume_requires_explicit_full_mode(student, tmp_path):
    cfg = FlashSACConfig(compact_critic_obs=False, batch_size=2048, hidden_dim=16, num_blocks=1)
    trainer = FlashSACFinetune(student, 3, cfg, 'cpu')
    intervention = TeacherIntervention(4, 'cpu', cfg)
    trainer.save(tmp_path / 'legacy.pth', {}, intervention)
    saved = torch.load(tmp_path / 'legacy.pth', weights_only=False)
    saved['format'] = 'ultra_flashsac_finetune_v4'
    del saved['config']['compact_critic_obs']
    for field in ('compact_critic_obs', 'compact_layout_version', 'compact_key_body_names'):
        del saved['architecture'][field]
    trainer.restore(saved, intervention)
    trainer.cfg.compact_critic_obs = True
    with pytest.raises(ValueError, match='compact-critic-obs false'):
        trainer.restore(saved, intervention)


@pytest.mark.parametrize('options,expected', [([], (8192, 16384, True)),
    (['--num_envs', '4096', '--batch-size', '2048', '--compact-critic-obs', 'false'], (4096, 2048, False))])
def test_cli_defaults_and_explicit_overrides(monkeypatch, options, expected):
    import run_flashsac_finetune as runner
    monkeypatch.setattr(sys, 'argv', ['run', '--task', 'UltraDistillObjV3RL', '--resume_from', 'student.pth', *options])
    args = runner.parse_args()
    assert (args.num_envs, args.batch_size, args.compact_critic_obs) == expected
    assert args.replay_capacity == 10_000_000 and args.learning_starts == 2_000_000
    assert args.updates_per_step == 2 and args.actor_update_period == 1


def test_compact_runner_captures_terminal_before_reset(student, tmp_path, monkeypatch):
    import run_flashsac_finetune as runner
    cfg = FlashSACConfig(compact_critic_obs=True, hidden_dim=16, num_blocks=1,
        critic_state_encoder_dim=16, critic_action_encoder_dim=16, cycle_mode=False,
        learning_starts=2, replay_capacity=24, batch_size=4, updates_per_step=1,
        prior_batch_size=2, n_step=1, final_sac_steps=0)
    class Environment:
        num_envs = 2
        def __init__(self):
            self.t, self.position = 0, torch.zeros(2)
        def reset(self, ids=None):
            if ids is not None and ids.numel():
                self.position[ids] = 100
            return self.position[:, None].expand(2, student.obs_dim).clone() / 100, dict(
                mus=torch.zeros(2, 3), teacher_obs=self.position[:, None].expand(2, 32).clone())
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
    monkeypatch.setattr(runner, 'CompactPrivilegedObservation',
                        lambda task: lambda: env.position[:, None].expand(2, 1218).clone() / 10)
    task = SimpleNamespace(model=torch.nn.Identity(), update_obs_keep_probabilities=lambda _: None)
    monkeypatch.setitem(sys.modules, 'utils.parse_task', SimpleNamespace(parse_task_distill=lambda *args: (task, env)))
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(runner, 'parse_sim_params', lambda *args: None)
    args = SimpleNamespace(rl_device='cpu', total_frames=10, resume_training='',
                          output_path=str(tmp_path), log_every=10, save_every=100)
    runner.train(args, cfg, {}, {}, student, dict(action_dim=3, obs_dim=student.obs_dim))
    terminal = buffers[0].gather(torch.tensor([1]), torch.tensor([0]), 'cpu')['next_obs']
    torch.testing.assert_close(terminal[:, :1218], torch.full((1, 1218), .2).half().float())
    torch.testing.assert_close(terminal[:, 1218:1218 + student.obs_dim],
                               torch.full((1, student.obs_dim), .02).half().float())
    assert not buffers[0].valid[2, 0]
