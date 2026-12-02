"""Preserve the baseline reward: goal deadlines add no extra failure penalty."""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch

from env.tasks.smooth_rewards import SmoothRewards


def test_reward_uses_only_baseline_termination_flags():
    terminal = torch.tensor([0, 1, 0, 1])
    env = SimpleNamespace(_terminate_buf=terminal,
                          _reward_terminate_buf=torch.tensor([1, 1, 0, 1]),
                          cfg={'smooth_rewards': {'scales': {'termination': -50}}})
    rewards = SmoothRewards(env)
    torch.testing.assert_close(rewards._compute_smooth_reward(),
                               torch.tensor([0., -50., 0., -50.]))
    torch.testing.assert_close(terminal, torch.tensor([0, 1, 0, 1]))


def test_actual_reset_keeps_baseline_reward_for_failed_goals():
    path = Path(__file__).resolve().parents[1] / 'ultra/env/tasks/ultra_g1_distill_obj_v3rl.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'UltraDistillObjV3RL')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_compute_reset')
    # Run the real task method without constructing a simulator. The base
    # reset is irrelevant to these all-RL rows and is overwritten by the task.
    ns = {'torch': torch, 'compute_humanoid_reset_retarget':
          lambda reset, *args: (torch.zeros_like(reset), torch.zeros_like(reset))}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
    n = 8
    env = SimpleNamespace(reset_buf=torch.zeros(n, dtype=torch.long),
        _terminate_buf=torch.zeros(n, dtype=torch.long), progress_buf=torch.full((n,), 50),
        obs_buf=torch.zeros(n, 2), _contact_forces=None, _rigid_body_pos=torch.ones(n, 1, 3),
        max_episode_length=torch.tensor([100]), data_id=torch.zeros(n, dtype=torch.long),
        _enable_early_termination=True, _termination_heights=.15, _termination_heights_init=.15,
        _curr_ref_obs=None, _curr_obs=None, start_times=torch.zeros(n, dtype=torch.long),
        rollout_length=100, is_stand_still=torch.zeros(n, dtype=torch.bool),
        prior_mask=torch.ones(n, dtype=torch.bool), rl_goal_term_warmup_steps=30,
        long_term_t=torch.ones(n), keep_obj_trans_mask=torch.ones(n, dtype=torch.bool),
        keep_obj_pos_mask=torch.ones(n, dtype=torch.bool), keep_obj_point_mask=torch.zeros(n, dtype=torch.bool),
        keep_global_goal_mask=torch.zeros(n, dtype=torch.bool), _target_states=torch.zeros(n, 13),
        _humanoid_root_states=torch.zeros(n, 13), rl_target_obj_pos=torch.zeros(n, 3),
        rl_target_root_pos=torch.zeros(n, 3), rl_obj_goal_term_threshold=.15,
        rl_root_goal_term_threshold=.15, rew_buf=torch.zeros(n), common_step_counter=1000,
        extras={}, cfg={'smooth_rewards': {'scales': {'termination': -50}}})
    # 0: object deadline miss; 1: root miss; 2: both (no extra penalty);
    # 3: invisible miss; 4: deadline not reached; 5: warmup;
    # 6: true fall; 7: successful deadline.
    env.rl_target_obj_pos[:6, 0] = 1
    env.rl_target_obj_pos[1] = 0
    env.rl_target_root_pos[1:3, 0] = 1
    env.keep_global_goal_mask[1:3] = True
    env.keep_obj_trans_mask[3] = False
    env.long_term_t[4] = 2
    env.progress_buf[5] = 20
    env._rigid_body_pos[6, 0, 2] = 0
    env.smooth_rewards = SmoothRewards(env)
    ns['_compute_reset'](env)
    torch.testing.assert_close(env.rew_buf, torch.tensor([0., 0., 0., 0., 0., 0., -12.5, 0.]))
    torch.testing.assert_close(env._terminate_buf, torch.tensor([0, 0, 0, 0, 0, 0, 1, 0]))
    torch.testing.assert_close(env.reset_buf, env._terminate_buf)
    # No stale failure mask on the next step.
    env.rl_target_obj_pos.zero_()
    env.rl_target_root_pos.zero_()
    env._rigid_body_pos[6, 0, 2] = 1
    env.rew_buf.zero_()
    ns['_compute_reset'](env)
    assert not env.rew_buf.any() and not env._terminate_buf.any()
