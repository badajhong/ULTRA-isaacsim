"""Bounded, no-update live rollout diagnostics on an explicitly selected GPU."""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--mode', choices=['deterministic', 'stochastic'], required=True)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--envs', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bn-audit', action='store_true')
    p.add_argument('--bn-calibration-steps', type=int, default=500)
    p.add_argument('--bn-batch-size', type=int, default=2048)
    p.add_argument('--capture-replay', default='',
                   help='Save a bounded CPU observation/transition sample for offline diagnostics')
    p.add_argument('--action-std-scale', type=float, default=1.0,
                   help='Evaluation only: multiply policy std, retaining its mean and weights')
    opts = p.parse_args()
    if opts.steps < 16 or opts.envs < 4 or opts.bn_calibration_steps < 1 or opts.bn_batch_size < 2:
        p.error('Use at least 16 steps, 4 envs, 1 calibration step and batch size 2')
    if not 0 < opts.action_std_scale <= 1:
        p.error('action-std-scale must be in (0, 1]')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '2':
        raise RuntimeError('This diagnostic is restricted to physical GPU 2')
    import torch
    import run_flashsac_finetune as runner
    from learning.flashsac_finetune import FlashSACConfig, FlashSACFinetune, TeacherIntervention
    from learning.flashsac_observations import CompactPrivilegedObservation
    from learning.flashsac_cycle import LatentReplay
    from learning.flashsac_finetune import categorical_target
    from env.sim.app import launch_app_from_args, run_and_close
    saved = torch.load(opts.checkpoint, map_location='cpu', weights_only=False)
    sys.argv = ['diagnostic', '--task', 'UltraDistillObjV3RL', '--cfg_env',
                'ultra/data/cfg/g1_student_finetune.yaml', '--cfg_train',
                'ultra/data/cfg/train/rlg/g1_student_vae.yaml', '--resume_from',
                saved['metadata']['student_checkpoint'], '--num_envs', str(opts.envs),
                '--headless', '--seed', str(opts.seed)]
    args = runner.parse_args()
    _, cfg, cfg_train, student, _ = runner.prepare(args)
    config = FlashSACConfig(**saved['config'])
    launch_app_from_args(args)

    def evaluate():
        from utils.parse_task import parse_task_distill
        torch.set_num_threads(4)
        task, env = parse_task_distill(args, cfg, cfg_train, runner.parse_sim_params(args, cfg, cfg_train))
        task.model.eval().requires_grad_(False)
        original_pre_physics_step = task.pre_physics_step
        dispatched_action = None
        dispatched_after_delay_error = None
        requested_action = None
        action_delay = None

        def record_dispatched_action(actions):
            nonlocal dispatched_action, dispatched_after_delay_error, requested_action, action_delay
            original_pre_physics_step(actions)
            requested_action = actions.clone()
            dispatched_action = task.actions.clone()
            delay_on = task.cfg['domain_rand']['action_delay'] and task.cfg['domain_rand']['domain_rand_general']
            action_delay = task.delay if delay_on else actions.new_zeros(())
            expected = task.action_history_buf[:, (-action_delay - 1).long()]
            dispatched_after_delay_error = (dispatched_action - expected).abs().max()

        task.pre_physics_step = record_dispatched_action
        trainer = FlashSACFinetune(student, 29, config, args.rl_device)
        trainer.restore(saved, TeacherIntervention(opts.envs, args.rl_device, config))
        task.update_obs_keep_probabilities(runner.observation_curriculum_epoch(saved['steps'], config.obs_curriculum_epoch_steps))
        compact = CompactPrivilegedObservation(task) if config.compact_critic_obs else None
        obs, expert = env.reset()
        totals = {}
        completed_returns, completed_lengths = [], []
        returns = torch.zeros(opts.envs, device=args.rl_device)
        lengths = torch.zeros_like(returns)
        replay = LatentReplay((opts.steps + 4) * opts.envs, trainer.replay_layout.storage_dim,
                              29, opts.envs, opts.envs, n_step=config.n_step,
                              gamma=config.gamma, store_teacher=False)
        previous_done = torch.zeros(opts.envs, dtype=torch.bool, device=args.rl_device)
        captured = []
        previous_next = None
        def record(key, value):
            value = torch.as_tensor(value).detach().float()
            if not torch.isfinite(value).all():
                raise RuntimeError('Nonfinite diagnostic: ' + key)
            totals[key] = totals.get(key, 0.) + value.mean().item()
        with torch.inference_mode():
            for step in range(opts.steps):
                state = trainer.encode(obs)
                mean, std = trainer.actor.decoder.get_mean_and_std(state, training=False)
                action = (trainer.act(state, deterministic=True)[0] if opts.mode == 'deterministic'
                          else trainer.rollout_action(state)[0])
                if opts.mode == 'stochastic' and opts.action_std_scale != 1:
                    action = (mean + std * opts.action_std_scale * trainer._rollout_noise).tanh()
                record('action_std', std)
                record('action_saturation', (action.abs() > .95).float())
                packed = trainer.pack_replay(obs, expert['teacher_obs'].to(args.rl_device), state,
                                             privileged_obs=compact() if compact else None)
                if previous_next is not None and (~previous_done).any():
                    record('path/continuing_state_max_error',
                           (packed[~previous_done] - previous_next[~previous_done]).abs().max())
                if opts.capture_replay:
                    captured.append(dict(
                        packed=packed[:32].half().cpu(),
                        teacher=expert['teacher_obs'][:32].half().cpu(),
                        action=action[:32].cpu(),
                        root_goal_error=(task._humanoid_root_states[:32, :3] - task.rl_target_root_pos[:32]).cpu(),
                        obj_goal_error=(task._target_states[:32, :3] - task.rl_target_obj_pos[:32]).cpu()))
                _, critic_obs = trainer.replay_layout.unpack(packed)
                q, qi = trainer.critic(critic_obs, action, training=False)
                qzero, _ = trainer.critic(critic_obs, torch.zeros_like(action), training=False)
                qteacher, _ = trainer.critic(critic_obs, expert['mus'].to(args.rl_device).clamp(-1, 1), training=False)
                record('q_policy', q.min(0).values)
                record('q_zero', qzero.min(0).values)
                record('q_teacher', qteacher.min(0).values)
                record('q_edge_mass', qi['log_prob'].exp()[..., [0, -1]].sum(-1))
                obs, reward, done, info, expert = env.step(action)
                reward = reward.to(args.rl_device).flatten().clone()
                done = done.to(args.rl_device).bool().clone()
                if (~done).any():
                    record('path/post_step_action_max_error',
                           (action[~done] - task.actions[~done]).abs().max())
                record('path/command_to_delayed_action_max_diff', (action - dispatched_action).abs().max())
                record('path/wrapper_clipping_max_error', (action - requested_action).abs().max())
                record('path/dispatched_after_delay_max_error', dispatched_after_delay_error)
                record('path/action_delay', action_delay)
                next_packed = trainer.pack_replay(obs, expert['teacher_obs'].to(args.rl_device),
                    privileged_obs=compact() if compact else None)
                factor = min(task.common_step_counter / 1000, .5) * .5
                replay.add(packed, next_packed, action, None, None, reward,
                           info['terminate'].to(args.rl_device),
                           torch.ones_like(done) if replay.needs_obs else ~previous_done, done=done)
                previous_done = done
                previous_next = next_packed.clone()
                if opts.capture_replay:
                    captured[-1].update(reward=reward[:32].cpu(), done=done[:32].cpu(),
                        terminated=info['terminate'][:32].bool().cpu())
                record('reward', reward)
                record('normalized_reward', trainer.reward_normalizer.normalize_rewards(reward))
                for key, value in info.items():
                    if key.startswith('rl_'):
                        record(key, value)
                for key, value in zip(task.smooth_rewards.reward_names, task.smooth_rewards.reward_buf):
                    record('smooth/' + key, value * factor)
                returns += reward
                lengths += 1
                completed_returns.extend(returns[done].tolist())
                completed_lengths.extend(lengths[done].tolist())
                returns[done] = 0
                lengths[done] = 0
                obs, expert = env.reset(done.nonzero().flatten())
                if (step + 1) % 100 == 0:
                    print('DIAGNOSTIC_PROGRESS', opts.mode, step + 1, flush=True)
            bn_metrics = None
            if opts.bn_audit:
                from learning.flashsac_diagnostics import audit_critic_batchnorm
                bn_metrics = audit_critic_batchnorm(trainer, replay,
                    updates=opts.bn_calibration_steps, batch_size=opts.bn_batch_size)
            batch = replay.sample(2048, args.rl_device)
            if opts.capture_replay:
                torch.save(dict(checkpoint=opts.checkpoint, physical_gpu=2,
                                rollout={key: torch.stack([row[key] for row in captured])
                                         for key in captured[0]},
                                batch=replay.sample(opts.bn_batch_size, 'cpu')),
                           opts.capture_replay)
            from learning.flashsac_diagnostics import audit_replay_batchnorm
            mode_metrics = audit_replay_batchnorm(trainer,
                replay.sample(opts.bn_batch_size, args.rl_device))
            _, current_critic = trainer.replay_layout.unpack(batch['obs'])
            next_actor, next_critic = trainer.replay_layout.unpack(batch['next_obs'])
            next_action, logp, _ = trainer.act(next_actor)
            target_q, target_info = trainer.target(torch.cat((current_critic, next_critic)),
                torch.cat((batch['action'], next_action)), training=True)
            log_probs = target_info['log_prob'][:, 2048:][target_q[:, 2048:].argmin(0), torch.arange(2048, device=args.rl_device)]
            reward = trainer.reward_normalizer.normalize_rewards(batch['reward'].flatten() * config.reward_scale)
            penalty = trainer.log_alpha.exp() * logp
            support = torch.linspace(config.value_min, config.value_max, config.num_bins, device=args.rl_device)
            unprojected = reward[:, None] + config.gamma**config.n_step * (1-batch['terminated']) * (support-penalty[:, None])
            projection = categorical_target(log_probs, reward, batch['terminated'].flatten(), penalty,
                config.gamma**config.n_step, config.value_min, config.value_max)
            q, _ = trainer.critic(current_critic, batch['action'], training=False)
            q_train, _ = trainer.critic(torch.cat((current_critic, next_critic)),
                torch.cat((batch['action'], next_action)), training=True)
            td_metrics = dict(target_mean=(projection*support).sum(-1).mean().item(),
                q_mean=q.min(0).values.mean().item(),
                q_batchnorm_training_mean=q_train[:, :2048].min(0).values.mean().item(),
                training_mean_absolute_td_error=((projection*support).sum(-1)-q_train[:, :2048].min(0).values).abs().mean().item(),
                mean_absolute_td_error=((projection*support).sum(-1)-q.min(0).values).abs().mean().item(),
                target_edge_mass=projection[:, [0,-1]].sum(-1).mean().item(),
                clipped_probability_mass=(log_probs.exp()*((unprojected<config.value_min)|(unprojected>config.value_max))).sum(-1).mean().item())
        result = dict(checkpoint=opts.checkpoint, checkpoint_steps=saved['steps'], mode=opts.mode,
                      envs=opts.envs, rollout_steps=opts.steps, physical_gpu=2, seed=opts.seed,
                      action_std_scale=opts.action_std_scale,
                      metrics={k:v/opts.steps for k,v in totals.items()},
                      fresh_rollout_td_diagnostics=td_metrics,
                      batchnorm_audit=bn_metrics,
                      replay_batchnorm_modes=mode_metrics,
                      completed_episodes=len(completed_returns),
                      episode_return=sum(completed_returns)/max(1,len(completed_returns)),
                      episode_length=sum(completed_lengths)/max(1,len(completed_lengths)),
                      note='Fresh resets, fixed checkpoint/curriculum, original environment reward, no optimizer updates; '
                           'action_std_scale is an evaluation intervention only; not training replay evaluation.')
        Path(opts.output).write_text(json.dumps(result, indent=2)+'\n')
        print('DIAGNOSTIC_RESULT', json.dumps(result), flush=True)
    run_and_close(evaluate)


if __name__ == '__main__':
    main()
