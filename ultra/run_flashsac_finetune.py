"""Train ULTRA student priors and decoders with joint supervision and FlashSAC."""

import argparse
import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path

from utils.config import get_args, load_cfg, parse_sim_params, set_seed
from learning.flashsac_finetune import (
    FlashSACConfig, FlashSACFinetune, TeacherIntervention, build_student,
)
from learning.flashsac_cycle import LatentReplay
from learning.flashsac_prior_rollout import PriorRollout
from learning.flashsac_observations import CompactPrivilegedObservation, COMPACT_PRIVILEGED_DIM


DEFAULT_NUM_ENVS = 8192


def observation_curriculum_epoch(vector_steps, epoch_steps):
    """PPO starts rollout epoch 1 before collecting its first horizon."""
    return 1 + vector_steps // epoch_steps


def parse_bool(value):
    if value.lower() not in ('true', 'false'):
        raise argparse.ArgumentTypeError('Use true or false')
    return value.lower() == 'true'


def parse_args():
    defaults = FlashSACConfig()
    extra = [{'name': '--' + field.name.replace('_', '-'),
              'type': parse_bool if field.type is bool else type(getattr(defaults, field.name)),
              'default': getattr(defaults, field.name)}
             for field in fields(defaults)]
    extra.extend([
        {'name': '--total-frames', 'type': int, 'default': 100_000_000},
        {'name': '--save-every', 'type': int, 'default': 1000},
        {'name': '--log-every', 'type': int, 'default': 10},
        {'name': '--bn-diagnostics-every', 'type': int, 'default': 0,
         'help': 'Log read-only BN train/eval comparisons on the last actual replay batch every N vector steps; 0 disables'},
        {'name': '--stop-after-steps', 'type': int, 'default': 0,
         'help': 'Save and stop after N additional vector steps in this invocation without shortening the LR budget; 0 disables'},
        {'name': '--teacher-checkpoint', 'type': str, 'default': ''},
        {'name': '--resume-training', 'type': str, 'default': ''},
        {'name': '--check-only', 'action': 'store_true',
         'help': 'Load student and check one CPU update in each network, without starting Isaac Sim'},
    ])
    args = get_args(extra_parameters=extra)
    if args.num_envs == 0:
        args.num_envs = DEFAULT_NUM_ENVS
    if not args.resume_from:
        raise ValueError('Supply the pretrained student via --resume_from')
    if args.multi_gpu:
        raise ValueError('FlashSAC finetuning currently supports one GPU per run')
    if args.task != 'UltraDistillObjV3RL':
        raise ValueError('FlashSAC finetuning requires --task UltraDistillObjV3RL')
    if args.total_frames < 1 or args.save_every < 1 or args.log_every < 1:
        raise ValueError('total-frames, save-every and log-every must be positive')
    if args.bn_diagnostics_every < 0:
        raise ValueError('bn-diagnostics-every must be nonnegative')
    if args.stop_after_steps < 0:
        raise ValueError('stop-after-steps must be nonnegative')
    if args.test or args.play:
        raise ValueError('Use this entry point for training or --check-only')
    return args


def prepare(args):
    import torch

    config = FlashSACConfig(**{field.name: getattr(args, field.name) for field in fields(FlashSACConfig)})
    config.validate()
    cfg, cfg_train, _ = load_cfg(args)
    if cfg_train['params']['config'].get('normalize_input', False):
        raise ValueError('FlashSAC expects the unnormalized student observations')
    seed = set_seed(cfg_train['params'].get('seed', -1), args.torch_deterministic)
    cfg['seed'] = seed
    cfg_train['seed'] = seed
    cfg_train['params']['seed'] = seed
    cfg['rl_device'] = args.rl_device
    if args.motion_file:
        cfg['env']['motion_file'] = args.motion_file
    if args.teacher_checkpoint:
        cfg['env']['teacherPolicy'] = args.teacher_checkpoint
    cfg['env']['flashsac_all_rl'] = True
    if args.task_mode:
        cfg['env']['task_mode'] = args.task_mode
        cfg['env']['obj_obs'] = args.obj_obs
    network = cfg_train['params']['network']
    network['vae_dim'] = cfg_train['params']['config'].get('vae_dim', 64)
    obs_dim, action_dim = cfg['env']['numObsStudent'], cfg['env']['numDoF']
    checkpoint = torch.load(args.resume_from, map_location='cpu', weights_only=False)
    student = build_student(network, obs_dim, action_dim, checkpoint)
    if config.compact_critic_obs and (obs_dim, action_dim, student.teacher_obs_dim) != (1496, 29, 4052):
        raise ValueError('Compact critic requires the G1 student 1496 / action 29 / teacher 4052 layout')
    if config.replay_capacity < cfg['env']['numEnvs']:
        raise ValueError('replay-capacity must be at least num_envs')
    num_envs = cfg['env']['numEnvs']
    capacity = config.replay_capacity // num_envs * num_envs
    if capacity < config.learning_starts + config.n_step * num_envs:
        raise ValueError('Replay must fit learning_starts plus n_step bootstrap rows per environment')
    if config.cycle_mode:
        min_steps = -(-config.learning_starts // num_envs)
        if capacity < (2 * min_steps + 2 * config.n_step) * num_envs:
            raise ValueError('cycle_mode requires effective replay_capacity >= '
                             '2 * ceil(learning_starts / num_envs) * num_envs '
                             '+ 2 * n_step * num_envs for generation handover')
    metadata = {'network': network, 'obs_dim': obs_dim, 'action_dim': action_dim,
                'num_envs': num_envs,
                'student_checkpoint': str(Path(args.resume_from).resolve()),
                'teacher_checkpoint': cfg['env']['teacherPolicy'], 'seed': seed,
                'environment_config': args.cfg_env}
    return config, cfg, cfg_train, student, metadata


def check_update(student, metadata, config):
    import torch

    torch.set_num_threads(2)
    trainer = FlashSACFinetune(student, metadata['action_dim'], config, 'cpu')
    size = 4
    obs = torch.randn(size, metadata['obs_dim']) * 0.1
    teacher_obs = torch.randn(size, student.teacher_obs_dim) * 0.1
    prior_loss = trainer.update_prior(obs, teacher_obs)
    with torch.no_grad():
        state = trainer.encode(obs)
        action, _, _ = trainer.act(state)
    privileged = torch.randn(size, COMPACT_PRIVILEGED_DIM) * .1 if config.compact_critic_obs else None
    packed = trainer.pack_replay(obs, teacher_obs, state, privileged_obs=privileged)
    batch = {'obs': packed, 'next_obs': packed.clone(), 'action': action,
             'teacher': torch.zeros_like(action), 'next_teacher': torch.zeros_like(action),
             'reward': torch.ones(size, 1), 'terminated': torch.zeros(size, 1)}
    metrics = trainer.update(batch)
    estimated_bytes = LatentReplay.estimate_nbytes(
        config.replay_capacity, trainer.replay_layout.storage_dim, metadata['action_dim'],
        metadata['num_envs'], store_teacher=config.cosil_mode != 'entropy')
    print(json.dumps({'architecture': trainer.architecture(), 'replay_estimated_gib': estimated_bytes / 2**30,
                      'batch_size': config.batch_size, 'num_envs': metadata['num_envs'],
                      'critic_sample_reuse': config.batch_size * config.updates_per_step / metadata['num_envs'],
                      'prior_loss': prior_loss, **metrics}), flush=True)


def train(args, config, cfg, cfg_train, student, metadata):
    import torch
    from utils.parse_task import parse_task_distill

    torch.cuda.set_device(torch.device(args.rl_device))
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    task, env = parse_task_distill(args, cfg, cfg_train, parse_sim_params(args, cfg, cfg_train))
    task.model.eval().requires_grad_(False)
    compact_observation = CompactPrivilegedObservation(task) if config.compact_critic_obs else None
    trainer = FlashSACFinetune(student, metadata['action_dim'], config, args.rl_device)
    trainer.configure_budget(max(1, args.total_frames // env.num_envs) +
                             (config.final_sac_steps if config.cycle_mode else 0))
    intervention = TeacherIntervention(env.num_envs, args.rl_device, config)
    if args.resume_training:
        saved = torch.load(args.resume_training, map_location=args.rl_device, weights_only=False)
        saved_envs = saved.get('metadata', {}).get('num_envs', env.num_envs)
        if saved_envs != env.num_envs:
            raise ValueError(f'Resume requires the original --num_envs {saved_envs}; got {env.num_envs}')
        trainer.restore(saved, intervention)
    replay = LatentReplay(config.replay_capacity, trainer.replay_layout.storage_dim, metadata['action_dim'],
                          env.num_envs, config.learning_starts, trainer.snapshot_generation,
                          n_step=config.n_step, gamma=config.gamma,
                          store_teacher=config.cosil_mode != 'entropy')
    print(f'Privileged replay: {trainer.replay_layout.storage_dim} stored features/state, float16; '
          f'actor reconstructs {trainer.state_dim}, critic reconstructs {trainer.critic_state_dim}; '
          f'{replay.nbytes() / 2**30:.3f} GiB for {replay.capacity} slots', flush=True)
    print(f'Replay capacity: requested {config.replay_capacity:,}, effective {replay.capacity:,} slots; '
          f'SAC starts at {config.learning_starts:,} valid transitions', flush=True)
    print(f'Update balance: batch={config.batch_size:,}, envs={env.num_envs:,}, '
          f'critic updates/vector step={config.updates_per_step}, '
          f'actor updates/vector step={config.updates_per_step / config.actor_update_period:g}, '
          f'critic sampled transitions/new transition={config.batch_size * config.updates_per_step / env.num_envs:g}',
          flush=True)
    if config.cycle_mode:
        print(f'Each new snapshot must collect {config.learning_starts:,} valid transitions '
              'before SAC switches from the previous generation.', flush=True)
        print(f'Cycle timing in vector environment steps: min={config.snapshot_min_iters:,}, '
              f'max={config.snapshot_max_iters:,}, mode={config.snapshot_update_mode}, '
              f'KL window={config.plateau_window:,}, check interval={config.plateau_check_interval:,}, '
              f'patience={config.plateau_patience}, tolerance={config.plateau_tol:.2%}', flush=True)
    output = Path(args.output_path)
    output.mkdir(parents=True, exist_ok=True)
    # Refuse to replace checkpoints from another invocation accidentally.
    run_dir = output / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir.mkdir()
    (run_dir / 'arguments.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    (run_dir / 'architecture.json').write_text(json.dumps(trainer.architecture(), indent=2) + '\n')
    print(f'Architecture: {json.dumps(trainer.architecture())}', flush=True)
    print(f'FlashSAC run directory: {run_dir}', flush=True)
    print(f'Decoder: {config.decoder_init}; CoSIL: {config.cosil_mode}; '
          f'all {env.num_envs} environments use goal-reaching rewards', flush=True)
    obs, expert = env.reset()
    obs = obs.to(args.rl_device)
    joint_state = trainer.encode(obs) if not config.cycle_mode else None
    returns = torch.zeros(env.num_envs, device=args.rl_device)
    lengths = torch.zeros_like(returns)
    previous_done = torch.zeros(env.num_envs, device=args.rl_device, dtype=torch.bool)
    metrics = {}
    stop_limit = getattr(args, 'stop_after_steps', 0)
    stop_step = trainer.steps + stop_limit if stop_limit else None
    episode_window = torch.zeros(3, device=args.rl_device)
    prior_rollout = PriorRollout(config)
    print(f'Prior: horizon={config.prior_horizon_length}, minibatch={config.prior_batch_size}, '
          f'epochs={config.prior_mini_epochs}; SAC: {config.updates_per_step} updates/vector step, '
          f'actor period={config.actor_update_period}', flush=True)
    print(f'Observation curriculum: {config.obs_curriculum_epoch_steps} vector steps/epoch; '
          f'temperature LR={config.temperature_learning_rate:g}->{config.temperature_learning_rate_end:g}; '
          f'actor/critic LR={config.learning_rate:g}->{config.learning_rate_end:g}', flush=True)
    with (run_dir / 'metrics.jsonl').open('a', buffering=1) as log:
        while (trainer.frames < args.total_frames or
               (config.cycle_mode and (replay.filling or trainer.final_sac_completed < config.final_sac_steps))):
            if config.cycle_mode and trainer.frames >= args.total_frames:
                trainer.final_sac_active = True
            tail_ready = trainer.final_sac_active and not replay.filling and replay.can_sample()
            curriculum_epoch = observation_curriculum_epoch(trainer.steps, config.obs_curriculum_epoch_steps)
            task.update_obs_keep_probabilities(curriculum_epoch)
            metrics['curriculum/epoch'] = curriculum_epoch
            teacher = expert['mus'].to(args.rl_device).clamp(-1, 1).clone()
            # Save current observation before step mutates environment-owned buffers.
            obs = obs.clone()
            if not trainer.final_sac_active:
                prior_rollout.add(obs, expert['teacher_obs'])
            with torch.no_grad():
                state = trainer.encode(obs) if config.cycle_mode else joint_state
                action, _, mean = trainer.rollout_action(state)
                action, intervened = intervention.select(action, mean, teacher,
                                                          trainer.frames / args.total_frames)
                # Only a new generation needs a current-state copy. Otherwise the
                # exact same packed state is already the preceding row's next state.
                packed_state = (trainer.pack_replay(obs, expert['teacher_obs'].to(args.rl_device), state,
                                    privileged_obs=compact_observation().to(args.rl_device)
                                    if compact_observation is not None else None)
                                if replay.needs_obs else None)
                next_obs, reward, done, info, next_expert = env.step(action)
                if (trainer.steps + 1) % args.log_every == 0:
                    for key in ('rl_goal_success_rate', 'rl_goal_success_awarded_rate',
                                'rl_obj_goal_dist', 'rl_root_goal_dist',
                                'rl_goal_reward', 'rl_progress_reward'):
                        if key in info:
                            metrics['env/' + key] = float(torch.as_tensor(info[key]).float().mean())
                # The environment does not auto-reset. These are genuine final observations.
                # Re-evaluate teacher after the final student observation is built.
                next_obs, next_expert = env.reset(torch.empty(0, dtype=torch.long, device=args.rl_device))
                next_obs = next_obs.to(args.rl_device).clone()
                terminated = info['terminate'].to(args.rl_device).clone()
                done = done.to(args.rl_device).clone().bool()
                reward = reward.to(args.rl_device).clone().flatten()
                if trainer.reward_normalizer is not None:
                    trainer.reward_normalizer.update_reward_stats(reward * config.reward_scale,
                                                                  terminated.bool(), done & ~terminated.bool())
                transition = dict(obs=packed_state,
                                  next_obs=trainer.pack_replay(next_obs, next_expert['teacher_obs'].to(args.rl_device),
                                      privileged_obs=compact_observation().to(args.rl_device)
                                      if compact_observation is not None else None),
                                  action=action,
                                  teacher=teacher,
                                  next_teacher=next_expert['mus'].to(args.rl_device).clamp(-1, 1),
                                  reward=reward, terminated=terminated)
                # A reset's first transition shares the prior terminal-state
                # slot and is excluded, matching the chronological replay.
                valid = torch.ones_like(done) if replay.needs_obs else ~previous_done
                replay.add(**transition, valid=valid, done=done, intervened=intervened)
                if replay.filling and replay.new_generation_rows() >= config.learning_starts:
                    replay.finish_generation()
                    print(f'[cycle] replay generation {replay.generation} ready; '
                          f'SAC now samples its {replay.size} valid transitions', flush=True)
                previous_done = done
                returns += reward
                lengths += 1
                if done.any():
                    episode_window += torch.stack((done.sum(), returns[done].sum(), lengths[done].sum()))
                    metrics['episode_return'] = returns[done].mean().item()
                    metrics['episode_length'] = lengths[done].mean().item()
                    student_done = done & ~intervention.mixed
                    if student_done.any():
                        metrics['student_episode_return'] = returns[student_done].mean().item()
                        metrics['student_episode_length'] = lengths[student_done].mean().item()
                    returns[done] = 0
                    lengths[done] = 0
                    intervention.hold[done] = 0
                reset_ids = done.nonzero(as_tuple=False).flatten()
                obs, expert = env.reset(reset_ids)
                obs = obs.to(args.rl_device)
                if not config.cycle_mode:
                    # Keep the exact state already stored as the predecessor's
                    # next state; the online prior may train before the next action.
                    joint_state = trainer.encode(obs)
            if prior_rollout.ready or trainer.frames + env.num_envs >= args.total_frames:
                metrics.update(prior_rollout.update(trainer))
            if config.cycle_mode and not trainer.final_sac_active:
                ids = torch.randperm(env.num_envs, device=args.rl_device)[:256]
                trainer.monitor_prior(obs[ids], expert['teacher_obs'].to(args.rl_device)[ids])
            if replay.size >= config.learning_starts:
                for _ in range(config.updates_per_step):
                    sac_batch = replay.sample(config.batch_size, args.rl_device)
                    metrics.update(trainer.update(sac_batch))
                bn_interval = getattr(args, 'bn_diagnostics_every', 0)
                if bn_interval and (trainer.steps + 1) % bn_interval == 0:
                    from learning.flashsac_diagnostics import audit_replay_batchnorm
                    metrics.update({'bn/' + key: value for key, value in
                                    audit_replay_batchnorm(trainer, sac_batch).items()})
                    metrics['bn/measured_vector_step'] = trainer.steps + 1
                    metrics['bn/measured_update_step'] = trainer.update_step
                    print('REPLAY_BN_DIAGNOSTIC', json.dumps({k: v for k, v in metrics.items()
                                                           if k.startswith('bn/')}), flush=True)
                del sac_batch
                if tail_ready:
                    trainer.final_sac_completed += 1
            trainer.frames += env.num_envs
            trainer.steps += 1
            if config.cycle_mode and trainer.frames >= args.total_frames:
                trainer.final_sac_active = True
            metrics.update(trainer.advance_cycle(replay))
            if trainer.steps % args.log_every == 0:
                count, total_return, total_length = episode_window.tolist()
                metrics.update(episode_window_count=int(count), episode_window_return_sum=total_return,
                               episode_window_length_sum=total_length)
                episode_window.zero_()
                metrics.update(frames=trainer.frames, steps=trainer.steps, replay_size=replay.size,
                               intervention_fraction=intervened.float().mean().item(),
                               intervention_threshold=intervention.threshold,
                               final_sac_active=trainer.final_sac_active,
                               final_sac_completed=trainer.final_sac_completed)
                row = json.dumps(metrics)
                print(row, flush=True)
                log.write(row + '\n')
            if trainer.steps % args.save_every == 0:
                trainer.save(run_dir / f'step_{trainer.steps:08d}.pth', metadata, intervention)
            if stop_step is not None and trainer.steps >= stop_step:
                print(f'Bounded experiment stopped at vector step {trainer.steps}; '
                      'original LR budget and training schedule retained.', flush=True)
                break
        trainer.save(run_dir / 'last.pth', metadata, intervention)
    print(f'Saved {run_dir / "last.pth"}', flush=True)


def main():
    args = parse_args()
    config, cfg, cfg_train, student, metadata = prepare(args)
    if args.check_only:
        check_update(student, metadata, config)
        return
    from env.sim.app import launch_app_from_args, run_and_close
    launch_app_from_args(args)
    run_and_close(lambda: train(args, config, cfg, cfg_train, student, metadata))


if __name__ == '__main__':
    main()
