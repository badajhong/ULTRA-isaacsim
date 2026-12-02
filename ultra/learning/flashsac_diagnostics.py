"""Read-only BN diagnostics on replay batches and frozen-rollout calibration."""
import copy

import torch
from torch.nn import functional as F

from .flashsac_finetune import categorical_target
from .flashsac_upstream.layer import UnitBatchNorm, EnsembleUnitBatchNorm


def _seed_diagnostic(seed, device):
    # torch.manual_seed also seeds every CUDA device. Only touch generators
    # protected by this diagnostic's fork_rng context.
    torch.random.default_generator.manual_seed(seed)
    if device.type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def audit_replay_batchnorm(trainer, batch, *, seed=123):
    """Compare the training and inference paths on ONE supplied replay batch.

    Copies networks, preserves RNG, and never updates original parameters or
    buffers. The caller can pass an actual training minibatch; unlike fresh
    rollout calibration, that directly tests the distribution used for fitting Q.
    This is a consistency diagnostic, not a test of policy return or Q accuracy.
    """
    devices = [trainer.device] if trainer.device.type == 'cuda' else []
    with torch.inference_mode(False), torch.random.fork_rng(devices=devices), torch.no_grad():
        _seed_diagnostic(seed, trainer.device)
        return _audit_replay_batchnorm(trainer, batch)


def _audit_replay_batchnorm(trainer, batch):
    actor_obs, obs = trainer.replay_layout.unpack(batch['obs'])
    actor_next, next_obs = trainer.replay_layout.unpack(batch['next_obs'])
    count = len(obs)
    if count < 2:
        raise ValueError('BN diagnostic needs at least two replay rows')
    metrics = {}

    def record(key, value):
        value = torch.as_tensor(value).detach().float()
        if not torch.isfinite(value).all():
            raise RuntimeError('Nonfinite replay BN diagnostic: ' + key)
        metrics[key] = value.mean().item()

    def watch(model, prefix):
        handles = []
        def hook(name):
            def capture(module, args):
                x = args[0].float()
                dim = 1 if x.ndim == 3 else 0
                mean = x.mean(dim)
                var = x.var(dim, correction=0)
                parts = [('all', slice(None))]
                if name == 'embedder.norm' and getattr(model, 'state_projection', None) is not None:
                    split = model.state_projection.weight.shape[1]
                    parts = [('state', slice(0, split)), ('action', slice(split, None))]
                for label, part in parts:
                    key = f'{prefix}/{name}/{label}'
                    running_var = module.running_var[..., part]
                    shift = (mean[..., part] - module.running_mean[..., part]) / (running_var + module.eps).sqrt()
                    ratio = ((var[..., part] + module.eps) / (running_var + module.eps)).sqrt()
                    record(key + '/mean_shift_rms', shift.square().mean().sqrt())
                    record(key + '/std_ratio_p50', ratio.median())
                    record(key + '/std_ratio_p95', torch.quantile(ratio.flatten(), .95))
            return capture
        for name, module in model.named_modules():
            if isinstance(module, (UnitBatchNorm, EnsembleUnitBatchNorm)):
                handles.append(module.register_forward_pre_hook(hook(name)))
        return handles

    def with_input_batch_moments(norm, values, forward):
        mean, var = norm.running_mean.clone(), norm.running_var.clone()
        try:
            norm.running_mean.copy_(values.mean(0))
            norm.running_var.copy_(values.var(0, correction=0))
            return forward()
        finally:
            norm.running_mean.copy_(mean)
            norm.running_var.copy_(var)

    # Fixed paired noise separates a BN-path change from sampling variation.
    if trainer.actor.decoder is not None:
        actor = copy.deepcopy(trainer.actor.decoder).requires_grad_(False)
        states = torch.cat((actor_obs, actor_next))
        mean_eval, std_eval = actor.get_mean_and_std(states, training=False)
        input_mean, _ = with_input_batch_moments(actor.embedder.norm, states,
            lambda: actor.get_mean_and_std(states, training=False))
        record('actor/input_bn_only_mean_action_mae',
               (mean_eval[:count].tanh() - input_mean[:count].tanh()).abs())
        handles = watch(actor, 'actor')
        try:
            mean_batch, std_batch = actor.get_mean_and_std(states, training=True)
        finally:
            for handle in handles:
                handle.remove()
        noise = torch.randn_like(mean_eval)
        sampled_eval = (mean_eval + std_eval * noise).tanh()
        sampled_batch = (mean_batch + std_batch * noise).tanh()
        next_action = sampled_eval[count:]
        record('actor/mean_action_mae', (mean_eval[:count].tanh() - mean_batch[:count].tanh()).abs())
        record('actor/paired_sample_action_mae', (sampled_eval[:count] - sampled_batch[:count]).abs())
        record('actor/log_std_mae', (std_eval[:count].log() - std_batch[:count].log()).abs())
        record('actor/eval_std', std_eval[:count])
        record('actor/batch_std', std_batch[:count])
    else:
        next_action = trainer.act(actor_next)[0]
    critic = copy.deepcopy(trainer.critic).requires_grad_(False)
    q_eval = critic(obs, batch['action'], training=False)[0].min(0).values
    if getattr(critic, 'state_norm', None) is not None:
        q_input = with_input_batch_moments(critic.state_norm, torch.cat((obs, next_obs)),
            lambda: critic(obs, batch['action'], training=False)[0].min(0).values)
        record('critic/state_input_only_q_gap_mae', (q_eval - q_input).abs())
    handles = watch(critic, 'critic')
    try:
        q_batch = critic(torch.cat((obs, next_obs)),
                         torch.cat((batch['action'], next_action)), training=True)[0][:, :count].min(0).values
    finally:
        for handle in handles:
            handle.remove()
    gap = (q_eval - q_batch).abs()
    record('critic/q_eval_mean', q_eval)
    record('critic/q_batch_mean', q_batch)
    record('critic/q_mode_gap_mae', gap)
    record('critic/q_mode_gap_p95', torch.quantile(gap, .95))
    record('critic/q_batch_std', q_batch.std(correction=0))
    return metrics


def sample_env_partition(replay, env_ids, batch_size):
    """Sample valid n-step starts from one disjoint set of environments."""
    low, high = replay._bounds()
    if high < low or not replay.valid[:, env_ids].any():
        raise ValueError('No valid rollout data in this environment partition')
    rows = torch.randint(low, high + 1, (batch_size,)) % replay.T
    envs = env_ids[torch.randint(len(env_ids), (batch_size,))]
    bad = ~replay.valid[rows, envs]
    while bad.any():
        count = int(bad.sum())
        rows[bad] = torch.randint(low, high + 1, (count,)) % replay.T
        envs[bad] = env_ids[torch.randint(len(env_ids), (count,))]
        bad = ~replay.valid[rows, envs]
    return rows, envs


def audit_critic_batchnorm(trainer, replay, *, updates=500, batch_size=2048, seed=123):
    """Calibrate only copied BN buffers; evaluate on different environments.

    Actor, online/target critic weights, and the original BN buffers stay fixed.
    All checkpoints are compared against the SAME held-out TD targets. Targets
    use FlashSAC's current+next batch-stat path and original environment reward.
    These are fresh-rollout diagnostics, not an on-training-replay evaluation.
    """
    devices = [trainer.device] if trainer.device.type == 'cuda' else []
    with torch.inference_mode(False), torch.random.fork_rng(devices=devices):
        _seed_diagnostic(seed, trainer.device)
        return _audit(trainer, replay, updates, batch_size)


def _audit(trainer, replay, updates, batch_size):
    cfg = trainer.cfg
    if replay.num_envs < 4 or updates < 1 or batch_size < 2:
        raise ValueError('BN audit needs >=4 envs, >=1 update and batch size >=2')
    if cfg.cosil_mode != 'entropy':
        raise ValueError('BN audit currently implements entropy-mode targets only')
    split = replay.num_envs * 3 // 4
    calibration_envs, heldout_envs = torch.arange(split), torch.arange(split, replay.num_envs)
    baseline = copy.deepcopy(trainer.critic).requires_grad_(False)
    calibrated = copy.deepcopy(baseline)
    batch_stat = copy.deepcopy(baseline)
    target = copy.deepcopy(trainer.target).requires_grad_(False)
    original_buffers = {name: value.clone() for name, value in trainer.critic.named_buffers()}
    support = torch.linspace(cfg.value_min, cfg.value_max, cfg.num_bins, device=trainer.device)

    @torch.no_grad()
    def inputs(envs):
        rows, ids = sample_env_partition(replay, envs, batch_size)
        data = replay.gather(rows, ids, trainer.device)
        actor_obs, obs = trainer.replay_layout.unpack(data['obs'])
        actor_next, obs_next = trainer.replay_layout.unpack(data['next_obs'])
        next_action, logp, _ = trainer.act(actor_next)
        policy_action, _, _ = trainer.act(actor_obs, deterministic=True)
        return dict(obs=obs, action=data['action'], policy_action=policy_action,
                    obs_all=torch.cat((obs, obs_next)),
                    action_all=torch.cat((data['action'], next_action)),
                    terminated=data['terminated'].flatten(), reward=data['reward'].flatten(),
                    logp=logp)

    heldout = []
    with torch.no_grad():
        for _ in range(4):
            b = inputs(heldout_envs)
            qs, info = target(b['obs_all'], b['action_all'], training=True)
            log_probs = info['log_prob'][:, batch_size:][
                qs[:, batch_size:].argmin(0), torch.arange(batch_size, device=trainer.device)]
            reward = b['reward'] * cfg.reward_scale
            if trainer.reward_normalizer is not None:
                reward = trainer.reward_normalizer.normalize_rewards(reward)
            projection = categorical_target(log_probs, reward, b['terminated'],
                trainer.log_alpha.exp() * b['logp'], cfg.gamma**cfg.n_step, cfg.value_min, cfg.value_max)
            b['reward_target'] = (projection * support).sum(-1)
            # Fixed candidates: logged action, actor mean, zero, and a local perturbation.
            b['candidates'] = torch.stack((b['action'], b['policy_action'], torch.zeros_like(b['action']),
                                          (b['action'] + .1 * torch.randn_like(b['action'])).clamp(-1, 1)), 1)
            b['batch_q'] = batch_stat(b['obs_all'], b['action_all'], training=True)[0][:, :batch_size].min(0).values
            heldout.append(b)

    @torch.no_grad()
    def rankings(model, b):
        obs = b['obs'][:, None].expand(-1, 4, -1).reshape(-1, b['obs'].shape[-1])
        q = model(obs, b['candidates'].flatten(0, 1), training=False)[0].min(0).values
        return q.reshape(-1, 4).argmax(-1)

    def action_gradient(model, b):
        with torch.enable_grad():
            obs = b['obs'][:256].detach().clone()
            action = b['policy_action'][:256].detach().clone().requires_grad_(True)
            q = model(obs, action, training=False)[0].min(0).values
            return torch.autograd.grad(q.sum(), action)[0].detach()

    for b in heldout:
        b['baseline_ranking'] = rankings(baseline, b)
        b['baseline_gradient'] = action_gradient(baseline, b)

    def evaluate(model, count):
        values = {}
        def record(key, value):
            value = torch.as_tensor(value).detach().float()
            if not torch.isfinite(value).all():
                raise RuntimeError('Nonfinite BN audit result: ' + key)
            values[key] = values.get(key, 0.) + value.mean().item() / len(heldout)
        for b in heldout:
            with torch.no_grad():
                q = model(b['obs'], b['action'], training=False)[0].min(0).values
                record('q_mean', q)
                record('batch_stat_q_mean', b['batch_q'])
                record('abs_running_vs_batch_q_gap', (q - b['batch_q']).abs())
                target_q = b['reward_target']
                record('reward_target_mean', target_q)
                record('reward_td_mae', (q - target_q).abs())
                record('reward_batch_stat_td_mae', (b['batch_q'] - target_q).abs())
                record('candidate_ranking_changed_fraction', (rankings(model, b) != b['baseline_ranking']).float())
            gradient = action_gradient(model, b)
            cosine = F.cosine_similarity(gradient, b['baseline_gradient'], dim=-1)
            record('action_gradient_cosine_vs_original', cosine)
            record('opposed_action_gradient_fraction', (cosine < 0).float())
            record('action_gradient_norm', gradient.norm(dim=-1))
        return dict(bn_updates=count, **values)

    checkpoints = [evaluate(calibrated, 0)]
    milestones = {min(50, updates), min(200, updates), updates}
    with torch.no_grad():
        for i in range(1, updates + 1):
            b = inputs(calibration_envs)
            calibrated(b['obs_all'], b['action_all'], training=True)
            if i in milestones:
                checkpoints.append(evaluate(calibrated, i))
                print('BN_AUDIT_PROGRESS', i, checkpoints[-1], flush=True)
    # Ensure this experiment cannot silently change the saved policy or weights.
    for (_, original), (_, adjusted) in zip(trainer.critic.named_parameters(), calibrated.named_parameters()):
        assert torch.equal(original, adjusted), 'Calibration changed critic weights'
    for name, value in trainer.critic.named_buffers():
        assert torch.equal(value, original_buffers[name]), 'Original BN buffers changed'
    shifts = {}
    new_buffers = dict(calibrated.named_buffers())
    for name, before in baseline.named_buffers():
        if name.endswith('running_mean'):
            variance = new_buffers[name.replace('running_mean', 'running_var')]
            shift = (before - new_buffers[name]) / (variance + 1e-5).sqrt()
            shifts[name] = shift.square().mean().sqrt().item()
    # Isolate which statistic group affects inference. These deliberately partial
    # replacements are causal probes, NOT proposed calibrations for deployment.
    ablations = {}
    groups = ('state_input', 'fusion_state', 'fusion_action', 'residual')
    if getattr(baseline, 'state_projection', None) is not None:
        fusion_split = baseline.state_projection.weight.shape[1]
        for group in groups:
            probe = copy.deepcopy(baseline)
            with torch.no_grad():
                for name, value in probe.named_buffers():
                    if not name.endswith(('running_mean', 'running_var')):
                        continue
                    if (group == 'state_input' and name.startswith('state_norm.')) or (
                            group == 'residual' and name.startswith('encoder.')):
                        value.copy_(new_buffers[name])
                    elif name.startswith('embedder.norm.') and group in ('fusion_state', 'fusion_action'):
                        part = slice(0, fusion_split) if group == 'fusion_state' else slice(fusion_split, None)
                        value[..., part].copy_(new_buffers[name][..., part])
            ablations[group] = evaluate(probe, updates)
    return dict(calibration_env_ids=calibration_envs.tolist(), heldout_env_ids=heldout_envs.tolist(),
                minibatch_size=batch_size, calibration_current_plus_next_rows=2 * batch_size,
                checkpoints=checkpoints, normalized_mean_shift_by_layer=shifts,
                isolated_buffer_replacements=ablations,
                weights_unchanged=True, original_buffers_unchanged=True,
                note='BN buffers only, momentum unchanged, disjoint envs; fixed targets, fresh rollout, not old training replay.')
