"""Standalone ULTRA trainer for joint DAgger/CoSIL FlashSAC finetuning.

The frozen checkpoint posterior supervises the online prior. SAC gradients stop
at the prior. In cycle mode an EMA prior supplies frozen rollout snapshots and
replay stores teacher/student observations once plus collected actor latents.
The actor uses body/latent inputs; the default critic uses compact privileged
features + unchanged student observations. Full mode retains teacher + student
+ mask, reconstructed without storing duplicated input fields.
Teacher actions and terminal observations are captured before environment resets.
"""

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .flashsac_upstream.distribution import safe_tanh_log_det_jacobian
from .flashsac_upstream.network import FlashSACActor, FlashSACDoubleCritic
from .flashsac_upstream.reward_normalization import RewardNormalizer
from .flashsac_upstream.scheduler import ramp_cosine_decay_scheduler
from .flashsac_critic import EncoderDoubleCritic
from .flashsac_cycle import KLSnapshotSchedule
from .flashsac_replay import PrivilegedReplayLayout
from .flashsac_observations import COMPACT_LAYOUT_VERSION, KEY_BODY_NAMES


@dataclass
class FlashSACConfig:
    decoder_init: str = 'flashsac'
    batch_size: int = 16384
    compact_critic_obs: bool = True
    replay_capacity: int = 10_000_000  # buffer_max_length: total FIFO storage slots
    learning_starts: int = 2_000_000  # buffer_min_length: valid rows for SAC / generation handover
    updates_per_step: int = 2  # 32 SAC updates per 16 vector steps
    n_step: int = 3
    actor_update_period: int = 1
    actor_noise_zeta_mu: float = 2.0
    actor_noise_zeta_max: int = 16
    prior_batch_size: int = 16384
    prior_horizon_length: int = 16
    prior_mini_epochs: int = 4
    # Environment curriculum uses PPO rollout epochs, independent of prior updates.
    obs_curriculum_epoch_steps: int = 16
    learning_rate: float = 0.0001
    learning_rate_end: float = 0.00001
    temperature_learning_rate: float = 0.001
    temperature_learning_rate_end: float = 0.0001
    prior_learning_rate: float = 0.0001
    gamma: float = 0.99
    tau: float = 0.01
    hidden_dim: int = 512
    num_blocks: int = 2
    # Zero uses hidden_dim/num_blocks, retaining the existing shared CLI options.
    actor_hidden_dim: int = 0
    critic_hidden_dim: int = 0
    actor_num_blocks: int = 0
    critic_num_blocks: int = 0
    critic_state_encoder_dim: int = 512
    critic_action_encoder_dim: int = 512
    # Only the raw-state BN before the critic's state projection. The actor,
    # fusion/residual BNs and all optimizer schedules retain their own settings.
    critic_state_bn_momentum: float = 0.01
    num_bins: int = 101
    value_min: float = -5.0
    value_max: float = 5.0
    normalize_reward: bool = True
    normalized_return_max: float = 5.0
    reward_scale: float = 1.0
    temp_target_sigma: float = 0.09
    alpha_init: float = 0.01
    beta_init: float = 0.01
    cosil_mode: str = 'entropy'
    target_divergence: float = 0.8
    intervention_env_fraction: float = 0.5
    intervention_rate_init: float = 0.0
    intervention_rate_end: float = 0.0
    intervention_decay_fraction: float = 0.5
    intervention_hold_steps: int = 10
    intervention_tau_init: float = 0.5
    intervention_tau_lr: float = 1.0
    intervention_update_steps: int = 32  # one TEACH rollout iteration
    grad_norm: float = 1.0
    cycle_mode: bool = True
    perception_ema_tau: float = 0.04
    # All cycle timings count vector environment steps. Upstream's iteration
    # spans 32 such steps: min=1, max=200, window=20, check_interval=10.
    snapshot_min_iters: int = 2000
    snapshot_max_iters: int = 4000
    snapshot_update_mode: str = 'plateau'
    plateau_window: int = 200
    plateau_tol: float = 0.005
    plateau_patience: int = 3
    plateau_check_interval: int = 100
    final_sac_steps: int = 200  # TEACH final_sac_iters=200, train_every=32

    def validate(self):
        if any(isinstance(value, float) and not math.isfinite(value)
               for value in asdict(self).values()):
            raise ValueError('FlashSAC options must be finite')
        if self.decoder_init not in ('checkpoint', 'flashsac'):
            raise ValueError('decoder_init must be checkpoint or flashsac')
        if self.cosil_mode not in ('entropy', 'cosil', 'cosil_entropy'):
            raise ValueError('cosil_mode must be entropy, cosil or cosil_entropy')
        for name in ('batch_size', 'replay_capacity', 'learning_starts', 'updates_per_step',
                     'prior_batch_size', 'prior_horizon_length', 'prior_mini_epochs',
                     'obs_curriculum_epoch_steps',
                     'hidden_dim', 'num_blocks', 'intervention_hold_steps',
                     'n_step', 'actor_update_period', 'actor_noise_zeta_max', 'intervention_update_steps'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive')
        if self.batch_size < 2 or self.num_bins < 2:
            raise ValueError('batch_size and num_bins must be at least two')
        if self.learning_starts > self.replay_capacity:
            raise ValueError('learning_starts must fit in replay_capacity')
        for name in ('actor_hidden_dim', 'critic_hidden_dim', 'actor_num_blocks',
                     'critic_num_blocks', 'critic_state_encoder_dim', 'critic_action_encoder_dim',
                     'final_sac_steps'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be non-negative')
        for name in ('learning_rate', 'prior_learning_rate', 'reward_scale', 'alpha_init',
                     'temperature_learning_rate', 'temperature_learning_rate_end',
                     'beta_init', 'grad_norm', 'learning_rate_end', 'temp_target_sigma',
                     'normalized_return_max', 'actor_noise_zeta_mu'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('gamma', 'tau', 'intervention_env_fraction', 'intervention_rate_init',
                     'intervention_rate_end', 'intervention_decay_fraction'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in [0, 1]')
        if self.intervention_decay_fraction == 0 or self.tau == 0 or self.gamma == 0:
            raise ValueError('gamma, tau and intervention_decay_fraction must be positive')
        if not self.value_min < self.value_max:
            raise ValueError('value_min must be less than value_max')
        if not 0 < self.critic_state_bn_momentum <= 1:
            raise ValueError('critic_state_bn_momentum must be in (0, 1]')
        if not self.critic_state_encoder_dim and self.critic_state_bn_momentum != 0.01:
            raise ValueError('critic_state_bn_momentum requires the critic state encoder')
        if self.normalize_reward and (self.value_min, self.value_max) != (
                -self.normalized_return_max, self.normalized_return_max):
            raise ValueError('Normalized rewards require value support +/- normalized_return_max')
        if min(self.target_divergence, self.intervention_tau_init, self.intervention_tau_lr) < 0:
            raise ValueError('Divergence targets and intervention thresholds/rates must be non-negative')
        if self.snapshot_update_mode not in ('plateau', 'max_only'):
            raise ValueError('snapshot_update_mode must be plateau or max_only')
        for name in ('snapshot_min_iters', 'snapshot_max_iters', 'plateau_window',
                     'plateau_patience', 'plateau_check_interval'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be positive')
        if self.snapshot_min_iters > self.snapshot_max_iters:
            raise ValueError('snapshot_min_iters must not exceed snapshot_max_iters')
        if not 0 < self.perception_ema_tau <= 1 or self.plateau_tol <= 0:
            raise ValueError('perception_ema_tau must be in (0, 1] and plateau_tol must be positive')
        if self.cycle_mode and self.replay_capacity < 2 * self.learning_starts:
            raise ValueError('cycle_mode requires replay_capacity >= 2 * learning_starts')


# These names are ULTRA's existing decoder, including its original internal FiLM.
# The separate rl_finetune_film is never constructed for this trainer.
DECODER_MODULES = ('actor_encoder', 'h_norm', 'z_norm', 'film', 'actor_mlp', 'mu',
                   'sigma', 'local_goal_pred_head', 'local_goal_skip')
UNUSED_MODULES = ('encoder_net', 'encoder_mu_head', 'encoder_logvar_head',
                  'critic_encoder', 'value', 'critic_mlp', 'critic_value',
                  'modal_projection', 'latent_decoder', 'goal_dynamics_head')


def build_student(network_config, obs_dim, action_dim, checkpoint=None):
    from .ultra_network_builder_obj_v3 import UltraBuilder

    config = copy.deepcopy(network_config)
    modal = config.setdefault('modal_config', {})
    modal.update(freeze_encoder_decoder=False, freeze_prior_path=False,
                 freeze_critic_path=False, freeze_point_encoder=False,
                 freeze_tokenizers=False, rl_finetune_film_scope='global')
    builder = UltraBuilder()
    builder.load(config)
    student = builder.build('ultra', input_shape=(obs_dim,), actions_num=action_dim,
                            num_seqs=1, value_size=1)
    if student.fixed_uniform_sphere:
        raise ValueError('FlashSAC prior supervision requires a Gaussian or learned sphere prior; '
                         'fixed_uniform_sphere checkpoints have no learned latent prior')
    if checkpoint is not None:
        saved = checkpoint['model']
        weights = {k.removeprefix('a2c_network.'): v for k, v in saved.items()
                   if k.startswith('a2c_network.')}
        current = student.state_dict()
        # All policy/perception tensors must match, even for a fresh SAC decoder:
        # the frozen reference still defines supervision from the supplied policy.
        optional = ('critic_', 'value.', 'modal_projection.', 'rl_finetune_film.')
        missing = [k for k in current if not k.startswith(optional) and
                   (k not in weights or weights[k].shape != current[k].shape)]
        unexpected = [k for k in weights if k not in current and not k.startswith(optional)]
        if missing or unexpected:
            raise ValueError(f'Student checkpoint/config mismatch. Missing or wrong shapes: '
                             f'{missing[:12]}; unexpected: {unexpected[:12]}. '
                             'Pass the original student training YAML with --cfg_train.')
        if any('running_mean_std' in k for k in saved):
            raise ValueError('Normalized-input student checkpoints require their input normalizer')
        student.load_state_dict({k: v for k, v in weights.items()
                                 if k in current and current[k].shape == v.shape}, strict=False)
    return student


@torch.no_grad()
def normalize_parameters(network):
    for module in network.modules():
        if hasattr(module, 'normalize_parameters'):
            module.normalize_parameters()


class StudentActor(nn.Module):
    def __init__(self, student, action_dim, config):
        super().__init__()
        self.student = student
        self.decoder_init = config.decoder_init
        self.action_dim = action_dim
        for name, parameter in student.named_parameters():
            if name.startswith(tuple(n + '.' for n in UNUSED_MODULES)):
                parameter.requires_grad_(False)
            if self.decoder_init == 'flashsac' and name.split('.')[0] in DECODER_MODULES:
                parameter.requires_grad_(False)
        # Existing fixed_sigma is a trainable log-standard-deviation for SAC.
        if self.decoder_init == 'checkpoint' and isinstance(student.sigma, nn.Parameter):
            student.sigma.requires_grad_(True)
        self.decoder = None
        if self.decoder_init == 'flashsac':
            input_dim = student.body_dim + student.vae_dim + student.task_repr_dim
            self.decoder = FlashSACActor(config.actor_num_blocks or config.num_blocks, input_dim,
                                         config.actor_hidden_dim or config.hidden_dim, action_dim)
            normalize_parameters(self.decoder)
        self.eval()

    @property
    def state_dim(self):
        net = self.student
        local = net.local_goal_dim + 1 if self.decoder is None and net.local_goal_skip is not None else 0
        return net.body_dim + net.task_repr_dim + net.vae_dim + local

    @torch.no_grad()
    def encode(self, obs, prior_model=None):
        """Cache the frozen prior's latent and the trainable decoder's direct inputs."""
        net = self.student
        prior = (prior_model if prior_model is not None else net)._prior({'obs': obs})
        split = net._split_modalities(obs)
        parts = [split['body']]
        if net.sphere_task_prior:
            parts.append(prior['task_repr'])
        parts.append(net._project_latent(prior['mu'], zero_fallback=True))
        if self.decoder is None and net.local_goal_skip is not None:
            mask = net._split_mask_segments(split['mask']).get('local_goal')
            keep = (mask.mean(-1, keepdim=True) > 0.5) if mask is not None else obs.new_ones((len(obs), 1))
            parts.extend([split['local_goal'], keep.to(obs.dtype)])
        return torch.cat(parts, -1)

    def decode(self, state, training=False, deterministic=False, noise=None):
        net = self.student
        if state.shape[-1] != self.state_dim:
            raise ValueError('SAC state must contain cached latent and decoder inputs')
        if self.decoder is None:
            body, task_repr, z, rest = torch.split(
                state, [net.body_dim, net.task_repr_dim, net.vae_dim,
                        self.state_dim - net.body_dim - net.task_repr_dim - net.vae_dim], dim=-1)
            inputs = {'vae_latent': z, 'task_repr': task_repr,
                      'decoder_inputs': {'body': body, 'local_goal': None, 'mask': None}}
            if net.local_goal_skip is not None:
                inputs['decoder_inputs']['local_goal'] = rest[:, :net.local_goal_dim]
                inputs['local_goal_keep'] = rest[:, -1:]
            mean_action, log_std = net._trunk(inputs)
            mean = torch.atanh(mean_action.clamp(-0.999999, 0.999999))
            std = log_std.clamp(-10, 2).exp()
        else:
            mean, std = self.decoder.get_mean_and_std(state, training)
        return self._sample(mean, std, deterministic, noise)

    def parameter_groups(self):
        prior, decoder = [], []
        for name, parameter in self.student.named_parameters():
            if parameter.requires_grad:
                group = decoder if name.split('.')[0] in DECODER_MODULES else prior
                group.append(parameter)
        if self.decoder is not None:
            decoder.extend(self.decoder.parameters())
        return prior, decoder

    def forward(self, obs, training=False, deterministic=False):
        # Train the prior through supervision, independently of SAC.
        with torch.no_grad():
            prior = self.student._prior({'obs': obs})
            if self.student.fixed_uniform_sphere:
                # A fixed latent at deployment keeps SAC's state/action mapping stationary.
                z = self.student._project_latent(torch.zeros_like(prior['mu']), zero_fallback=True)
            else:
                z = self.student._project_latent(prior['mu'], zero_fallback=True)
        if self.decoder is None:
            inputs = {'obs': obs, 'vae_latent': z}
            if self.student.sphere_task_prior:
                inputs['task_repr'] = prior['task_repr']
            mean_action, log_std = self.student._trunk(inputs)
            # Preserve the checkpoint's deterministic, clipped action at transfer.
            mean = torch.atanh(mean_action.clamp(-0.999999, 0.999999))
            std = log_std.clamp(-10, 2).exp()
        else:
            parts = [self.student._split_modalities(obs)['body']]
            if self.student.sphere_task_prior:
                parts.append(prior['task_repr'])
            parts.append(z)
            mean, std = self.decoder.get_mean_and_std(torch.cat(parts, -1), training)
        return self._sample(mean, std, deterministic)

    @staticmethod
    def _sample(mean, std, deterministic, noise=None):
        distribution = torch.distributions.Normal(mean, std)
        raw = mean if deterministic else (distribution.rsample() if noise is None else mean + std * noise)
        log_prob = (distribution.log_prob(raw) - safe_tanh_log_det_jacobian(raw)).sum(-1)
        return raw.tanh(), log_prob, mean.tanh()


def categorical_target(log_probs, rewards, terminated, penalty, gamma, low, high):
    bins = log_probs.shape[-1]
    support = torch.linspace(low, high, bins, device=rewards.device)
    values = rewards[:, None] + gamma * (1 - terminated[:, None]) * (support - penalty[:, None])
    positions = (values.clamp(low, high) - low) / ((high - low) / (bins - 1))
    lower = positions.floor().long().clamp(0, bins - 1)
    upper = (lower + 1).clamp(max=bins - 1)
    fraction = positions - lower
    target = torch.zeros_like(log_probs)
    target.scatter_add_(1, lower, log_probs.exp() * (1 - fraction))
    target.scatter_add_(1, upper, log_probs.exp() * fraction)
    return target


class Replay:
    """CPU ring storing complete one-step transitions, including terminal next obs."""
    def __init__(self, capacity, obs_dim, action_dim):
        self.capacity, self.size, self.position = capacity, 0, 0
        shapes = {'obs': obs_dim, 'next_obs': obs_dim, 'action': action_dim,
                  'teacher': action_dim, 'next_teacher': action_dim,
                  'reward': 1, 'terminated': 1}
        required = capacity * sum(shapes.values()) * 4
        available = next((int(line.split()[1]) * 1024 for line in
                          Path('/proc/meminfo').read_text().splitlines()
                          if line.startswith('MemAvailable:')), required + 2**30)
        if required > available - 2**30:
            raise MemoryError(f'Replay needs {required / 2**30:.1f} GiB. Reduce --replay-capacity.')
        self.data = {key: torch.empty(capacity, width) for key, width in shapes.items()}

    def add(self, **transition):
        count = transition['obs'].shape[0]
        if count > self.capacity:
            raise ValueError('replay_capacity must hold at least one environment step')
        indices = (torch.arange(count) + self.position) % self.capacity
        for key, value in transition.items():
            self.data[key][indices] = value.detach().reshape(count, -1).to(device='cpu', dtype=torch.float32)
        self.position = (self.position + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch_size, device):
        indices = torch.randint(self.size, (batch_size,))
        return {key: value[indices].to(device) for key, value in self.data.items()}


class TeacherIntervention:
    """Error-triggered teacher takeovers with an adaptive threshold and hold time."""
    def __init__(self, num_envs, device, config):
        self.config = config
        self.hold = torch.zeros(num_envs, device=device, dtype=torch.long)
        index = torch.arange(num_envs, device=device, dtype=torch.float64)
        fraction = config.intervention_env_fraction
        self.mixed = ((index + 1) * fraction).floor() > (index * fraction).floor()
        self.threshold = config.intervention_tau_init
        self._takeovers = torch.zeros((), device=device)
        self._observations, self._steps = 0, 0
        self._num_mixed = int(self.mixed.sum())

    @torch.no_grad()
    def select(self, action, mean, teacher, progress):
        cfg = self.config
        fraction = min(progress / cfg.intervention_decay_fraction, 1.0)
        rate = cfg.intervention_rate_init + fraction * (cfg.intervention_rate_end - cfg.intervention_rate_init)
        error = (mean - teacher).square().sum(-1)
        trigger = self.mixed & (error > self.threshold)
        if rate <= 0:
            self.hold.zero_()
        else:
            self.hold[trigger] = cfg.intervention_hold_steps
        selected = self.mixed & (self.hold > 0)
        if rate > 0 and self._num_mixed:
            self._takeovers += selected.sum()
            self._observations += self._num_mixed
        self._steps += 1
        if self._steps % cfg.intervention_update_steps == 0:
            if rate > 0 and self._observations:
                actual = self._takeovers.item() / self._observations
                log_tau = math.log(max(self.threshold, 1e-300)) + cfg.intervention_tau_lr * (actual - rate)
                self.threshold = math.exp(min(math.log(1e3), max(math.log(1e-3), log_tau)))
            self._takeovers.zero_()
            self._observations = 0
        self.hold.sub_(1).clamp_(min=0)
        return torch.where(selected[:, None], teacher, action), selected


class FlashSACFinetune:
    def __init__(self, student, action_dim, config, device):
        config.validate()
        self.cfg, self.device = config, torch.device(device)
        self.reference = copy.deepcopy(student).to(device).eval().requires_grad_(False)
        self.actor = StudentActor(student, action_dim, config).to(device)
        prior, decoder = self.actor.parameter_groups()
        self.prior_parameters, self.decoder_parameters = prior, decoder
        self.prior_optimizer = torch.optim.Adam(prior, lr=config.prior_learning_rate)
        self.actor_optimizer = torch.optim.Adam(decoder, lr=config.learning_rate)
        # Joint mode also stores collected latents, as TEACH does. Recomputing an
        # evolving prior on old raw observations changes the replay state/action map.
        self.state_dim = self.actor.state_dim
        self.replay_layout = PrivilegedReplayLayout(
            student, include_local_goal=self.actor.decoder is None and student.local_goal_skip is not None,
            compact_critic_obs=config.compact_critic_obs)
        self.critic_state_dim = self.replay_layout.critic_dim
        self.prior_ema = self.snapshot = None
        self.schedule = KLSnapshotSchedule(config)
        self.snapshot_generation = 0
        self.monitor_kl_sum, self.monitor_kl_count = 0.0, 0
        if config.cycle_mode:
            self.prior_ema = copy.deepcopy(student).to(device).eval().requires_grad_(False)
            self.snapshot = copy.deepcopy(self.prior_ema).eval().requires_grad_(False)
        critic_cls, critic_kwargs = FlashSACDoubleCritic, {}
        if config.critic_state_encoder_dim or config.critic_action_encoder_dim:
            critic_cls = EncoderDoubleCritic
            critic_kwargs = dict(state_dim=self.critic_state_dim,
                                 state_feature_dim=config.critic_state_encoder_dim,
                                 action_feature_dim=config.critic_action_encoder_dim)
        self.critic = critic_cls(config.critic_num_blocks or config.num_blocks,
                                 self.critic_state_dim + action_dim,
                                 config.critic_hidden_dim or config.hidden_dim, config.num_bins,
                                 config.value_min, config.value_max, **critic_kwargs).to(device)
        normalize_parameters(self.critic)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        if getattr(self.critic, 'state_norm', None) is not None:
            # Deliberately tune only the online critic. Target forward always
            # uses batch statistics; keep its buffer update rule unchanged too.
            self.critic.state_norm.momentum = config.critic_state_bn_momentum
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(config.alpha_init), device=device))
        self.log_beta = nn.Parameter(torch.tensor(math.log(config.beta_init), device=device))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.temperature_learning_rate)
        self.beta_optimizer = torch.optim.Adam([self.log_beta], lr=config.learning_rate)
        self.frames, self.steps = 0, 0
        self.update_step = 0
        self.final_sac_active, self.final_sac_completed = False, 0
        self.target_entropy = 0.5 * action_dim * math.log(2 * math.pi * math.e * config.temp_target_sigma**2)
        self.reward_normalizer = (RewardNormalizer(config.gamma, config.normalized_return_max,
                                                   True, self.device) if config.normalize_reward else None)
        self.schedulers = {}
        self.schedule_updates = None
        self._rollout_noise, self._noise_count, self._noise_length = None, 0, 1
        ns = torch.arange(1, config.actor_noise_zeta_max + 1, device=self.device).float()
        self._noise_cdf = (ns ** -config.actor_noise_zeta_mu).cumsum(0)
        self._noise_cdf /= self._noise_cdf[-1].clone()

    def configure_budget(self, vector_steps):
        self.schedule_updates = max(1, vector_steps * self.cfg.updates_per_step)
        for name in ('actor', 'critic', 'alpha', 'beta'):
            updates = self.schedule_updates if name == 'critic' else max(
                1, self.schedule_updates // self.cfg.actor_update_period)
            peak = self.cfg.temperature_learning_rate if name == 'alpha' else self.cfg.learning_rate
            end = self.cfg.temperature_learning_rate_end if name == 'alpha' else self.cfg.learning_rate_end
            schedule = ramp_cosine_decay_scheduler(peak, peak, end, int(1e-6 * updates), updates)
            self.schedulers[name] = torch.optim.lr_scheduler.LambdaLR(
                getattr(self, name + '_optimizer'),
                lr_lambda=lambda step, schedule=schedule, peak=peak: schedule(step) / peak)

    def architecture(self):
        return dict(actor_input_dim=self.actor.student.actor_encoder_input,
                    cached_state_dim=self.actor.state_dim, critic_state_dim=self.critic_state_dim,
                    critic_observation=('compact_privileged_obs+student_obs' if self.cfg.compact_critic_obs
                                        else 'teacher_obs+student_obs+student_mask'),
                    compact_critic_obs=self.cfg.compact_critic_obs,
                    compact_layout_version=COMPACT_LAYOUT_VERSION if self.cfg.compact_critic_obs else None,
                    compact_key_body_names=list(KEY_BODY_NAMES) if self.cfg.compact_critic_obs else None,
                    replay_storage_dim=self.replay_layout.storage_dim,
                    replay_teacher_obs_dim=self.replay_layout.teacher_dim,
                    replay_student_obs_dim=self.replay_layout.student_dim,
                    replay_actor_feature_dim=self.replay_layout.feature_dim,
                    action_dim=self.actor.action_dim,
                    actor_hidden_dim=(self.cfg.actor_hidden_dim or self.cfg.hidden_dim)
                    if self.actor.decoder is not None else None,
                    critic_hidden_dim=self.cfg.critic_hidden_dim or self.cfg.hidden_dim,
                    actor_num_blocks=(self.cfg.actor_num_blocks or self.cfg.num_blocks)
                    if self.actor.decoder is not None else None,
                    critic_num_blocks=self.cfg.critic_num_blocks or self.cfg.num_blocks,
                    critic_state_encoder_dim=self.cfg.critic_state_encoder_dim,
                    critic_action_encoder_dim=self.cfg.critic_action_encoder_dim,
                    critic_num_qs=self.critic.num_qs, critic_num_bins=self.cfg.num_bins,
                    decoder_init=self.cfg.decoder_init,
                    checkpoint_actor_mlp_units=[module.out_features for module in self.actor.student.actor_mlp
                                                if isinstance(module, nn.Linear)]
                    if self.actor.decoder is None else None)

    @torch.no_grad()
    def encode(self, obs):
        return self.actor.encode(obs, self.snapshot)

    @torch.no_grad()
    def pack_replay(self, obs, teacher_obs, actor_state=None, *, privileged_obs=None):
        if actor_state is None:
            actor_state = self.encode(obs)
        if self.cfg.compact_critic_obs and privileged_obs is None:
            raise ValueError('Compact replay requires live privileged_obs; normalized teacher_obs cannot substitute')
        critic_obs = privileged_obs if self.cfg.compact_critic_obs else teacher_obs
        return self.replay_layout.pack(obs, critic_obs, actor_state)

    def act(self, state, training=False, deterministic=False):
        return self.actor.decode(state, training=training, deterministic=deterministic)

    @torch.no_grad()
    def rollout_action(self, state):
        if self._rollout_noise is None or self._noise_count >= self._noise_length:
            self._rollout_noise = torch.randn(len(state), self.actor.action_dim, device=self.device)
            self._noise_length = int(torch.searchsorted(self._noise_cdf,
                                                       torch.rand((), device=self.device))) + 1
            self._noise_count = 0
        self._noise_count += 1
        return self.actor.decode(state, noise=self._rollout_noise)

    @staticmethod
    def _kl(predicted, target_mu, target_logvar):
        logvar = predicted['logvar'].clamp(-10, 10)
        target_logvar = target_logvar.clamp(-10, 10)
        return (0.5 * (logvar - target_logvar +
                       (target_logvar.exp() + (target_mu - predicted['mu']).square()) /
                       logvar.exp() - 1)).mean(-1).clamp_min(0)

    def update_prior(self, obs, teacher_obs):
        student = self.actor.student
        with torch.no_grad():
            encoded = self.reference._encoder({'obs': obs, 'teacher_obs': teacher_obs})
            reference_prior = self.reference._prior({'obs': obs})
            target_mu = encoded['mu']
            if not student.sphere_task_prior:
                target_mu = target_mu + reference_prior['mu']
        predicted = student._prior({'obs': obs})
        if student.sphere_task_prior:
            loss = obs.new_zeros(())
            if not student.fixed_uniform_sphere:
                loss = F.mse_loss(student._project_latent(predicted['mu'], zero_fallback=True),
                                  student._project_latent(target_mu, zero_fallback=True))
            loss = loss + F.mse_loss(predicted['task_repr'], reference_prior['task_repr'])
        else:
            loss = self._kl(predicted, target_mu, encoded['logvar']).mean()
        self.prior_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.prior_parameters, self.cfg.grad_norm)
        self.prior_optimizer.step()
        if self.cfg.cycle_mode:
            with torch.no_grad():
                ema_params = dict(self.prior_ema.named_parameters())
                prior_ids = {id(parameter) for parameter in self.prior_parameters}
                for name, parameter in student.named_parameters():
                    if id(parameter) in prior_ids:
                        ema_params[name].lerp_(parameter, self.cfg.perception_ema_tau)
                for ema_buffer, buffer in zip(self.prior_ema.buffers(), student.buffers()):
                    ema_buffer.copy_(buffer)
                # Measure the training EMA on the same current rollout states,
                # independently of the frozen snapshot deployed to the environment.
                ema_prediction = self.prior_ema._prior({'obs': obs})
                kl = self._kl(ema_prediction, target_mu, encoded['logvar'])
                self.monitor_kl_sum, self.monitor_kl_count = kl.sum().item(), len(kl)
        return loss.detach().item()

    def advance_cycle(self, replay):
        if not self.cfg.cycle_mode or self.final_sac_active:
            return {}
        self.schedule.observe(self.monitor_kl_sum, self.monitor_kl_count)
        reason = self.schedule.replacement_reason()
        metrics = {'cycle/ema_kl': self.schedule.last_kl,
                   'cycle/snapshot_age': self.schedule.age,
                   'cycle/kl_relative_improvement': self.schedule.improvement,
                   'cycle/plateau_streak': self.schedule.streak,
                   'cycle/replacement_reason': None}
        if reason and replay.can_begin_generation():
            replay.begin_generation()
            self.snapshot.load_state_dict(self.prior_ema.state_dict())
            self.snapshot_generation += 1
            self.schedule.reset()
            metrics['cycle/replacement_reason'] = reason
            print(f'[cycle] snapshot {self.snapshot_generation}: {reason}; '
                  f'SAC samples generation {replay.sample_generation} while new replay fills', flush=True)
        metrics.update({'cycle/snapshot_generation': self.snapshot_generation,
                        'cycle/sample_generation': replay.sample_generation,
                        'cycle/replay_filling': replay.filling,
                        'cycle/new_replay_rows': replay.new_generation_rows()})
        return metrics

    @torch.no_grad()
    def monitor_prior(self, obs, teacher_obs):
        """Fresh per-vector-step EMA metric, independent of optimizer cadence."""
        encoded = self.reference._encoder({'obs': obs, 'teacher_obs': teacher_obs})
        target_mu = encoded['mu']
        if not self.actor.student.sphere_task_prior:
            target_mu = target_mu + self.reference._prior({'obs': obs})['mu']
        kl = self._kl(self.prior_ema._prior({'obs': obs}), target_mu, encoded['logvar'])
        self.monitor_kl_sum, self.monitor_kl_count = kl.sum().item(), len(kl)

    def penalty(self, log_prob, mean, teacher):
        penalty = torch.zeros_like(log_prob)
        if self.cfg.cosil_mode != 'cosil':
            penalty = penalty + self.log_alpha.exp().detach() * log_prob
        if self.cfg.cosil_mode != 'entropy':
            penalty = penalty + self.log_beta.exp().detach() * (mean - teacher).square().sum(-1)
        return penalty

    def _step(self, name, loss):
        optimizer = getattr(self, name + '_optimizer')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # FlashSAC normalizes its weights after Adam; it does not clip SAC gradients.
        optimizer.step()
        if name in self.schedulers:
            self.schedulers[name].step()

    def update(self, batch):
        cfg = self.cfg
        if cfg.cosil_mode != 'entropy' and not {'teacher', 'next_teacher'} <= batch.keys():
            raise ValueError('CoSIL updates require current and next teacher actions in replay')
        actor_obs, obs = self.replay_layout.unpack(batch['obs'])
        actor_next_obs, next_obs = self.replay_layout.unpack(batch['next_obs'])
        metrics = {}
        # TEACH/upstream update the actor first, every actor_update_period critic steps.
        if self.update_step % cfg.actor_update_period == 0:
            actions, log_probs, means = self.act(torch.cat([actor_obs, actor_next_obs]), training=True)
            action, log_prob, mean = (value[:len(obs)] for value in (actions, log_probs, means))
            self.critic.requires_grad_(False)
            try:
                q, _ = self.critic(obs, action, training=False)
                actor_loss = (self.penalty(log_prob, mean, batch.get('teacher')) - q.min(dim=0).values).mean()
                self._step('actor', actor_loss)
            finally:
                self.critic.requires_grad_(True)
            if self.actor.decoder is not None:
                normalize_parameters(self.actor.decoder)
            if 'teacher' in batch:
                divergence = (mean.detach() - batch['teacher']).square().sum(-1).mean()
                metrics['divergence'] = divergence.item()
            entropy = -log_prob.detach().mean()
            if cfg.cosil_mode != 'cosil':
                self._step('alpha', self.log_alpha.exp() * (entropy - self.target_entropy))
            if cfg.cosil_mode != 'entropy':
                self._step('beta', self.log_beta.exp() * (cfg.target_divergence - divergence))
            metrics.update(actor_loss=actor_loss.item(), entropy=entropy.item(),
                           entropy_error=entropy.item() - self.target_entropy)

        with torch.no_grad():
            action, log_prob, mean = self.act(actor_next_obs)
            obs_all = torch.cat([obs, next_obs])
            act_all = torch.cat([batch['action'], action])
            # Target BN computes batch statistics on BOTH s and s', independently
            # of the online critic. Copying online running buffers changes FlashSAC.
            q_all, info = self.target(obs_all, act_all, training=True)
            q = q_all[:, len(obs):]
            log_probs = info['log_prob'][:, len(obs):][
                q.argmin(dim=0), torch.arange(len(obs), device=obs.device)]
            rewards = batch['reward'].flatten() * cfg.reward_scale
            if self.reward_normalizer is not None:
                rewards = self.reward_normalizer.normalize_rewards(rewards)
            target = categorical_target(log_probs, rewards, batch['terminated'].flatten(),
                                        self.penalty(log_prob, mean, batch.get('next_teacher')),
                                        cfg.gamma**cfg.n_step, cfg.value_min, cfg.value_max)
        predicted_q, info = self.critic(obs_all, act_all, training=True)
        critic_loss = -(target.unsqueeze(0) * info['log_prob'][:, :len(obs)]).sum(-1).mean()
        self._step('critic', critic_loss)
        normalize_parameters(self.critic)
        with torch.no_grad():
            for target_parameter, parameter in zip(self.target.parameters(), self.critic.parameters()):
                target_parameter.lerp_(parameter, cfg.tau)
        self.update_step += 1
        with torch.no_grad():
            support = torch.linspace(cfg.value_min, cfg.value_max, cfg.num_bins, device=obs.device)
            metrics.update({
                'critic/q_batch_mean': predicted_q[:, :len(obs)].min(0).values.mean().item(),
                'critic/target_mean': (target * support).sum(-1).mean().item(),
                'critic/target_edge_mass': target[:, [0, -1]].sum(-1).mean().item(),
                'critic/reward_mean': rewards.mean().item(),
            })
        metrics.update(critic_loss=critic_loss.item(), alpha=self.log_alpha.exp().item(),
                       beta=self.log_beta.exp().item(), update_step=self.update_step,
                       critic_lr=self.critic_optimizer.param_groups[0]['lr'],
                       alpha_lr=self.alpha_optimizer.param_groups[0]['lr'],
                       target_entropy=self.target_entropy)
        return metrics

    def save(self, path, metadata, intervention):
        state = {'format': 'ultra_flashsac_finetune_v5', 'config': asdict(self.cfg),
                 'metadata': metadata, 'frames': self.frames, 'steps': self.steps,
                 'architecture': self.architecture(), 'update_step': self.update_step,
                 'final_sac_active': self.final_sac_active, 'final_sac_completed': self.final_sac_completed,
                 'schedule_updates': self.schedule_updates,
                 'schedulers': {name: scheduler.state_dict() for name, scheduler in self.schedulers.items()},
                 'actor': self.actor.state_dict(), 'reference': self.reference.state_dict(),
                 'critic': self.critic.state_dict(), 'target': self.target.state_dict(),
                 'log_alpha': self.log_alpha.detach(), 'log_beta': self.log_beta.detach(),
                 'intervention_threshold': intervention.threshold}
        if self.reward_normalizer is not None:
            normalizer = self.reward_normalizer
            state['reward_normalizer'] = dict(G_r_max=normalizer.G_r_max,
                mean=normalizer.G_rms.mean, var=normalizer.G_rms.var, count=normalizer.G_rms.count)
        if self.cfg.cycle_mode:
            state.update(prior_ema=self.prior_ema.state_dict(), snapshot=self.snapshot.state_dict(),
                         snapshot_generation=self.snapshot_generation, schedule=self.schedule.state_dict())
        for name in ('prior', 'actor', 'critic', 'alpha', 'beta'):
            state[name + '_optimizer'] = getattr(self, name + '_optimizer').state_dict()
        path = Path(path)
        temporary = path.with_suffix('.tmp')
        torch.save(state, temporary)
        temporary.replace(path)

    def restore(self, checkpoint, intervention):
        version = checkpoint.get('format')
        if version not in ('ultra_flashsac_finetune_v4', 'ultra_flashsac_finetune_v5'):
            raise ValueError('v1/v2/v3 used different critic inputs/SAC semantics; exact resume requires a v4/v5 '
                             'FlashSAC checkpoint. Start a new run with the original --resume_from student.')
        saved_config, saved_architecture = dict(checkpoint['config']), dict(checkpoint['architecture'])
        if 'obs_curriculum_epoch_steps' not in saved_config:
            raise ValueError('Checkpoint predates the observation curriculum fix. '
                             'Start the comparison from the original student via --resume_from; '
                             'the old run is not an equivalent corrected-curriculum resume.')
        # Older checkpoints updated the prior once per vector step. Resuming
        # them requires explicitly retaining that schedule and saved batch size.
        saved_config.setdefault('prior_horizon_length', 1)
        saved_config.setdefault('prior_mini_epochs', 1)
        saved_config.setdefault('critic_state_bn_momentum', 0.01)
        if version == 'ultra_flashsac_finetune_v4':
            if self.cfg.compact_critic_obs:
                raise ValueError('v4 resume requires --compact-critic-obs false and the original training options')
            saved_config.setdefault('compact_critic_obs', False)
            saved_architecture.update(compact_critic_obs=False, compact_layout_version=None,
                                      compact_key_body_names=None)
        current_config = asdict(self.cfg)
        if current_config != saved_config:
            raise ValueError('Resume with the same FlashSAC options as the saved checkpoint')
        if self.architecture() != saved_architecture:
            raise ValueError('FlashSAC checkpoint architecture does not match this student')
        for name in ('actor', 'reference'):
            getattr(self, name).load_state_dict(checkpoint[name])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target.load_state_dict(checkpoint['target'])
        with torch.no_grad():
            self.log_alpha.copy_(checkpoint['log_alpha'])
            self.log_beta.copy_(checkpoint['log_beta'])
        for name in ('prior', 'actor', 'critic', 'alpha', 'beta'):
            getattr(self, name + '_optimizer').load_state_dict(checkpoint[name + '_optimizer'])
        if checkpoint['schedulers']:
            # Construct before restoring the saved optimizer LR (LambdaLR initializes it).
            self.configure_budget(checkpoint['schedule_updates'] // self.cfg.updates_per_step)
            for name, state in checkpoint['schedulers'].items():
                self.schedulers[name].load_state_dict(state)
                getattr(self, name + '_optimizer').load_state_dict(checkpoint[name + '_optimizer'])
        if self.reward_normalizer is not None:
            normalizer, saved = self.reward_normalizer, checkpoint['reward_normalizer']
            normalizer.G_r.zero_()  # Environments/replay restart; episodic returns must too.
            normalizer.G_r_max.copy_(saved['G_r_max'])
            for name in ('mean', 'var', 'count'):
                getattr(normalizer.G_rms, name).copy_(saved[name])
        self.frames, self.steps = checkpoint['frames'], checkpoint['steps']
        self.update_step = checkpoint['update_step']
        self.final_sac_active = checkpoint['final_sac_active']
        self.final_sac_completed = checkpoint['final_sac_completed']
        intervention.threshold = checkpoint['intervention_threshold']
        if self.cfg.cycle_mode:
            self.prior_ema.load_state_dict(checkpoint['prior_ema'])
            self.snapshot.load_state_dict(checkpoint['snapshot'])
            self.snapshot_generation = checkpoint['snapshot_generation']
            self.schedule.load_state_dict(checkpoint['schedule'])
        print('Restored weights and optimizers. Replay refills from fresh environment rollouts.', flush=True)
