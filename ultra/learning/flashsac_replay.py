"""Shared replay fields for an asymmetric ULTRA actor and privileged critic."""

import torch

from .flashsac_observations import COMPACT_PRIVILEGED_DIM


class PrivilegedReplayLayout:
    """Store teacher obs, student obs and only the actor's learned features.

    Full mode consumes [teacher_obs, student_obs, student_mask], exactly like
    ULTRA's PPO critic. Compact mode consumes [privileged_1218, student_obs].
    The mask is already in student_obs; only full mode appends it again to
    sampled batches. Actor body/local-goal inputs also reference that
    student observation. Only the collected latent/task representation needs
    separate storage; it must never be recomputed using newer prior weights.

    Teacher/student fields are kept distinct: normalization, noise and masking
    differ, so similarly named physical quantities are not interchangeable.
    """

    def __init__(self, student, *, include_local_goal=False, compact_critic_obs=False):
        self.compact = compact_critic_obs
        self.teacher_dim = COMPACT_PRIVILEGED_DIM if self.compact else student.teacher_obs_dim
        self.student_dim = student.obs_dim
        self.mask_dim = student.mask_dim
        self.body_dim = student.body_dim
        self.feature_dim = student.task_repr_dim + student.vae_dim
        self.local_goal_dim = student.local_goal_dim if include_local_goal else 0
        self.local_start = student.goal_dim + student.command_dim
        self.body_start = self.local_start + student.local_goal_dim
        self.mask_start = self.body_start + self.body_dim + student.task_obs_dim
        # Matches UltraBuilder._split_mask_segments: goal, then local_goal.
        self.local_mask_start = min(student.goal_dim, self.mask_dim)
        self.local_mask_end = min(student.goal_dim + student.local_goal_dim, self.mask_dim)
        if self.mask_start + self.mask_dim != self.student_dim:
            raise ValueError('Replay layout must match the complete student observation layout')
        self.actor_dim = self.body_dim + self.feature_dim
        if self.local_goal_dim:
            self.actor_dim += self.local_goal_dim + 1
        # Compact mode already includes the mask inside the unchanged student
        # observation; full mode preserves the original PPO/v4 critic exactly.
        self.critic_dim = self.teacher_dim + self.student_dim + (0 if self.compact else self.mask_dim)
        self.storage_dim = self.teacher_dim + self.student_dim + self.feature_dim

    def _check(self, tensor, width, name):
        if tensor is None or tensor.shape[-1] != width:
            raise ValueError(f'{name} must have {width} features')

    @torch.no_grad()
    def pack(self, student_obs, teacher_obs, actor_state):
        self._check(student_obs, self.student_dim, 'student_obs')
        self._check(teacher_obs, self.teacher_dim, 'teacher_obs')
        self._check(actor_state, self.actor_dim, 'actor_state')
        if student_obs.shape[:-1] != teacher_obs.shape[:-1] or student_obs.shape[:-1] != actor_state.shape[:-1]:
            raise ValueError('Replay fields must have matching batch dimensions')
        features = actor_state[..., self.body_dim:self.body_dim + self.feature_dim]
        return torch.cat((teacher_obs, student_obs, features), dim=-1)

    def unpack(self, packed):
        self._check(packed, self.storage_dim, 'packed replay state')
        teacher, student, features = torch.split(
            packed, (self.teacher_dim, self.student_dim, self.feature_dim), dim=-1)
        mask = student[..., self.mask_start:self.mask_start + self.mask_dim]
        parts = [student[..., self.body_start:self.body_start + self.body_dim], features]
        if self.local_goal_dim:
            local = student[..., self.local_start:self.local_start + self.local_goal_dim]
            local_mask = mask[..., self.local_mask_start:self.local_mask_end]
            keep = ((local_mask.mean(-1, keepdim=True) > 0.5).to(packed.dtype)
                    if local_mask.shape[-1] else packed.new_ones((*packed.shape[:-1], 1)))
            parts.extend((local, keep))
        actor = torch.cat(parts, dim=-1)
        critic = torch.cat((teacher, student) if self.compact else (teacher, student, mask), dim=-1)
        return actor, critic
