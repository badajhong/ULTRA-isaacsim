"""The optional G1 critic representation, independent of the pretrained policy.

Select physical features BEFORE the teacher's normalization/clipping. The full
4052-d teacher observation and 1496-d student observation remain unchanged.
All 39 body position errors survive at both reference horizons. Rotation,
velocity and reference IG use the explicitly named 14-link subset below.
The critic's existing input BatchNorm handles these raw feature scales.
"""

import torch

from utils import torch_utils


COMPACT_PRIVILEGED_DIM = 1218
COMPACT_LAYOUT_VERSION = 'g1_1218_v1'
KEY_BODY_NAMES = (
    'left_hip_yaw_link', 'left_knee_link', 'left_ankle_roll_link',
    'right_hip_yaw_link', 'right_knee_link', 'right_ankle_roll_link',
    'torso_link', 'mid360_link',
    'left_shoulder_yaw_link', 'left_elbow_link', 'left_rubber_hand',
    'right_shoulder_yaw_link', 'right_elbow_link', 'right_rubber_hand',
)
CONTACT_BODY_NAMES = (
    'left_ankle_pitch_link', 'left_ankle_roll_link',
    'right_ankle_pitch_link', 'right_ankle_roll_link',
    'left_rubber_hand', 'right_rubber_hand',
)

# Exact order of compute_humanoid_observations_max's teacher concatenation,
# then compute_obj_observations, then the two IG fields. One horizon is 2026.
TEACHER_FIELDS = (
    ('height', 1), ('position', 114), ('rotation', 234), ('velocity', 117),
    ('angular_velocity', 117), ('contact', 39), ('position_error', 117),
    ('rotation_error', 234), ('contact_error', 39), ('reference_position', 117),
    ('reference_rotation', 234), ('velocity_error', 117),
    ('angular_velocity_error', 117), ('previous_command', 29),
    ('joint_position', 29), ('joint_velocity', 29), ('zero_torque', 29),
    ('previous_joint_position', 29), ('previous_joint_velocity', 29),
    ('object_velocity', 3), ('object_angular_velocity', 3),
    ('object_position_error', 3), ('object_rotation_error', 6),
    ('object_velocity_error', 3), ('object_angular_velocity_error', 3),
    ('current_ig', 117), ('ig_error', 117),
)


def _split_horizon(observation):
    return dict(zip((name for name, _ in TEACHER_FIELDS),
                    observation.split([width for _, width in TEACHER_FIELDS], dim=-1)))


@torch.no_grad()
def compact_privileged_observation(raw_teacher, root_states, object_states, joint_position,
                                   reference_joint_position_t16, root_goal, success_awarded,
                                   key_ids, contact_ids):
    """Return [shared 491, t+1 348, t+16 377, goal height/success 2].

Inputs all refer to the SAME environment state, including terminal states.
No random sampling, policy evaluation, or environment mutation occurs here.
The t+1 joint error is already in student_obs's unchanged local goal.
"""
    if raw_teacher.ndim != 2 or raw_teacher.shape[-1] != 4052:
        raise ValueError('Compact G1 critic requires raw teacher observations of width 4052')
    batch = len(raw_teacher)
    for value, width, name in ((root_states, 13, 'root'), (object_states, 13, 'object'),
                               (joint_position, 29, 'joints'),
                               (reference_joint_position_t16, 29, 't+16 joints'),
                               (root_goal, 3, 'root goal')):
        if value.shape != (batch, width):
            raise ValueError(f'Compact G1 critic {name} must have shape {(batch, width)}')
    if success_awarded.numel() != batch or key_ids.numel() != 14 or contact_ids.numel() != 6:
        raise ValueError('Compact G1 critic requires 14 key links, 6 contacts and one success flag/env')
    current, future = map(_split_horizon, raw_teacher.split(2026, dim=-1))

    def key(values, width):
        return values.reshape(batch, 39, width).index_select(1, key_ids).flatten(1)

    heading = torch_utils.calc_heading_quat_inv(root_states[:, 3:7])
    object_position = object_states[:, :3] - root_states[:, :3]
    object_position[:, 2] = object_states[:, 2]  # same height convention as student
    object_position = torch_utils.quat_rotate(heading, object_position)
    object_rotation = torch_utils.quat_to_tan_norm(
        torch_utils.quat_mul(heading, object_states[:, 3:7]))
    shared = torch.cat((
        current['height'], current['rotation'][:, :6], current['velocity'][:, :3],
        current['angular_velocity'][:, :3],
        current['joint_position'], current['joint_velocity'],
        current['position'],  # ALL 38 non-root positions, not just key links
        key(current['rotation'], 6), key(current['velocity'], 3),
        key(current['angular_velocity'], 3), current['contact'].index_select(1, contact_ids),
        object_position, object_rotation, current['object_velocity'],
        current['object_angular_velocity'], current['current_ig'],
    ), dim=-1)

    def reference(fields):
        # Teacher IG uses independently perturbed headings at the two horizons.
        # Recover each reference IG, then use ONE common current IG in both
        # errors. Do not falsely treat the two noisy current IGs as identical.
        ig_error = fields['ig_error'] + fields['current_ig'] - current['current_ig']
        return torch.cat((
            fields['position_error'],  # ALL 39, including reference root displacement
            key(fields['rotation_error'], 6), key(fields['velocity_error'], 3),
            key(fields['angular_velocity_error'], 3),
            fields['contact_error'].index_select(1, contact_ids),
            fields['object_position_error'], fields['object_rotation_error'],
            fields['object_velocity_error'], fields['object_angular_velocity_error'],
            key(ig_error, 3),
        ), dim=-1)

    t1 = reference(current)
    t16 = torch.cat((reference(future), joint_position - reference_joint_position_t16), dim=-1)
    extra = torch.cat((root_states[:, 2:3] - root_goal[:, 2:3],
                       success_awarded.reshape(batch, 1).to(raw_teacher.dtype)), dim=-1)
    result = torch.cat((shared, t1, t16, extra), dim=-1)
    if (shared.shape[-1], t1.shape[-1], t16.shape[-1], result.shape[-1]) != (491, 348, 377, 1218):
        raise RuntimeError('Compact privileged observation layout changed')
    return result


class CompactPrivilegedObservation:
    """Read the live G1 task without changing either teacher or student inputs."""

    def __init__(self, task):
        self.task = task
        names = list(task.sim.body_names)
        if len(names) != 39 or names[0] != 'pelvis' or len(set(names)) != 39:
            raise ValueError('Compact privileged observations require the 39-link G1 layout')
        try:
            keys = [names.index(name) for name in KEY_BODY_NAMES]
            contacts = [names.index(name) for name in CONTACT_BODY_NAMES]
        except ValueError as exc:
            raise ValueError('Compact G1 critic is missing a required named body') from exc
        if contacts != [6, 7, 13, 14, 28, 38]:
            raise ValueError('G1 body ordering disagrees with the teacher contact layout')
        self.key_ids = torch.tensor(keys, device=task.obs_buf.device)
        self.contact_ids = torch.tensor(contacts, device=task.obs_buf.device)

    @torch.no_grad()
    def __call__(self):
        task = self.task
        # Match _compute_observations_iter's t+16 clamp/stand-still semantics.
        last = task.max_episode_length[task.data_id] - 1
        t = torch.minimum(task.progress_buf, last)
        t16 = torch.minimum(t + 16, last)
        t16 = torch.where(task.is_stand_still, task.stand_still_frame, t16)
        reference_joints = task.hoi_data[task.data_id, t16, 13:42]
        return compact_privileged_observation(
            task.obs_buf, task._humanoid_root_states, task._target_states, task._dof_pos,
            reference_joints, task.rl_target_root_pos, task.rl_goal_success_awarded,
            self.key_ids, self.contact_ids)
