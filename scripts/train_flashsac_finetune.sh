#!/usr/bin/env bash
set -euo pipefail
# Standalone ULTRA entry point. All training and FlashSAC network code is bundled
# under ultra/learning; Python dependencies are in ULTRA's environment.yml.
# Activate the environment created by scripts/setup_isaacsim_env.sh:
# conda activate ultra-isaacsim
# cd /path/to/ULTRA
# Examples:
# bash scripts/train_flashsac_finetune.sh /path/student.pth --decoder-init checkpoint
# bash scripts/train_flashsac_finetune.sh /path/student.pth --decoder-init flashsac
# Temperature default: LR 1e-3 -> 1e-4 (actor/critic remain 1e-4 -> 1e-5).
# Corrected-curriculum control: --temperature-learning-rate 1e-4 --temperature-learning-rate-end 1e-5
# Both arms should start from the same original student checkpoint and seed.
# A tested checkpoint-resume comparison is documented in docs/flashsac-port-audit.md:
# --temperature-learning-rate 1e-2 --temperature-learning-rate-end 1e-3
# --critic-state-bn-momentum 0.04. This was validated on a continuation, not a fresh actor.
# Append --check-only for a CPU checkpoint/gradient check without starting Isaac Sim.
# --cfg_train must describe the supplied student's network architecture.
# --cosil-mode entropy|cosil|cosil_entropy; --intervention-rate-init/end control DAgger.
# Defaults use entropy mode and zero teacher intervention; both are configurable.
# Prior supervision uses a frozen copy of the checkpoint posterior (prior + encoder).
# Decoder and distributional double-Q critic learn through SAC; SAC detaches the prior.
# FlashSAC defaults: batch 16384, 8192 envs, 2 critic updates/vector step, actor every critic update,
# 3-step returns, gamma .99, target tau .01, LR 1e-4 -> 1e-5, target sigma .09.
# Rewards use FlashSAC return normalization (G_max=5), with categorical support [-5, 5].
# Actor/critic: 2 residual blocks, width 512; critic state/action branches: 512 each.
# --compact-critic-obs true (default): privileged 1218 + unchanged student 1496 = 2714.
# All 39 position errors at t+1/t+16 survive; named 14-link rotation/velocity/IG subset.
# --compact-critic-obs false restores teacher 4052 + student 1496 + repeated mask 242 = 5790.
# Both modes have a separate 29-action input branch. Prior/posterior inputs stay unchanged.
# --actor-hidden-dim/--critic-hidden-dim and --actor-num-blocks/--critic-num-blocks
# override the shared --hidden-dim/--num-blocks settings independently.
# --critic-state-encoder-dim 0 --critic-action-encoder-dim 0 disables TEACH's branches.
# cycle_mode defaults to true. Online prior -> EMA -> frozen rollout snapshot.
# Cycle timing options count vector environment steps (upstream iterations span 32 steps).
# --snapshot-min-iters 2000 --snapshot-max-iters 4000
# --snapshot-update-mode plateau uses adjacent mean-KL windows and relative change:
# --plateau-window 200 --plateau-tol 0.005 --plateau-patience 3 --plateau-check-interval 100
# --snapshot-update-mode max_only uses the maximum lifetime alone.
# One FIFO replay stores privileged obs + student obs + collected latent/task features
# in float16 (1218 + 1496 + 64 = 2778 default dims; full mode 5612). Sampling reconstructs the
# critic's repeated mask and the actor's body/local-goal inputs from student obs.
# The next state uses the following time slot; no duplicate next-state array.
# Entropy mode omits teacher-action storage; CoSIL adds 29 float16 values/state.
# At 10M slots / 8192 envs this needs about 52.9 GiB RAM (53.4 GiB with CoSIL).
# Full mode needs about 105.6 GiB RAM. No separate next-state array is allocated.
# Current 2 updates retain the old SAMPLE reuse ratio of 4, not optimizer/EMA timing.
# --updates-per-step 8 increases critic sampled rows/new transition to 16.
# LR, tau, prior batch and vector-step snapshot/tail timings retain their existing defaults.
# --check-only prints the memory estimate without allocating the large replay.
# --replay-capacity 10000000 is buffer_max_length (rounded down to whole vector steps).
# --learning-starts 2000000 is buffer_min_length, counting valid transitions.
# The current TEACH checkout uses 2600000; pass --learning-starts 2600000 to match that value.
# Initial SAC updates wait for this minimum; the prior trains during collection.
# New-generation data fills to --learning-starts while SAC samples the old generation.
# Snapshot replacement bounds the eligible generation's history even before the FIFO is full.
# --replay-capacity must fit 2 * ceil(learning_starts/num_envs) * num_envs
# + 2 * n_step * num_envs for handover (allow headroom for reset-invalid rows).
# --cycle-mode false stores online-prior latents without snapshot generations.
# After total_frames, cycle mode freezes perception and completes handover, then
# --final-sac-steps 200 additional vector steps with eligible SAC updates (0 disables).
# --bn-diagnostics-every 100 logs read-only probes on actual training replay batches.
# --critic-state-bn-momentum 0.01 changes ONLY the online critic's first state BN.
# --stop-after-steps N bounds this invocation without shortening total-frames/LR schedules.
# Architecture and effective replay settings are printed; architecture.json is saved.
# Training resumes with --resume-training /path/last.pth and the original options.
# New checkpoints use v5. Checkpoints predating the curriculum fix require a fresh run.
# Replay refills after resume. Outputs use a new timestamped directory each run.
if (( $# == 0 )); then
    echo "Usage: $0 <student.pth> [--decoder-init checkpoint|flashsac] [training options]" >&2
    exit 2
fi
if [[ "$1" == --help || "$1" == -h ]]; then
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    exec "${ULTRA_PYTHON:-python}" ultra/run_flashsac_finetune.py --help
fi
student_checkpoint="$1"
shift
if [[ ! -r "$student_checkpoint" ]]; then
    echo "Student checkpoint is missing or unreadable: $student_checkpoint" >&2
    exit 1
fi
# Resolve relative to the caller before switching to the repository directory.
student_checkpoint="$(realpath "$student_checkpoint")"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${ULTRA_PYTHON:-python}" -u ultra/run_flashsac_finetune.py \
    --task UltraDistillObjV3RL \
    --cfg_env ultra/data/cfg/g1_student_finetune.yaml \
    --cfg_train ultra/data/cfg/train/rlg/g1_student_vae.yaml \
    --resume_from "$student_checkpoint" \
    --num_envs 8192 \
    --headless \
    --output_path output/flashsac_finetune \
    "$@"
