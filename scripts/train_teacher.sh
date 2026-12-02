#!/bin/bash
# Stage 2: train the privileged dense-tracking teacher on the retargeted G1 dataset (Isaac Sim).
# Data: set env.motion_file in ultra/data/cfg/g1_teacher.yaml (default InterAct/OMOMO_retarget_aug).
# Multi-GPU: CUDA_VISIBLE_DEVICES=2,3 NUM_GPUS=2 bash scripts/train_teacher.sh
set -e
cd "$(dirname "$0")/.."
num_gpus="${NUM_GPUS:-1}"
if [[ ! "$num_gpus" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_GPUS must be a positive integer." >&2
    exit 2
fi

launcher=(python)
distributed_args=()
if [[ "$num_gpus" != 1 ]]; then
    launcher=(torchrun --standalone --nnodes=1 --nproc_per_node="$num_gpus")
    distributed_args=(--multi_gpu)
fi

exec "${launcher[@]}" ultra/run.py --task UltraG1Retarget \
    --cfg_env ultra/data/cfg/g1_teacher.yaml \
    --cfg_train ultra/data/cfg/train/rlg/g1_teacher.yaml \
    --headless \
    --output_path output/teacher \
    "${distributed_args[@]}" \
    "$@"
