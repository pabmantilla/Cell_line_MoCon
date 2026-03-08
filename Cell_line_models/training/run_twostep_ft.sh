#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --qos=bio_ai
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/grid/wsbs/home_norepl/pmantill/LentiMPRA_mcs/Cell_line_MoCon/Cell_line_models/training/slurm_logs/%x_%j.out
#SBATCH --error=/grid/wsbs/home_norepl/pmantill/LentiMPRA_mcs/Cell_line_MoCon/Cell_line_models/training/slurm_logs/%x_%j.err
#
# Runs full_twostep_ft.py: stage 1 (head-only) + stage 2 (full model)
# Results saved to: Cell_line_models/training/results/<name>/
#
# Usage:
#   sbatch run_twostep_ft.sh --name hepg2_v1 --config ../configs/mpra_HepG2.json
#   sbatch run_twostep_ft.sh --name wtc11_v1 --config ../configs/mpra_WTC11.json
#   sbatch run_twostep_ft.sh --name hepg2_v1  # resubmit: reloads saved args

CELL_MODELS_DIR=/grid/wsbs/home_norepl/pmantill/LentiMPRA_mcs/Cell_line_MoCon/Cell_line_models
LENTIMOCON=/grid/wsbs/home_norepl/pmantill/LentiMPRA_mcs/LentiMoCon
cd "$CELL_MODELS_DIR/training"
mkdir -p slurm_logs

# Parse --name for SLURM job rename; everything else forwarded to full_twostep_ft.py
PASSTHROUGH_ARGS=("$@")
MODEL_NAME=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --name) MODEL_NAME="$2"; shift 2;;
        *) shift;;
    esac
done

[ -z "$MODEL_NAME" ] && echo "Error: --name required" && exit 1
scontrol update JobId="$SLURM_JOB_ID" JobName="$MODEL_NAME" 2>/dev/null

source "$LENTIMOCON/mpra_agft/bin/activate"
module load cuda12.3/toolkit/12.3.2
module load alphagenome/v1

# NVIDIA libs for JAX GPU
NVIDIA_LIBS="$LENTIMOCON/mpra_agft/lib/python3.11/site-packages/nvidia"
export LD_LIBRARY_PATH="$NVIDIA_LIBS/cusparse/lib:$NVIDIA_LIBS/cublas/lib:$NVIDIA_LIBS/cusolver/lib:$NVIDIA_LIBS/cufft/lib:$NVIDIA_LIBS/cudnn/lib:$NVIDIA_LIBS/cuda_cupti/lib:$NVIDIA_LIBS/cuda_runtime/lib:$NVIDIA_LIBS/nvjitlink/lib:$NVIDIA_LIBS/nccl/lib:$LD_LIBRARY_PATH"
export PYTHONUNBUFFERED=1
export XLA_FLAGS="--xla_gpu_enable_command_buffer="

echo "=============================================="
echo "AlphaGenome Two-Stage FT: Cell Line Models"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURM_NODELIST"
echo "GPU:       $CUDA_VISIBLE_DEVICES"
echo "Model:     $MODEL_NAME"
echo "Start:     $(date)"
echo "=============================================="

python3 "$CELL_MODELS_DIR/training/full_twostep_ft.py" "${PASSTHROUGH_ARGS[@]}"

echo ""
echo "Done: $(date)"
