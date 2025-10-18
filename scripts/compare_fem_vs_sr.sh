#!/bin/bash
#SBATCH --job-name=fem_vs_sr
#SBATCH --output=logs/fem_vs_sr_%j.out
#SBATCH --error=logs/fem_vs_sr_%j.err
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1

# Load modules
module load python/3.10

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Change to working directory
cd /cluster/home/tawal01/ASR/20256-10-16-ASR

mkdir -p logs
mkdir -p fem_vs_sr_comparison

echo "=========================================="
echo "FEM HR (256×256) vs FEM LR (92×92) + SR Model Comparison"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Date: $(date)"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "=========================================="
echo "Comparing two approaches:"
echo "  METHOD 1: FEM solved directly at 256×256"
echo "  METHOD 2: FEM solved at 92×92, then upsampled with SR model"
echo ""
echo "Goal: Determine which approach is more accurate"
echo "=========================================="

# Run comparison benchmark
python compare_fem_vs_sr.py \
    --config save/sr_baseline/config.yaml \
    --checkpoint save/sr_baseline/epoch-best.pth \
    --num_tests 20 \
    --output_dir fem_vs_sr_comparison \
    --gpu 0

echo "=========================================="
echo "Comparison completed at $(date)"
echo "Results saved to: fem_vs_sr_comparison/"
echo "=========================================="
