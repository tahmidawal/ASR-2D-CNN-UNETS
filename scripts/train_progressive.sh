#!/bin/bash
#SBATCH --job-name=sr_progressive
#SBATCH --output=logs/sr_progressive_%j.out
#SBATCH --error=logs/sr_progressive_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

# Load modules
module load python/3.10

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Change to working directory
cd /cluster/home/tawal01/ASR/20256-10-16-ASR

# Create logs directory if it doesn't exist
mkdir -p logs

echo "=========================================="
echo "Starting Progressive SR Training"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Date: $(date)"
echo "=========================================="
echo "Configuration:"
echo "  Model: sr-unet-progressive"
echo "  Resolution: 92x92 → 256x256"
echo "  Strategy: Gradual upsampling"
echo "=========================================="

# Run training
python train_poisson2d_sr.py \
    --config configs/poisson2d_sr_progressive.yaml \
    --name sr_progressive \
    --gpu 0 \
    --check_fem_every 25

echo "=========================================="
echo "Training completed at $(date)"
echo "Results saved to: save/sr_progressive/"

# Run evaluation
echo "=========================================="
echo "Running evaluation on best model..."

python eval_poisson2d_sr.py \
    --config configs/poisson2d_sr_progressive.yaml \
    --checkpoint save/sr_progressive/epoch-best.pth \
    --output_dir results/sr_progressive \
    --gpu 0 \
    --num_samples 500

echo "=========================================="
echo "Running accuracy test..."

python test_sr_accuracy.py \
    --config configs/poisson2d_sr_progressive.yaml \
    --checkpoint save/sr_progressive/epoch-best.pth \
    --gpu 0 \
    --num_tests 50 \
    --freq_range 1 10 \
    --output_dir test_results/sr_progressive

echo "=========================================="
echo "All tasks completed successfully!"