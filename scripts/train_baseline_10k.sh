#!/bin/bash
#SBATCH --job-name=sr_base_10k
#SBATCH --output=logs/sr_baseline_10k_%j.out
#SBATCH --error=logs/sr_baseline_10k_%j.err
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1  # Request A100 GPU

# Load modules
module load python/3.10

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Change to working directory
cd /cluster/home/tawal01/ASR/20256-10-16-ASR

# Create logs directory if it doesn't exist
mkdir -p logs

echo "=========================================="
echo "Starting Super-Resolution Training (10k samples)"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Date: $(date)"
echo "=========================================="
echo "Configuration:"
echo "  Model: sr-unet-direct"
echo "  Resolution: 92x92 → 256x256"
echo "  Training samples: 10,000"
echo "  Validation samples: 1,000"
echo "  Batch size: 16"
echo "  Target accuracy: < 1e-8 MSE"
echo "=========================================="

# Run training
python train_poisson2d_sr.py \
    --config configs/poisson2d_sr_baseline_10k.yaml \
    --name sr_baseline_10k \
    --gpu 0 \
    --check_fem_every 20

# Check if training succeeded
if [ $? -eq 0 ]; then
    echo "=========================================="
    echo "Training completed successfully at $(date)"
    echo "Results saved to: save/sr_baseline_10k/"

    # Check if best checkpoint exists before evaluation
    if [ -f save/sr_baseline_10k/epoch-best.pth ]; then
        # Run evaluation on best checkpoint
        echo "=========================================="
        echo "Running evaluation on best model..."

        python eval_poisson2d_sr.py \
            --config configs/poisson2d_sr_baseline_10k.yaml \
            --checkpoint save/sr_baseline_10k/epoch-best.pth \
            --output_dir results/sr_baseline_10k \
            --gpu 0 \
            --num_samples 500

        echo "=========================================="
        echo "Evaluation completed"
        echo "Results saved to: results/sr_baseline_10k/"

        # Run accuracy test
        echo "=========================================="
        echo "Running accuracy test against FEM..."

        python test_sr_accuracy.py \
            --config configs/poisson2d_sr_baseline_10k.yaml \
            --checkpoint save/sr_baseline_10k/epoch-best.pth \
            --gpu 0 \
            --num_tests 50 \
            --freq_range 1 10 \
            --output_dir test_results/sr_baseline_10k \
            --visualize_cases 2 3 5 7

        echo "=========================================="
        echo "All tasks completed successfully!"
        echo "Final results in: test_results/sr_baseline_10k/"
    else
        echo "=========================================="
        echo "WARNING: No checkpoint found, skipping evaluation and testing"
    fi
else
    echo "=========================================="
    echo "ERROR: Training failed!"
    echo "Check logs/sr_baseline_10k_${SLURM_JOB_ID}.err for details"
    exit 1
fi