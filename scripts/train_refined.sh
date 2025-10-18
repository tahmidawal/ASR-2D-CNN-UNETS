#!/bin/bash
#SBATCH --job-name=sr_refined
#SBATCH --output=logs/sr_refined_%j.out
#SBATCH --error=logs/sr_refined_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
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
echo "Starting Refined SR Training (Best Config)"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Date: $(date)"
echo "=========================================="
echo "Configuration:"
echo "  Model: sr-unet-direct (96 base channels)"
echo "  Resolution: 92x92 → 256x256"
echo "  Dataset: 20k samples with anti-aliasing"
echo "  Optimizer: AdamW with weight decay"
echo "  Precision: Double precision enabled"
echo "  Target: < 1e-8 MSE (FEM-level accuracy)"
echo "=========================================="

# Run training
python train_poisson2d_sr.py \
    --config configs/poisson2d_sr_refined.yaml \
    --name sr_refined \
    --gpu 0 \
    --check_fem_every 30

echo "=========================================="
echo "Training completed at $(date)"
echo "Results saved to: save/sr_refined/"

# Run comprehensive evaluation
echo "=========================================="
echo "Running comprehensive evaluation..."

python eval_poisson2d_sr.py \
    --config configs/poisson2d_sr_refined.yaml \
    --checkpoint save/sr_refined/epoch-best.pth \
    --output_dir results/sr_refined \
    --gpu 0 \
    --num_samples 1000 \
    --batch_size 4

echo "=========================================="
echo "Running extensive accuracy test..."

python test_sr_accuracy.py \
    --config configs/poisson2d_sr_refined.yaml \
    --checkpoint save/sr_refined/epoch-best.pth \
    --gpu 0 \
    --num_tests 100 \
    --freq_range 1 10 \
    --output_dir test_results/sr_refined \
    --visualize_cases 1 1 3 5 5 8 9 9

echo "=========================================="
echo "All tasks completed successfully!"
echo "Final results in: test_results/sr_refined/"

# Generate summary report
echo "=========================================="
echo "Generating summary report..."

python -c "
import json
import os

# Load results
with open('test_results/sr_refined/accuracy_test_results.json', 'r') as f:
    results = json.load(f)

stats = results['statistics']
accuracy = stats['accuracy_comparison']

print('=' * 60)
print('FINAL ACCURACY REPORT')
print('=' * 60)
print(f'SR MSE (mean): {accuracy[\"sr_mse_mean\"]:.2e}')
print(f'FEM MSE (mean): {accuracy[\"fem_mse_mean\"]:.2e}')
print(f'Target 1e-8 achieved: {accuracy[\"target_1e8_achieved\"]}')
print(f'FEM-level accuracy: {accuracy[\"achieves_fem_accuracy\"]}')
print(f'Error ratio (SR/FEM): {accuracy[\"ratio\"]:.2f}x')
print('=' * 60)
"