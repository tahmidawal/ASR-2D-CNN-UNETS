#!/bin/bash
#SBATCH --job-name=fem_benchmark
#SBATCH --output=logs/fem_benchmark_%j.out
#SBATCH --error=logs/fem_benchmark_%j.err
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Load modules
module load python/3.10

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Change to working directory
cd /cluster/home/tawal01/ASR/20256-10-16-ASR

# Create logs directory if it doesn't exist
mkdir -p logs

echo "=========================================="
echo "FEM Accuracy Benchmark"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Date: $(date)"
echo "=========================================="
echo "Testing FEM accuracy at multiple resolutions"
echo "Resolutions: 92×92, 256×256"
echo "Comparing against analytical solutions"
echo "=========================================="

# Run FEM benchmark (quick test with 10 samples)
python benchmark_fem_accuracy.py \
    --resolutions 92 256 \
    --num_tests 10 \
    --freq_range 1 10 \
    --output_dir fem_benchmark

echo "=========================================="
echo "Benchmark completed at $(date)"
echo "Results saved to: fem_benchmark/"
echo "=========================================="
