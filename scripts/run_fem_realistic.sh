#!/bin/bash
#SBATCH --job-name=fem_realistic
#SBATCH --output=logs/fem_realistic_%j.out
#SBATCH --error=logs/fem_realistic_%j.err
#SBATCH --time=1:00:00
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

mkdir -p logs

echo "=========================================="
echo "FEM Accuracy Benchmark - Realistic Training Distribution"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Date: $(date)"
echo "=========================================="
echo "Testing FEM on same problem types as training:"
echo "  - Single frequency modes"
echo "  - Pairs of frequencies"
echo "  - Superpositions (3-5 modes)"
echo "Resolutions: 92×92, 256×256"
echo "=========================================="

# Run realistic FEM benchmark
python benchmark_fem_realistic.py \
    --resolutions 92 256 \
    --num_tests 5 \
    --freq_range 1 10 \
    --output_dir fem_benchmark_realistic

echo "=========================================="
echo "Benchmark completed at $(date)"
echo "Results saved to: fem_benchmark_realistic/"
echo "=========================================="
