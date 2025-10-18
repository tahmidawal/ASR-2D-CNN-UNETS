#!/bin/bash
#SBATCH --job-name=verify_fem
#SBATCH --output=logs/verify_fem_%j.out
#SBATCH --error=logs/verify_fem_%j.err
#SBATCH --time=0:30:00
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
echo "FEM Accuracy Verification"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Date: $(date)"
echo "=========================================="
echo "Testing FEM convergence rates and accuracy"
echo "Determining if 256×256 is sufficiently accurate"
echo "=========================================="

# Run verification
python verify_fem_accuracy.py

echo "=========================================="
echo "Verification completed at $(date)"
echo "=========================================="
