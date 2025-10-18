#!/bin/bash
#SBATCH --job-name=quick_analysis
#SBATCH --output=logs/quick_analysis_%j.out
#SBATCH --error=logs/quick_analysis_%j.err
#SBATCH --time=0:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# Load modules
module load python/3.10

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Change to working directory
cd /cluster/home/tawal01/ASR/20256-10-16-ASR

mkdir -p logs

echo "Running quick FEM analysis..."
python quick_analysis_fem.py

echo "Analysis complete!"
